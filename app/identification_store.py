"""App-owned SQLite state for resumable identification. Journal and XP stay in their own tables."""

import json
import sqlite3
from contextlib import closing, contextmanager
from uuid import uuid4

from app.photos import parse_location
from app.providers.observations import StorageError, legacy_request_range, storage_message, utc_now
from wildquest.observations import RequestConflictError
from wildquest.observations.models import to_utc_text

SCHEMA_VERSION = 1
SCHEMA = """
CREATE TABLE IF NOT EXISTS identification_schema (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    version INTEGER NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('real', 'mock'))
);
CREATE TABLE IF NOT EXISTS identification_sessions (
    id TEXT PRIMARY KEY NOT NULL,
    user_id TEXT NOT NULL,
    fingerprint TEXT NOT NULL CHECK (length(fingerprint) = 64),
    scope TEXT NOT NULL,
    width INTEGER NOT NULL CHECK (width > 0),
    height INTEGER NOT NULL CHECK (height > 0),
    observed_at TEXT NOT NULL,
    time_source TEXT NOT NULL CHECK (time_source IN ('photo', 'upload')),
    latitude REAL,
    longitude REAL,
    keep_photo INTEGER NOT NULL CHECK (keep_photo IN (0, 1)),
    retention_resolved INTEGER NOT NULL DEFAULT 0 CHECK (retention_resolved IN (0, 1)),
    image_ref TEXT,
    retention_notice TEXT,
    provenance TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'pending'
        CHECK (state IN ('pending', 'detector_failed', 'processing', 'complete')),
    detection_errors TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (user_id, fingerprint, scope),
    CHECK ((latitude IS NULL) = (longitude IS NULL))
);
CREATE TABLE IF NOT EXISTS identification_animals (
    id TEXT PRIMARY KEY NOT NULL,
    submission_id TEXT NOT NULL REFERENCES identification_sessions(id),
    detector_index INTEGER NOT NULL CHECK (detector_index >= 0),
    box TEXT NOT NULL,
    detector_confidence REAL NOT NULL CHECK (detector_confidence BETWEEN 0 AND 1),
    predictions TEXT,
    classification_error TEXT,
    request_id TEXT NOT NULL UNIQUE,
    event TEXT,
    observation_id INTEGER UNIQUE REFERENCES observations(id),
    recording_error TEXT,
    UNIQUE (submission_id, detector_index),
    CHECK (event IS NULL OR predictions IS NOT NULL),
    CHECK (observation_id IS NULL OR event IS NOT NULL)
);
"""


def json_text(value):
    return json.dumps(value, allow_nan=False)


class IdentificationStore:
    def __init__(self, observations):
        self.path = observations.db_path
        mode = "mock" if observations.is_mock else "real"
        observations.initialize()
        with self.connection() as db:
            version_table = db.execute(
                "SELECT 1 FROM sqlite_master WHERE name = 'identification_schema'"
            ).fetchone()
        if not version_table:
            with self.connection(write=True) as db:
                for statement in SCHEMA.strip().rstrip(";").split(";"):
                    db.execute(statement)
                db.execute(
                    "INSERT INTO identification_schema VALUES (1, ?, ?) ON CONFLICT DO NOTHING",
                    (SCHEMA_VERSION, mode),
                )
        with self.connection() as db:
            schema = db.execute("SELECT * FROM identification_schema WHERE singleton = 1").fetchone()
        if schema is None or schema["version"] != SCHEMA_VERSION:
            raise StorageError("This journal uses an unsupported identification schema.")
        if schema["mode"] != mode:
            raise StorageError("This journal belongs to a different identification mode.")

    @contextmanager
    def connection(self, *, write=False):
        try:
            with closing(sqlite3.connect(self.path, timeout=10, isolation_level=None)) as db:
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA foreign_keys = ON")
                with db:
                    db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                    yield db
        except (sqlite3.Error, OSError) as exc:
            raise StorageError(storage_message(self.path, exc)) from exc

    def open_submission(self, user_id, fingerprint, scope, legacy_fingerprint, image_size,
                        observed_at, time_source, latitude, longitude, keep_photo, provenance):
        """Return the canonical submission ID, or existing legacy observation IDs."""
        with self.connection(write=True) as db:
            existing = db.execute(
                """SELECT id FROM identification_sessions
                   WHERE user_id = ? AND fingerprint = ? AND scope = ?""",
                (user_id, fingerprint, scope),
            ).fetchone()
            if existing:
                return existing["id"], ()
            legacy = db.execute(
                """SELECT id FROM observations
                   WHERE user_id = ? AND request_id >= ? AND request_id < ? ORDER BY id""",
                (user_id, *legacy_request_range(user_id, legacy_fingerprint)),
            ).fetchall()
            if legacy:
                return None, tuple(row["id"] for row in legacy)

            latitude, longitude = parse_location(latitude, longitude)
            submission_id = uuid4().hex
            now = to_utc_text(utc_now())
            db.execute(
                """INSERT INTO identification_sessions
                   (id, user_id, fingerprint, scope, width, height, observed_at, time_source,
                    latitude, longitude, keep_photo, provenance, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (submission_id, user_id, fingerprint, scope, *image_size,
                 to_utc_text(observed_at), time_source, latitude, longitude, keep_photo,
                 json_text(provenance), now, now),
            )
            return submission_id, ()

    def snapshot(self, submission_id):
        with self.connection() as db:
            session = db.execute("SELECT * FROM identification_sessions WHERE id = ?",
                                 (submission_id,)).fetchone()
            animals = db.execute(
                """SELECT * FROM identification_animals WHERE submission_id = ?
                   ORDER BY detector_index""", (submission_id,),
            ).fetchall()
        return session, animals

    def save_plan(self, submission_id, detections, errors, provenance):
        """Publish the whole plan atomically. A concurrent winning plan takes precedence."""
        if detections:
            state = "processing"
        else:
            state = "detector_failed" if errors else "complete"
        with self.connection(write=True) as db:
            changed = db.execute(
                """UPDATE identification_sessions
                   SET state = ?, detection_errors = ?, provenance = ?, updated_at = ?
                   WHERE id = ? AND state IN ('pending', 'detector_failed')""",
                (state, json_text(errors), json_text(provenance), to_utc_text(utc_now()),
                 submission_id),
            ).rowcount
            if changed:
                for index, detection in detections:
                    animal_id = uuid4().hex
                    db.execute(
                        """INSERT INTO identification_animals
                           (id, submission_id, detector_index, box, detector_confidence, request_id)
                           VALUES (?, ?, ?, ?, ?, ?)""",
                        (animal_id, submission_id, index, json_text(detection.box),
                         detection.confidence, f"app-v2:{submission_id}:{animal_id}"),
                    )

    def save_classification(self, animal, predictions, error):
        with self.connection(write=True) as db:
            changed = db.execute(
                """UPDATE identification_animals SET predictions = ?, classification_error = ?
                   WHERE id = ? AND predictions IS NULL""",
                (json_text(predictions) if predictions is not None else None,
                 json_text(error) if error else None, animal["id"]),
            ).rowcount
            if changed:
                self._touch(db, animal["submission_id"])

    def finalize_retention(self, submission_id, image_ref, notice):
        with self.connection(write=True) as db:
            db.execute(
                """UPDATE identification_sessions
                   SET retention_resolved = 1, image_ref = ?, retention_notice = ?, updated_at = ?
                   WHERE id = ? AND retention_resolved = 0""",
                (image_ref, notice, to_utc_text(utc_now()), submission_id),
            )

    def save_event(self, animal, event):
        with self.connection(write=True) as db:
            db.execute(
                "UPDATE identification_animals SET event = ? WHERE id = ? AND event IS NULL",
                (json_text(event), animal["id"]),
            )
            self._touch(db, animal["submission_id"])
            return db.execute("SELECT * FROM identification_animals WHERE id = ?",
                              (animal["id"],)).fetchone()

    def recording_failed(self, animal, stage, message):
        with self.connection(write=True) as db:
            changed = db.execute(
                """UPDATE identification_animals SET recording_error = ?
                   WHERE id = ? AND observation_id IS NULL""",
                (json_text({"stage": stage, "message": message}), animal["id"]),
            ).rowcount
            if changed:
                self._touch(db, animal["submission_id"])

    def mark_recorded(self, animal, observation_id):
        with self.connection(write=True) as db:
            changed = db.execute(
                """UPDATE identification_animals SET observation_id = ?, recording_error = NULL
                   WHERE id = ? AND (observation_id IS NULL OR observation_id = ?)
                     AND EXISTS (SELECT 1 FROM observations WHERE id = ?
                                 AND request_id = identification_animals.request_id)""",
                (observation_id, animal["id"], observation_id, observation_id),
            ).rowcount
            if not changed:
                raise RequestConflictError("The recorded observation does not match this animal.")
            db.execute(
                """UPDATE identification_sessions SET state = 'complete'
                   WHERE id = ? AND NOT EXISTS (
                       SELECT 1 FROM identification_animals
                       WHERE submission_id = ? AND observation_id IS NULL
                   )""", (animal["submission_id"], animal["submission_id"]),
            )
            self._touch(db, animal["submission_id"])

    @staticmethod
    def _touch(db, submission_id):
        db.execute("UPDATE identification_sessions SET updated_at = ? WHERE id = ?",
                   (to_utc_text(utc_now()), submission_id))
