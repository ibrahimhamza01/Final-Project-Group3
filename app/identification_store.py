"""App-owned SQLite state for resumable identification. Journal and XP stay in their own tables."""

import json
import sqlite3
from contextlib import closing, contextmanager
from uuid import uuid4

from app.automatic_acceptance import CREATE_CANDIDATE_VIEW
from app.photos import parse_location
from app.providers.observations import StorageError, legacy_request_range, storage_message, utc_now
from wildquest.observations import RequestConflictError
from wildquest.observations.models import DISCOVERY_REQUEST_PREFIX, to_utc_text

SCHEMA_VERSION = 6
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


MIGRATION_V2 = (
    "ALTER TABLE identification_sessions ADD COLUMN pixel_digest TEXT",
    "ALTER TABLE identification_sessions ADD COLUMN whole_raw TEXT",
    "ALTER TABLE identification_sessions ADD COLUMN whole_evidence TEXT",
    "ALTER TABLE identification_sessions ADD COLUMN whole_error TEXT",
    "ALTER TABLE identification_sessions ADD COLUMN accepted_detections INTEGER",
    "ALTER TABLE identification_animals ADD COLUMN crop_box TEXT",
    "ALTER TABLE identification_animals ADD COLUMN crop_raw TEXT",
    "ALTER TABLE identification_animals ADD COLUMN localized_evidence TEXT",
    """CREATE TRIGGER identification_v2_observation_requires_event
       BEFORE INSERT ON observations
       WHEN NEW.request_id GLOB 'app-discovery:*' AND NOT EXISTS (
           SELECT 1 FROM identification_animals AS a
           JOIN identification_sessions AS s ON s.id = a.submission_id
           WHERE a.request_id = NEW.request_id AND s.scope LIKE 'v2-discovery:%'
             AND s.user_id = NEW.user_id AND json_extract(a.event, '$.class_id') IS NEW.class_id
             AND json_extract(a.event, '$.confidence') IS NEW.confidence
             AND json_extract(a.event, '$.observed_at') IS NEW.observed_at
             AND json_extract(a.event, '$.latitude') IS NEW.latitude
             AND json_extract(a.event, '$.longitude') IS NEW.longitude
             AND json_extract(a.event, '$.image_ref') IS NEW.image_ref)
       BEGIN SELECT RAISE(ABORT, 'Discovery observation must match a persisted animal event'); END""",
    """CREATE TRIGGER identification_v2_event_requires_evidence
       BEFORE UPDATE OF event ON identification_animals
       WHEN NEW.request_id GLOB 'app-discovery:*' AND NEW.event IS NOT NULL
         AND (OLD.event IS NOT NULL OR NEW.localized_evidence IS NULL
              OR json_extract(NEW.localized_evidence, '$.scope') IS NOT 'localized'
              OR json_extract(NEW.localized_evidence, '$.detection_index') IS NOT NEW.detector_index
              OR json_extract(NEW.localized_evidence, '$.classification.primary.class_id')
                 IS NOT json_extract(NEW.event, '$.class_id')
              OR json_extract(NEW.localized_evidence, '$.classification.primary.confidence')
                 IS NOT json_extract(NEW.event, '$.confidence')
              OR json_extract(NEW.event, '$.requires_verification') IS NOT 1
              OR json_extract(NEW.event, '$.request_id') IS NOT NEW.request_id)
       BEGIN SELECT RAISE(ABORT, 'Discovery requires immutable localized evidence'); END""",
)

SESSION_IMMUTABILITY_TRIGGER = """CREATE TRIGGER identification_v2_session_immutable
       BEFORE UPDATE ON identification_sessions
       WHEN OLD.scope LIKE 'v2-%' AND (
           NEW.id IS NOT OLD.id OR NEW.user_id IS NOT OLD.user_id
           OR NEW.fingerprint IS NOT OLD.fingerprint OR NEW.scope IS NOT OLD.scope
           OR NEW.width IS NOT OLD.width OR NEW.height IS NOT OLD.height
           OR NEW.pixel_digest IS NOT OLD.pixel_digest OR NEW.provenance IS NOT OLD.provenance
           OR NEW.observed_at IS NOT OLD.observed_at OR NEW.time_source IS NOT OLD.time_source
           OR NEW.latitude IS NOT OLD.latitude OR NEW.longitude IS NOT OLD.longitude
           OR NEW.keep_photo IS NOT OLD.keep_photo OR NEW.created_at IS NOT OLD.created_at
           OR (OLD.retention_resolved = 1 AND
               (NEW.image_ref IS NOT OLD.image_ref OR NEW.retention_resolved != 1))
           OR (OLD.accepted_detections IS NOT NULL
               AND NEW.accepted_detections IS NOT OLD.accepted_detections)
           OR (OLD.whole_evidence IS NOT NULL AND
               (NEW.whole_evidence IS NOT OLD.whole_evidence OR NEW.whole_raw IS NOT OLD.whole_raw)))
       BEGIN SELECT RAISE(ABORT, 'Submission input and committed evidence are immutable'); END"""

MIGRATION_V3 = (
    """CREATE TRIGGER identification_v2_event_matches_capture
       BEFORE UPDATE OF event ON identification_animals
       WHEN NEW.request_id GLOB 'app-discovery:*' AND NEW.event IS NOT NULL AND NOT EXISTS (
           SELECT 1 FROM identification_sessions AS s WHERE s.id = NEW.submission_id
             AND s.scope LIKE 'v2-discovery:%' AND s.retention_resolved = 1
             AND s.user_id IS json_extract(NEW.event, '$.user_id')
             AND s.observed_at IS json_extract(NEW.event, '$.observed_at')
             AND s.latitude IS json_extract(NEW.event, '$.latitude')
             AND s.longitude IS json_extract(NEW.event, '$.longitude')
             AND s.image_ref IS json_extract(NEW.event, '$.image_ref'))
       BEGIN SELECT RAISE(ABORT, 'Discovery event must match its original capture'); END""",
    SESSION_IMMUTABILITY_TRIGGER,
    """CREATE TRIGGER identification_v2_animal_immutable
       BEFORE UPDATE ON identification_animals
       WHEN OLD.request_id GLOB 'app-discovery:*' AND (
           NEW.id IS NOT OLD.id OR NEW.submission_id IS NOT OLD.submission_id
           OR NEW.request_id IS NOT OLD.request_id OR NEW.detector_index IS NOT OLD.detector_index
           OR NEW.box IS NOT OLD.box OR NEW.crop_box IS NOT OLD.crop_box
           OR NEW.detector_confidence IS NOT OLD.detector_confidence
           OR (OLD.crop_raw IS NOT NULL AND NEW.crop_raw IS NOT OLD.crop_raw)
           OR (OLD.predictions IS NOT NULL AND
               (NEW.predictions IS NOT OLD.predictions
                OR NEW.localized_evidence IS NOT OLD.localized_evidence))
           OR (OLD.event IS NOT NULL AND NEW.event IS NOT OLD.event)
           OR (OLD.observation_id IS NOT NULL AND NEW.observation_id IS NOT OLD.observation_id))
       BEGIN SELECT RAISE(ABORT, 'Detection identity and committed evidence are immutable'); END""",
    """CREATE TRIGGER identification_v2_animal_no_delete BEFORE DELETE ON identification_animals
       WHEN OLD.request_id GLOB 'app-discovery:*'
       BEGIN SELECT RAISE(ABORT, 'Detection identity and committed evidence are immutable'); END""",
    """CREATE TRIGGER identification_v2_session_no_delete BEFORE DELETE ON identification_sessions
       WHEN OLD.scope LIKE 'v2-%'
       BEGIN SELECT RAISE(ABORT, 'Submission input and committed evidence are immutable'); END""",
)

MIGRATION_V4 = (
    "DROP TRIGGER identification_v2_session_immutable",
    """UPDATE identification_sessions AS s SET accepted_detections = NULL
       WHERE scope LIKE 'v2-discovery:%' AND state = 'detector_failed'
         AND accepted_detections IS NOT NULL AND NOT EXISTS (
             SELECT 1 FROM identification_animals AS a WHERE a.submission_id = s.id)""",
    SESSION_IMMUTABILITY_TRIGGER,
)

MIGRATION_V5 = (
    """ALTER TABLE identification_sessions ADD COLUMN discovery_source TEXT
       CHECK (discovery_source IS NULL OR
           (scope LIKE 'v2-discovery:%' AND discovery_source IN ('upload', 'camera')))""",
    """CREATE TRIGGER identification_discovery_source_immutable
       BEFORE UPDATE OF discovery_source ON identification_sessions
       WHEN NEW.discovery_source IS NOT OLD.discovery_source
       BEGIN SELECT RAISE(ABORT, 'Discovery photo source is immutable'); END""",
)

MIGRATION_V6 = (
    """ALTER TABLE identification_sessions ADD COLUMN automatic_policy TEXT
       CHECK (automatic_policy IS NULL OR scope = 'v2-discovery:real')""",
    """CREATE TRIGGER identification_automatic_policy_immutable
       BEFORE UPDATE OF automatic_policy ON identification_sessions
       WHEN NEW.automatic_policy IS NOT OLD.automatic_policy
       BEGIN SELECT RAISE(ABORT, 'Discovery automatic acceptance policy is immutable'); END""",
    "DROP VIEW observation_automatic_candidates",
    CREATE_CANDIDATE_VIEW,
)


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
            schema = (db.execute("SELECT * FROM identification_schema WHERE singleton = 1").fetchone()
                      if version_table else None)
        if schema is not None and schema["version"] == SCHEMA_VERSION and schema["mode"] == mode:
            return
        with self.connection(write=True) as db:
            for statement in SCHEMA.strip().rstrip(";").split(";"):
                db.execute(statement)
            db.execute("INSERT INTO identification_schema VALUES (1, 1, ?) ON CONFLICT DO NOTHING",
                       (mode,))
            schema = db.execute("SELECT * FROM identification_schema WHERE singleton = 1").fetchone()
            if schema["mode"] != mode:
                raise StorageError("This journal belongs to a different identification mode.")
            if not 1 <= schema["version"] <= SCHEMA_VERSION:
                raise StorageError("This journal uses an unsupported identification schema.")
            if schema["version"] == 1:
                for statement in MIGRATION_V2:
                    db.execute(statement)
            if schema["version"] < 3:
                for statement in MIGRATION_V3:
                    db.execute(statement)
            if schema["version"] < 4:
                for statement in MIGRATION_V4:
                    db.execute(statement)
            if schema["version"] < 5:
                for statement in MIGRATION_V5:
                    db.execute(statement)
            if schema["version"] < 6:
                for statement in MIGRATION_V6:
                    db.execute(statement)
                db.execute("UPDATE identification_schema SET version = ? WHERE singleton = 1",
                           (SCHEMA_VERSION,))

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
                        observed_at, time_source, latitude, longitude, keep_photo, provenance,
                        *, historical_scope=None, pixel_digest=None, discovery_source=None,
                        automatic_policy=None):
        """Return the canonical submission ID, or existing legacy observation IDs."""
        with self.connection(write=True) as db:
            existing = db.execute(
                """SELECT id FROM identification_sessions
                   WHERE user_id = ? AND fingerprint = ? AND scope = ?""",
                (user_id, fingerprint, scope),
            ).fetchone()
            if existing:
                return existing["id"], ()
            if historical_scope is not None:
                historical = db.execute(
                    """SELECT id FROM identification_sessions
                       WHERE user_id = ? AND fingerprint = ? AND scope = ?""",
                    (user_id, fingerprint, historical_scope),
                ).fetchone()
                if historical:
                    return historical["id"], ()
            if legacy_fingerprint is not None:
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
                    latitude, longitude, keep_photo, provenance, created_at, updated_at, pixel_digest,
                    discovery_source, automatic_policy)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (submission_id, user_id, fingerprint, scope, *image_size,
                 to_utc_text(observed_at), time_source, latitude, longitude, keep_photo,
                 json_text(provenance() if callable(provenance) else provenance), now, now, pixel_digest,
                 discovery_source, automatic_policy),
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

    def review_capture(self, user_id, request_id, observation_id):
        """Resolve evidence even if recording stopped before linking the committed observation."""
        with self.connection() as db:
            return db.execute(
                """SELECT s.image_ref, s.pixel_digest, s.width, s.height, s.provenance, s.discovery_source,
                          a.box, a.crop_box, a.detector_index, a.localized_evidence
                   FROM identification_animals AS a
                   JOIN identification_sessions AS s ON s.id = a.submission_id
                   WHERE a.request_id = ? AND s.user_id = ? AND s.scope LIKE 'v2-discovery:%'
                     AND a.localized_evidence IS NOT NULL AND a.event IS NOT NULL
                     AND (a.observation_id IS NULL OR a.observation_id = ?)""",
                (request_id, user_id, observation_id),
            ).fetchone()

    def discovery_sources(self, user_id):
        """Return the saved source for each observation request with known provenance."""
        with self.connection() as db:
            return dict(db.execute(
                """SELECT a.request_id, s.discovery_source FROM identification_animals AS a
                   JOIN identification_sessions AS s ON s.id = a.submission_id
                   WHERE s.user_id = ? AND s.discovery_source IS NOT NULL""",
                (user_id,),
            ))

    def save_plan(self, submission_id, detections, errors, provenance, *,
                  accepted_count=None, crop_boxes=None):
        """Publish the whole plan atomically. A concurrent winning plan takes precedence."""
        if detections:
            state = "processing"
        else:
            state = "detector_failed" if errors else "complete"
        # Only a committed plan fixes the count used for routing, including a valid empty plan.
        if state == "detector_failed":
            accepted_count = None
        with self.connection(write=True) as db:
            changed = db.execute(
                """UPDATE identification_sessions
                   SET state = ?, detection_errors = ?, provenance = ?, updated_at = ?, accepted_detections = ?
                   WHERE id = ? AND state IN ('pending', 'detector_failed')""",
                (state, json_text(errors), json_text(provenance), to_utc_text(utc_now()),
                 accepted_count, submission_id),
            ).rowcount
            if changed:
                for index, detection in detections:
                    animal_id = uuid4().hex
                    prefix = DISCOVERY_REQUEST_PREFIX if crop_boxes is not None else "app-v2:"
                    db.execute(
                        """INSERT INTO identification_animals
                           (id, submission_id, detector_index, box, detector_confidence, request_id, crop_box)
                           VALUES (?, ?, ?, ?, ?, ?, ?)""",
                        (animal_id, submission_id, index, json_text(detection.box),
                         detection.confidence, f"{prefix}{submission_id}:{animal_id}",
                         json_text(crop_boxes[index]) if crop_boxes is not None else None),
                    )

    def recent(self, user_id, experience):
        with self.connection() as db:
            return db.execute(
                """SELECT id, observed_at FROM identification_sessions
                   WHERE user_id = ? AND scope LIKE ? ORDER BY updated_at DESC, id DESC""",
                (user_id, f"v2-{experience}:%"),
            ).fetchall()

    def save_whole(self, submission_id, raw, evidence, error):
        with self.connection(write=True) as db:
            db.execute(
                """UPDATE identification_sessions
                   SET whole_raw = ?, whole_evidence = ?, whole_error = ?, updated_at = ?,
                       state = CASE WHEN scope LIKE 'v2-gallery:%' AND ?
                                    THEN 'complete' ELSE state END
                   WHERE id = ? AND whole_evidence IS NULL""",
                (json_text(raw) if raw is not None else None,
                 json_text(evidence) if evidence is not None else None,
                 json_text(error) if error else None, to_utc_text(utc_now()), evidence is not None,
                 submission_id),
            )

    def save_crop(self, animal, raw, error):
        with self.connection(write=True) as db:
            changed = db.execute(
                """UPDATE identification_animals SET crop_raw = ?, classification_error = ?
                   WHERE id = ? AND crop_raw IS NULL""",
                (json_text(raw) if raw is not None else None, json_text(error) if error else None,
                 animal["id"]),
            ).rowcount
            if changed:
                self._touch(db, animal["submission_id"])

    def save_classification(self, animal, predictions, error, *, evidence=None):
        with self.connection(write=True) as db:
            changed = db.execute(
                """UPDATE identification_animals SET predictions = ?, classification_error = ?, localized_evidence = ?
                   WHERE id = ? AND predictions IS NULL""",
                (json_text(predictions) if predictions is not None else None,
                 json_text(error) if error else None,
                 json_text(evidence) if evidence is not None else None, animal["id"]),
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
