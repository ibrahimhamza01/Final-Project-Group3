"""SQLite persistence for observations and the XP ledger (standard library only)."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator, List, Optional, Sequence

from .models import (DISCOVERY_REQUEST_PREFIX, Observation, ObservationEvent, ObservationError,
                     ReviewDecision, Status, XPOutcome, from_utc_text, to_utc_text)

SCHEMA_VERSION = 4
EFFECTIVE_CLASS = "COALESCE(verified_class_id, class_id)"

SCHEMA = """
CREATE TABLE observations (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id   TEXT    NOT NULL UNIQUE,
    user_id      TEXT    NOT NULL,
    class_id     INTEGER NOT NULL CHECK (class_id >= 0),
    confidence   REAL    NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    observed_at  TEXT    NOT NULL,
    latitude     REAL,
    longitude    REAL,
    status       TEXT    NOT NULL CHECK (status IN ('VERIFIED', 'NEEDS_REVIEW', 'REJECTED')),
    encounter_id INTEGER REFERENCES observations(id),
    image_ref    TEXT,
    created_at   TEXT    NOT NULL,
    reviewed_at  TEXT,
    CHECK ((latitude IS NULL) = (longitude IS NULL))
);
CREATE INDEX observations_user_species_time
    ON observations (user_id, class_id, observed_at);

-- Append-only ledger: one award per observation at most, one first discovery per species.
CREATE TABLE xp_awards (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    observation_id INTEGER NOT NULL UNIQUE REFERENCES observations(id),
    user_id        TEXT    NOT NULL,
    class_id       INTEGER NOT NULL,
    reason         TEXT    NOT NULL CHECK (reason IN ('FIRST_DISCOVERY', 'NEW_ENCOUNTER')),
    points         INTEGER NOT NULL CHECK (points > 0),
    awarded_at     TEXT    NOT NULL
);
CREATE UNIQUE INDEX xp_awards_one_first_discovery
    ON xp_awards (user_id, class_id) WHERE reason = 'FIRST_DISCOVERY';
CREATE INDEX xp_awards_user_species_time ON xp_awards (user_id, class_id, awarded_at);
"""


VERIFICATION_MIGRATION = (
    """ALTER TABLE observations ADD COLUMN requires_verification INTEGER NOT NULL DEFAULT 0
       CHECK (requires_verification IN (0, 1))""",
    f"""CREATE TRIGGER observations_explicit_verification_insert BEFORE INSERT ON observations
        WHEN (NEW.requires_verification = 1 OR NEW.request_id GLOB '{DISCOVERY_REQUEST_PREFIX}*')
          AND (NEW.requires_verification != 1 OR NEW.status != 'NEEDS_REVIEW'
               OR NEW.reviewed_at IS NOT NULL OR NEW.encounter_id IS NOT NULL)
        BEGIN SELECT RAISE(ABORT, 'New discovery observations must be pending'); END""",
    """CREATE TRIGGER observations_explicit_verification_update
       BEFORE UPDATE OF status, reviewed_at, requires_verification, request_id ON observations
       WHEN OLD.requires_verification = 1 AND
            (NEW.requires_verification != 1 OR NEW.request_id IS NOT OLD.request_id OR
             (NEW.status != 'NEEDS_REVIEW' AND NEW.reviewed_at IS NULL))
       BEGIN SELECT RAISE(ABORT, 'Discovery decisions require an explicit review'); END""",
    """CREATE TRIGGER xp_awards_verified_only BEFORE INSERT ON xp_awards
       WHEN NOT EXISTS (SELECT 1 FROM observations WHERE id = NEW.observation_id
                         AND status = 'VERIFIED'
                         AND (requires_verification = 0 OR reviewed_at IS NOT NULL))
       BEGIN SELECT RAISE(ABORT, 'XP requires a verified observation'); END""",
)

REVIEW_MIGRATION = (
    """ALTER TABLE observations ADD COLUMN verified_class_id INTEGER
       CHECK (verified_class_id IS NULL OR
              (typeof(verified_class_id) = 'integer' AND verified_class_id BETWEEN 0 AND 24))""",
    "ALTER TABLE observations ADD COLUMN review_decision TEXT",
    "ALTER TABLE observations ADD COLUMN reviewer_id TEXT",
    "ALTER TABLE observations ADD COLUMN review_reason TEXT",
    "ALTER TABLE observations ADD COLUMN review_outcome TEXT",
    f"""CREATE INDEX observations_verified_species_time
        ON observations (user_id, {EFFECTIVE_CLASS}, observed_at) WHERE status = 'VERIFIED'""",
    "DROP TRIGGER observations_explicit_verification_update",
    "DROP TRIGGER xp_awards_verified_only",
    """CREATE TRIGGER observations_immutable_request
       BEFORE UPDATE OF id, request_id, user_id, class_id, confidence, observed_at, latitude,
                        longitude, image_ref, created_at, requires_verification ON observations
       BEGIN SELECT RAISE(ABORT, 'Observation requests are immutable'); END""",
    """CREATE TRIGGER observations_no_delete BEFORE DELETE ON observations
       BEGIN SELECT RAISE(ABORT, 'Observation requests are immutable'); END""",
    """CREATE TRIGGER observations_initial_review_state BEFORE INSERT ON observations
       WHEN NEW.reviewed_at IS NOT NULL OR NEW.review_decision IS NOT NULL
         OR NEW.reviewer_id IS NOT NULL OR NEW.verified_class_id IS NOT NULL
         OR NEW.review_reason IS NOT NULL OR NEW.review_outcome IS NOT NULL
         OR NEW.encounter_id IS NOT NULL OR NEW.status = 'REJECTED'
         OR EXISTS (SELECT 1 FROM observations WHERE id = NEW.id OR request_id = NEW.request_id)
       BEGIN SELECT RAISE(ABORT, 'Insert a new observation before assigning its review or encounter'); END""",
    """CREATE TRIGGER observations_review_once
       BEFORE UPDATE OF status, reviewed_at, review_decision, reviewer_id, verified_class_id,
                        review_reason, review_outcome ON observations
       WHEN OLD.status != 'NEEDS_REVIEW' OR NEW.reviewed_at IS NULL
         OR NEW.reviewer_id IS NOT OLD.user_id OR length(trim(NEW.reviewer_id)) NOT BETWEEN 1 AND 256
         OR (NEW.review_reason IS NOT NULL AND length(trim(NEW.review_reason)) NOT BETWEEN 1 AND 256)
         OR NOT COALESCE((
             (NEW.review_decision = 'APPROVE' AND NEW.verified_class_id = OLD.class_id)
             OR (NEW.review_decision = 'CORRECT_AND_APPROVE'
                 AND NEW.verified_class_id != OLD.class_id AND NEW.review_reason IS NOT NULL)
           ) AND NEW.status = 'VERIFIED'
             AND (NEW.encounter_id = NEW.id OR EXISTS (
                 SELECT 1 FROM observations AS e WHERE e.id = NEW.encounter_id
                   AND e.status = 'VERIFIED' AND e.user_id = NEW.user_id
                   AND COALESCE(e.verified_class_id, e.class_id) = NEW.verified_class_id))
             AND NEW.review_outcome IN
                 ('FIRST_DISCOVERY', 'NEW_ENCOUNTER', 'SAME_ENCOUNTER', 'DAILY_LIMIT_REACHED')
           OR (NEW.review_decision IN ('REJECT_UNSUPPORTED', 'REJECT_INVALID')
               AND NEW.status = 'REJECTED' AND NEW.verified_class_id IS NULL
               AND NEW.encounter_id IS NULL AND NEW.review_reason IS NOT NULL
               AND NEW.review_outcome = 'REJECTED'), 0)
       BEGIN SELECT RAISE(ABORT, 'A pending observation requires a complete, terminal review'); END""",
    """CREATE TRIGGER observations_encounter_once
       BEFORE UPDATE OF encounter_id ON observations
       WHEN OLD.encounter_id IS NOT NEW.encounter_id
         AND (OLD.encounter_id IS NOT NULL OR OLD.review_decision IS NOT NULL
              OR NEW.status != 'VERIFIED' OR NEW.encounter_id IS NULL)
       BEGIN SELECT RAISE(ABORT, 'Encounter assignment requires verification and is immutable'); END""",
    """CREATE TRIGGER xp_awards_verified_only BEFORE INSERT ON xp_awards
       WHEN NOT EXISTS (SELECT 1 FROM observations WHERE id = NEW.observation_id
                         AND status = 'VERIFIED' AND user_id = NEW.user_id
                         AND COALESCE(verified_class_id, class_id) = NEW.class_id
                         AND (review_outcome IS NULL OR review_outcome = NEW.reason))
         OR EXISTS (SELECT 1 FROM xp_awards WHERE id = NEW.id OR observation_id = NEW.observation_id
                    OR (NEW.reason = 'FIRST_DISCOVERY' AND reason = NEW.reason
                        AND user_id = NEW.user_id AND class_id = NEW.class_id))
       BEGIN SELECT RAISE(ABORT, 'XP requires a verified observation with a matching species and award'); END""",
    """CREATE TRIGGER xp_awards_no_update BEFORE UPDATE ON xp_awards
       BEGIN SELECT RAISE(ABORT, 'XP ledger is append-only'); END""",
    """CREATE TRIGGER xp_awards_no_delete BEFORE DELETE ON xp_awards
       BEGIN SELECT RAISE(ABORT, 'XP ledger is append-only'); END""",
)

AUTOMATIC_ACCEPTANCE_MIGRATION = (
    "ALTER TABLE observations ADD COLUMN automatic_policy TEXT",
    # The application replaces this empty view with its immutable-evidence eligibility rule.
    "CREATE VIEW observation_automatic_candidates AS SELECT NULL AS request_id, NULL AS user_id, NULL AS policy WHERE 0",
    """CREATE TRIGGER observations_initial_automatic_state BEFORE INSERT ON observations
       WHEN NEW.automatic_policy IS NOT NULL
       BEGIN SELECT RAISE(ABORT, 'Automatic acceptance requires a pending observation'); END""",
    "DROP TRIGGER observations_review_once",
    f"""CREATE TRIGGER observations_review_once
       BEFORE UPDATE OF status, reviewed_at, review_decision, reviewer_id, verified_class_id,
                        review_reason, review_outcome, automatic_policy ON observations
       WHEN OLD.status != 'NEEDS_REVIEW' OR NOT COALESCE(
           (CASE WHEN NEW.automatic_policy IS NULL THEN
                NEW.reviewed_at IS NOT NULL AND NEW.reviewer_id IS OLD.user_id
                AND length(trim(NEW.reviewer_id)) BETWEEN 1 AND 256
                AND (NEW.review_reason IS NULL OR length(trim(NEW.review_reason)) BETWEEN 1 AND 256)
                AND ((NEW.status = 'VERIFIED' AND (
                         (NEW.review_decision = 'APPROVE' AND NEW.verified_class_id = OLD.class_id)
                         OR (NEW.review_decision = 'CORRECT_AND_APPROVE'
                             AND NEW.verified_class_id != OLD.class_id AND NEW.review_reason IS NOT NULL)))
                     OR (NEW.status = 'REJECTED' AND NEW.review_reason IS NOT NULL
                         AND NEW.review_decision IN ('REJECT_UNSUPPORTED', 'REJECT_INVALID')))
            ELSE
                NEW.status = 'VERIFIED' AND NEW.verified_class_id = OLD.class_id
                AND NEW.reviewed_at IS NULL AND NEW.reviewer_id IS NULL
                AND NEW.review_decision IS NULL AND NEW.review_reason IS NULL
                AND OLD.requires_verification = 1 AND OLD.request_id GLOB '{DISCOVERY_REQUEST_PREFIX}*'
                AND EXISTS (SELECT 1 FROM observation_automatic_candidates AS candidate
                            WHERE candidate.request_id = OLD.request_id AND candidate.user_id = OLD.user_id
                              AND candidate.policy = NEW.automatic_policy)
            END)
           AND ((NEW.status = 'VERIFIED'
                 AND NEW.review_outcome IN ('FIRST_DISCOVERY', 'NEW_ENCOUNTER', 'SAME_ENCOUNTER', 'DAILY_LIMIT_REACHED')
                 AND (NEW.encounter_id = NEW.id OR EXISTS (
                     SELECT 1 FROM observations AS e WHERE e.id = NEW.encounter_id
                       AND e.status = 'VERIFIED' AND e.user_id = NEW.user_id
                       AND COALESCE(e.verified_class_id, e.class_id) = NEW.verified_class_id)))
                OR (NEW.status = 'REJECTED' AND NEW.review_outcome = 'REJECTED'
                    AND NEW.verified_class_id IS NULL AND NEW.encounter_id IS NULL)), 0)
       BEGIN SELECT RAISE(ABORT, 'A pending observation requires a complete, terminal review or model acceptance'); END""",
)


class ObservationStore:
    """Thin data-access layer; XP rules live in ``wildquest.gamification``."""

    def __init__(self, db_path, class_names: Sequence[str]):
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.class_names = tuple(class_names)
        # isolation_level=None: transactions are opened explicitly with BEGIN IMMEDIATE.
        self._db = sqlite3.connect(self.db_path, timeout=10, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        try:
            self._migrate()
        except BaseException:
            self.close()
            raise

    def _migrate(self) -> None:
        version = self._db.execute("PRAGMA user_version").fetchone()[0]
        if version == SCHEMA_VERSION:
            return
        if version > SCHEMA_VERSION:
            raise ObservationError(
                f"{self.db_path} uses schema v{version}; this code supports v{SCHEMA_VERSION}")
        with self.transaction():
            # Re-check inside the lock in case another process just created the schema.
            version = self._db.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise ObservationError(f"{self.db_path} uses unsupported schema v{version}")
            if version == 0:
                for statement in SCHEMA.split(";"):
                    if statement.strip():
                        self._db.execute(statement)
            if version < 2:
                for statement in VERIFICATION_MIGRATION:
                    self._db.execute(statement)
            if version < 3:
                for statement in REVIEW_MIGRATION:
                    self._db.execute(statement)
            if version < 4:
                for statement in AUTOMATIC_ACCEPTANCE_MIGRATION:
                    self._db.execute(statement)
                self._db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def close(self) -> None:
        self._db.close()

    @contextmanager
    def transaction(self, *, write: bool = True) -> Iterator[None]:
        """Serialize writes or hold a consistent snapshot across multiple reads."""
        self._db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        try:
            yield
            self._db.execute("COMMIT")
        except BaseException:
            if self._db.in_transaction:
                self._db.execute("ROLLBACK")
            raise

    # ----- observations -------------------------------------------------------------

    def _row_to_observation(self, row: sqlite3.Row) -> Observation:
        status = Status(row["status"])
        verified_class_id = row["verified_class_id"]
        if status is Status.VERIFIED and verified_class_id is None:
            verified_class_id = row["class_id"]  # historical verification
        return Observation(
            id=row["id"],
            request_id=row["request_id"],
            user_id=row["user_id"],
            class_id=row["class_id"],
            species=self.class_names[row["class_id"]],
            confidence=row["confidence"],
            observed_at=from_utc_text(row["observed_at"]),
            latitude=row["latitude"],
            longitude=row["longitude"],
            status=status,
            encounter_id=row["encounter_id"],
            image_ref=row["image_ref"],
            created_at=from_utc_text(row["created_at"]),
            reviewed_at=from_utc_text(row["reviewed_at"]) if row["reviewed_at"] else None,
            requires_verification=bool(row["requires_verification"]),
            verified_class_id=verified_class_id,
            verified_species=self.class_names[verified_class_id] if verified_class_id is not None else None,
            reviewer_id=row["reviewer_id"],
            review_decision=ReviewDecision(row["review_decision"]) if row["review_decision"] else None,
            review_reason=row["review_reason"],
            review_outcome=XPOutcome(row["review_outcome"]) if row["review_outcome"] else None,
            automatic_policy=row["automatic_policy"],
        )

    def insert_observation(self, event: ObservationEvent, status: Status,
                           created_at: datetime) -> Observation:
        cursor = self._db.execute(
            """INSERT INTO observations (request_id, user_id, class_id, confidence, observed_at,
                   latitude, longitude, status, image_ref, created_at, requires_verification)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (event.request_id, event.user_id, event.class_id, event.confidence,
             to_utc_text(event.observed_at), event.latitude, event.longitude, status.value,
             event.image_ref, to_utc_text(created_at), event.requires_verification))
        return self.get(cursor.lastrowid)

    def get(self, observation_id: int) -> Optional[Observation]:
        row = self._db.execute("SELECT * FROM observations WHERE id = ?",
                               (observation_id,)).fetchone()
        return self._row_to_observation(row) if row else None

    def get_by_request_id(self, request_id: str) -> Optional[Observation]:
        row = self._db.execute("SELECT * FROM observations WHERE request_id = ?",
                               (request_id,)).fetchone()
        return self._row_to_observation(row) if row else None

    def save_review(self, observation_id: int, decision: ReviewDecision, reviewer_id: str,
                    reason: Optional[str], reviewed_at: datetime, verified_class_id: Optional[int],
                    encounter_id: Optional[int], outcome: XPOutcome) -> Observation:
        status = Status.VERIFIED if decision.approves else Status.REJECTED
        self._db.execute(
            """UPDATE observations SET status = ?, reviewed_at = ?, review_decision = ?,
                      reviewer_id = ?, review_reason = ?, verified_class_id = ?, encounter_id = ?,
                      review_outcome = ? WHERE id = ?""",
            (status.value, to_utc_text(reviewed_at), decision.value, reviewer_id, reason,
             verified_class_id, encounter_id, outcome.value, observation_id))
        return self.get(observation_id)

    def set_encounter(self, observation_id: int, encounter_id: int) -> None:
        self._db.execute("UPDATE observations SET encounter_id = ? WHERE id = ?",
                         (encounter_id, observation_id))

    def automatic_policy(self, observation: Observation) -> Optional[str]:
        row = self._db.execute(
            "SELECT policy FROM observation_automatic_candidates WHERE request_id = ? AND user_id = ?",
            (observation.request_id, observation.user_id),
        ).fetchone()
        return row["policy"] if row else None

    def save_automatic_acceptance(self, observation: Observation, policy: str,
                                  encounter_id: int, outcome: XPOutcome) -> Observation:
        self._db.execute(
            """UPDATE observations SET status = 'VERIFIED', verified_class_id = class_id,
               automatic_policy = ?, encounter_id = ?, review_outcome = ? WHERE id = ?""",
            (policy, encounter_id, outcome.value, observation.id),
        )
        return self.get(observation.id)

    def has_verified_observation(self, user_id: str, class_id: int, exclude_id: int) -> bool:
        return self._db.execute(
            f"""SELECT 1 FROM observations
               WHERE user_id = ? AND {EFFECTIVE_CLASS} = ? AND status = 'VERIFIED' AND id != ?
               LIMIT 1""",
            (user_id, class_id, exclude_id)).fetchone() is not None

    def verified_between(self, user_id: str, class_id: int, start: datetime, end: datetime,
                         exclude_id: int) -> List[Observation]:
        rows = self._db.execute(
            f"""SELECT * FROM observations
               WHERE user_id = ? AND {EFFECTIVE_CLASS} = ? AND status = 'VERIFIED' AND id != ?
                 AND observed_at BETWEEN ? AND ?
               ORDER BY observed_at""",
            (user_id, class_id, exclude_id, to_utc_text(start), to_utc_text(end))).fetchall()
        return [self._row_to_observation(row) for row in rows]

    def history(self, user_id: str, limit: Optional[int] = None,
                status: Optional[Status] = None) -> List[Observation]:
        sql = "SELECT * FROM observations WHERE user_id = ?"
        params: list = [user_id]
        if status is not None:
            sql += " AND status = ?"
            params.append(status.value)
        sql += " ORDER BY observed_at DESC, id DESC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        return [self._row_to_observation(row) for row in self._db.execute(sql, params)]

    def species_stats(self, user_id: str) -> List[sqlite3.Row]:
        """Per-species counts used to build the collection."""
        return self._db.execute(
            f"""SELECT {EFFECTIVE_CLASS} AS species_id,
                      SUM(status = 'VERIFIED')                                AS verified,
                      SUM(status = 'VERIFIED' AND automatic_policy IS NOT NULL) AS model_accepted,
                      SUM(status = 'NEEDS_REVIEW')                            AS pending,
                      MIN(CASE WHEN status = 'VERIFIED' THEN observed_at END) AS first_seen,
                      MAX(CASE WHEN status = 'VERIFIED' THEN observed_at END) AS last_seen,
                      MAX(CASE WHEN status = 'VERIFIED' AND {EFFECTIVE_CLASS} = class_id
                               THEN confidence END)                            AS best_confidence,
                      COUNT(DISTINCT CASE WHEN status = 'VERIFIED' THEN encounter_id END)
                                                                              AS encounters
               FROM observations WHERE user_id = ? GROUP BY {EFFECTIVE_CLASS}""",
            (user_id,)).fetchall()

    def status_counts(self, user_id: str) -> dict:
        rows = self._db.execute(
            "SELECT status, COUNT(*) FROM observations WHERE user_id = ? GROUP BY status",
            (user_id,)).fetchall()
        counts = {status.value: 0 for status in Status}
        counts.update({row[0]: row[1] for row in rows})
        return counts

    # ----- XP ledger ----------------------------------------------------------------

    def insert_award(self, observation: Observation, reason: XPOutcome, points: int,
                     awarded_at: datetime) -> None:
        self._db.execute(
            """INSERT INTO xp_awards (observation_id, user_id, class_id, reason, points, awarded_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (observation.id, observation.user_id, observation.verified_class_id, reason.value, points,
             to_utc_text(awarded_at)))

    def count_awards(self, user_id: str, class_id: int, reason: XPOutcome, start: datetime,
                     end: datetime) -> int:
        return self._db.execute(
            """SELECT COUNT(*) FROM xp_awards
               WHERE user_id = ? AND class_id = ? AND reason = ?
                 AND awarded_at >= ? AND awarded_at < ?""",
            (user_id, class_id, reason.value, to_utc_text(start), to_utc_text(end))).fetchone()[0]

    def total_xp(self, user_id: str) -> int:
        return self._db.execute("SELECT COALESCE(SUM(points), 0) FROM xp_awards WHERE user_id = ?",
                                (user_id,)).fetchone()[0]

    def awards(self, user_id: str) -> List[dict]:
        rows = self._db.execute(
            """SELECT observation_id, class_id, reason, points, awarded_at FROM xp_awards
               WHERE user_id = ? ORDER BY awarded_at, id""", (user_id,)).fetchall()
        return [{**dict(row), "species": self.class_names[row["class_id"]]} for row in rows]

    def award_for_observation(self, observation_id: int) -> Optional[sqlite3.Row]:
        return self._db.execute(
            "SELECT reason, points FROM xp_awards WHERE observation_id = ?", (observation_id,)
        ).fetchone()
