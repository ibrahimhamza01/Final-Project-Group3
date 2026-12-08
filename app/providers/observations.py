"""Observation storage and XP through the existing ObservationService (#12).

The app never calculates XP or decides verification itself: every observation goes
through ``ObservationService.record``, which applies explicit verification for discoveries and
maintains encounter deduplication, daily caps and XP rules from Code/configs/gamification.json.

A new ``ObservationService`` (and SQLite connection) is opened for each operation,
because Streamlit may run successive reruns on different threads.
"""

import hashlib
import io
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image
from wildquest.observations import ObservationError, RequestConflictError, Status
from wildquest.observations.models import DISCOVERY_REQUEST_PREFIX, ObservationEvent

from app.species import SPECIES

EXIF_IFD = 0x8769
DATETIME_ORIGINAL = 0x9003
OFFSET_TIME_ORIGINAL = 0x9011

# Why an observation earned no XP, in plain words for the UI.
ZERO_XP_REASONS = {
    "SAME_ENCOUNTER": "Same encounter as an earlier sighting, so no extra XP.",
    "DAILY_LIMIT_REACHED": "Daily XP limit for this species reached.",
    "PENDING_REVIEW": "Pending verification · 0 XP.",
    "REJECTED": "Rejected in review.",
    "DUPLICATE_REQUEST": "This photo was already recorded, so nothing new was awarded.",
}


def photo_fingerprint(image_bytes: bytes) -> str:
    return hashlib.sha256(image_bytes).hexdigest()


def request_id(user_id: str, fingerprint: str, detection_index: int) -> str:
    """The legacy request ID format, retained for compatibility."""
    return f"{legacy_request_range(user_id, fingerprint)[0]}{detection_index}"


def legacy_request_range(user_id, fingerprint):
    """Bounds for selecting a literal legacy prefix with a parameterized SQL range."""
    stem = f"{user_id}:{fingerprint[:32]}"
    return stem + ":", stem + ";"


def capture_time(image_bytes: bytes):
    """The photo's EXIF capture time as an aware datetime, or None if unavailable.

    EXIF times usually have no timezone; OffsetTimeOriginal is used when present,
    otherwise the computer's local timezone is assumed.
    """
    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            exif = image.getexif().get_ifd(EXIF_IFD)
    except Exception:
        return None
    raw, offset = exif.get(DATETIME_ORIGINAL), exif.get(OFFSET_TIME_ORIGINAL)
    if not isinstance(raw, str):
        return None
    try:
        moment = datetime.strptime(raw.strip(), "%Y:%m:%d %H:%M:%S")
        if isinstance(offset, str) and offset.strip():
            return datetime.fromisoformat(moment.isoformat() + offset.strip())
        return moment.astimezone()  # assume the local timezone
    except ValueError:
        return None


def choose_observed_at(captured, now, max_future_skew_minutes=10.0):
    """Use the capture time when valid, else the submission time. Returns (time, source)."""
    if captured is not None and captured <= now + timedelta(minutes=max_future_skew_minutes):
        return captured, "photo"
    return now, "upload"


class StorageError(RuntimeError):
    """The observation database could not be opened, read or written."""


def storage_message(db_path, exc) -> str:
    return (f"Your observation journal could not be opened or saved ({exc}). Check that "
            f"the folder {Path(db_path).parent} exists and is writable, and that "
            f"{Path(db_path).name} is not open in another program.")


class ObservationProvider:
    """Reads and writes one local profile's observations in a SQLite database."""

    def __init__(self, db_path, gamification_config, user_id: str, *, is_mock=False):
        self.db_path = db_path
        self.gamification_config = gamification_config
        self.user_id = user_id
        self.is_mock = is_mock

    @contextmanager
    def _service(self):
        """An open ObservationService. Any database or file failure, while opening or
        during the operation, is raised as StorageError with a readable message."""
        from wildquest.gamification import GamificationConfig, ObservationService
        try:
            service = ObservationService(self.db_path,
                                         GamificationConfig.load(self.gamification_config))
        except (sqlite3.Error, OSError, ObservationError, ValueError) as exc:
            raise StorageError(storage_message(self.db_path, exc)) from exc
        try:
            yield service
        except (sqlite3.Error, OSError) as exc:
            raise StorageError(storage_message(self.db_path, exc)) from exc
        finally:
            try:
                service.close()
            except sqlite3.Error:
                pass

    @property
    def review_threshold(self) -> float:
        from wildquest.gamification import GamificationConfig

        return GamificationConfig.load(self.gamification_config).review_threshold

    @property
    def max_future_skew_minutes(self) -> float:
        from wildquest.gamification import GamificationConfig

        try:
            return GamificationConfig.load(self.gamification_config).max_future_skew_minutes
        except (OSError, ValueError) as exc:
            raise StorageError(storage_message(self.db_path, exc)) from exc

    # ----- writes -----------------------------------------------------------------

    def initialize(self):
        """Ensure the authoritative observation schema exists before app tables reference it."""
        with self._service():
            pass

    def record_event(self, event, *, photo_dir=None):
        """Record the exact persisted event and preserve request conflicts."""
        parsed = ObservationEvent.from_dict(event, len(SPECIES))
        if parsed.user_id != self.user_id:
            raise RequestConflictError("Observation belongs to a different profile.")
        if not parsed.request_id.startswith(DISCOVERY_REQUEST_PREFIX):
            existing = self.recorded_event(event)
            if existing is None:
                raise RequestConflictError("New observations must come from Wildlife Discovery.")
            return existing
        from app.identification_store import IdentificationStore
        from app.photos import load_review_photo

        store = IdentificationStore(self)  # Install the persisted-evidence guard on an empty journal too.

        def check_photo(observation):
            capture = store.review_capture(self.user_id, observation.request_id, observation.id)
            try:
                load_review_photo(photo_dir, capture)
            except ObservationError:
                return False
            return True

        with self._service() as service:
            result = service.record(parsed, check_automatic_photo=check_photo if photo_dir is not None else None)
            canonical = service.store.get_by_request_id(parsed.request_id)
            self._check_event(parsed, result.observation, canonical.id if canonical else None)
            return self._outcome(result.observation, result.outcome.value, result.xp_awarded,
                                 result.new_species, result.total_xp)

    def recorded_event(self, event, observation_id=None, *, show_award=False):
        """Find a committed event, or validate an existing link by ID."""
        event = ObservationEvent.from_dict(event, len(SPECIES))
        with self._service() as service, service.store.transaction(write=False):
            if event.user_id != self.user_id:
                raise RequestConflictError("Observation belongs to a different profile.")
            observation = service.store.get_by_request_id(event.request_id)
            if observation_id is None:
                if observation is None:
                    return None
                observation_id = observation.id
            self._check_event(event, observation, observation_id)
            if show_award:
                outcome, points = self._journal_reward(
                    observation, service.store.award_for_observation(observation_id))
                return self._outcome(observation, outcome, points, outcome == "FIRST_DISCOVERY",
                                     service.total_xp(self.user_id))
            return self._outcome(observation, "DUPLICATE_REQUEST", 0, False,
                                 service.total_xp(self.user_id))

    @staticmethod
    def _check_event(event, observation, observation_id):
        if (observation is None or observation.id != observation_id
                or observation.request_id != event.request_id or not observation.same_payload(event)):
            raise RequestConflictError("The journal observation does not match this animal's request.")

    def record_photo(self, fingerprint, animals, observed_at, latitude=None, longitude=None,
                     image_ref=None):
        """Compatibility API for a legacy batch. Existing photos permit exact replays only."""
        events = [
            ObservationEvent.from_dict(
                {"request_id": request_id(self.user_id, fingerprint, animal.detection_index),
                 "user_id": self.user_id, "class_id": animal.best.class_id,
                 "confidence": animal.best.confidence, "observed_at": observed_at,
                 "latitude": latitude, "longitude": longitude, "image_ref": image_ref},
                len(SPECIES),
            )
            for animal in animals
        ]
        if len({event.request_id for event in events}) != len(events):
            raise RequestConflictError("Two animals use the same legacy request ID.")
        with self._service() as service, service.store.transaction(write=False):
            outcomes = []
            total = service.total_xp(self.user_id)
            for index, event in enumerate(events):
                observation = service.store.get_by_request_id(event.request_id)
                if observation is None or not observation.same_payload(event):
                    raise RequestConflictError("Only matching, previously recorded legacy observations "
                                               "can be replayed.")
                outcomes.append(dict(self._outcome(observation, "DUPLICATE_REQUEST", 0, False, total),
                                     index=index))
        return outcomes

    def review(self, observation_id, decision, photo_dir, *, corrected_class_id=None, reason=None):
        from app.identification_store import IdentificationStore
        from app.photos import load_review_photo

        store = IdentificationStore(self)

        def check_evidence(observation):
            capture = store.review_capture(self.user_id, observation.request_id, observation.id)
            load_review_photo(photo_dir, capture)
            return True

        with self._service() as service:
            return service.review(observation_id, decision, reviewer_id=self.user_id,
                                  corrected_class_id=corrected_class_id, reason=reason,
                                  check_evidence=check_evidence)

    @staticmethod
    def _outcome(observation, outcome, xp, new_species, total_xp):
        return {"request_id": observation.request_id, "observation_id": observation.id,
                "status": observation.status.value, "outcome": outcome, "xp_awarded": xp,
                "new_species": new_species, "class_id": observation.class_id, "total_xp": total_xp,
                "verified_class_id": observation.verified_class_id,
                "review_decision": observation.review_decision,
                "automatic_policy": observation.automatic_policy,
                "reason": None if xp else ZERO_XP_REASONS.get(outcome), "error": None}

    @staticmethod
    def _journal_reward(observation, award):
        if award:
            return award["reason"], award["points"]
        if observation.review_outcome:
            return observation.review_outcome.value, 0
        if observation.status is Status.NEEDS_REVIEW:
            return "PENDING_REVIEW", 0
        if observation.status is Status.REJECTED:
            return "REJECTED", 0
        return "NO_XP", 0  # historical verified row without recorded outcome

    # ----- reads ------------------------------------------------------------------

    def summary(self):
        with self._service() as service, service.store.transaction(write=False):
            return service.summary(self.user_id)

    def collection(self):
        with self._service() as service:
            return service.collection(self.user_id)

    def progress(self):
        with self._service() as service, service.store.transaction(write=False):
            collection = service.collection(self.user_id)
            summary = service.summary(self.user_id)
        return collection, summary

    def history(self, limit=None, status=None):
        """Observations, newest first, each with the XP it earned and why."""
        with self._service() as service, service.store.transaction(write=False):
            observations = service.history(self.user_id, limit,
                                           Status(status) if status else None)
            awards = {row["observation_id"]: row for row in service.xp_history(self.user_id)}
        rows = []
        for observation in observations:
            outcome, points = self._journal_reward(observation, awards.get(observation.id))
            rows.append(dict(observation.to_dict(), outcome=outcome, xp_awarded=points))
        return rows


def utc_now():
    return datetime.now(timezone.utc)
