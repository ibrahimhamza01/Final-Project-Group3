"""Observation storage and XP through the existing ObservationService (#12).

The app never calculates XP or decides verification itself: every observation goes
through ``ObservationService.record``, which applies the review threshold, encounter
deduplication, daily caps and XP rules from Code/configs/gamification.json.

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

EXIF_IFD = 0x8769
DATETIME_ORIGINAL = 0x9003
OFFSET_TIME_ORIGINAL = 0x9011

# Why an observation earned no XP, in plain words for the UI.
ZERO_XP_REASONS = {
    "SAME_ENCOUNTER": "Same encounter as an earlier sighting, so no extra XP.",
    "DAILY_LIMIT_REACHED": "Daily XP limit for this species reached.",
    "PENDING_REVIEW": "Uncertain identification: saved for review, no XP until approved.",
    "REJECTED": "Rejected in review.",
    "DUPLICATE_REQUEST": "This photo was already recorded, so nothing new was awarded.",
}


def photo_fingerprint(image_bytes: bytes) -> str:
    return hashlib.sha256(image_bytes).hexdigest()


def request_id(user_id: str, fingerprint: str, detection_index: int) -> str:
    """Stable per user, photo and detected animal, so reruns, retries and re-uploads never
    double-count. ``detection_index`` is the animal's position in the detector output, not
    its position among the animals that happened to be classified successfully."""
    return f"{user_id}:{fingerprint[:32]}:{detection_index}"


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

    def __init__(self, db_path, gamification_config, user_id: str):
        self.db_path = db_path
        self.gamification_config = gamification_config
        self.user_id = user_id

    @contextmanager
    def _service(self):
        """An open ObservationService. Any database or file failure, while opening or
        during the operation, is raised as StorageError with a readable message."""
        from wildquest.gamification import GamificationConfig, ObservationService
        from wildquest.observations import ObservationError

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

    # ----- writes -----------------------------------------------------------------

    def record_photo(self, fingerprint, animals, observed_at, latitude=None, longitude=None,
                     image_ref=None):
        """Record one observation per identified animal. Safe to call again for the same
        photo: already-saved animals come back as DUPLICATE_REQUEST and earn nothing."""
        from wildquest.observations import ObservationError, RequestConflictError

        outcomes = []
        with self._service() as service:
            for index, animal in enumerate(animals):
                rid = request_id(self.user_id, fingerprint, animal.detection_index)
                event = {"request_id": rid, "user_id": self.user_id,
                         "class_id": animal.best.class_id, "confidence": animal.best.confidence,
                         "observed_at": observed_at, "latitude": latitude,
                         "longitude": longitude, "image_ref": image_ref}
                try:
                    result = service.record(event)
                    outcomes.append(self._outcome(index, result.observation, result.outcome.value,
                                                  result.xp_awarded, result.new_species))
                except RequestConflictError:
                    # Same photo submitted earlier with different details (e.g. a new
                    # upload time): keep the original observation, award nothing.
                    existing = service.store.get_by_request_id(rid)
                    outcomes.append(self._outcome(index, existing, "DUPLICATE_REQUEST", 0, False))
                except ObservationError as exc:
                    outcomes.append({"index": index, "error": str(exc)})
            total = service.total_xp(self.user_id)
        for outcome in outcomes:
            outcome["total_xp"] = total
        return outcomes

    @staticmethod
    def _outcome(index, observation, outcome, xp, new_species):
        return {"index": index, "observation_id": observation.id,
                "status": observation.status.value, "outcome": outcome, "xp_awarded": xp,
                "new_species": new_species, "class_id": observation.class_id,
                "reason": None if xp else ZERO_XP_REASONS.get(outcome), "error": None}

    # ----- reads ------------------------------------------------------------------

    def summary(self):
        with self._service() as service:
            return service.summary(self.user_id)

    def collection(self):
        with self._service() as service:
            return service.collection(self.user_id)

    def history(self, limit=None, status=None):
        """Observations, newest first, each with the XP it earned and why."""
        from wildquest.observations import Status

        with self._service() as service:
            observations = service.history(self.user_id, limit,
                                           Status(status) if status else None)
            awards = {row["observation_id"]: row for row in service.xp_history(self.user_id)}
        rows = []
        for observation in observations:
            row = observation.to_dict()
            award = awards.get(observation.id)
            if award:
                row["outcome"], row["xp_awarded"] = award["reason"], award["points"]
            elif observation.status.value == "NEEDS_REVIEW":
                row["outcome"], row["xp_awarded"] = "PENDING_REVIEW", 0
            elif observation.status.value == "REJECTED":
                row["outcome"], row["xp_awarded"] = "REJECTED", 0
            else:
                row["outcome"], row["xp_awarded"] = "NO_XP", 0  # repeat encounter or daily cap
            rows.append(row)
        return rows


def utc_now():
    return datetime.now(timezone.utc)