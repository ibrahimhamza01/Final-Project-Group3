"""The WildQuest observation service: record predictions, award XP, build the collection.

This is the interface the inference pipeline (issue #11) and the UI (issue #13) call.
It accepts plain dicts so results can come straight from JSON.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, time, timedelta, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from wildquest.observations.models import (DISCOVERY_REQUEST_PREFIX, Observation, ObservationError,
                                           ObservationEvent, ObservationNotFoundError, RecordResult,
                                           RequestConflictError, ReviewDecision, Status, XPOutcome,
                                           _text, load_species_names, to_utc_text)
from wildquest.observations.store import ObservationStore

from .config import GamificationConfig
from .rules import encounter_window, matching_encounter

Clock = Callable[[], datetime]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ObservationService:
    """Record observations and award XP with encounter deduplication.

    Usage::

        with ObservationService("outputs/observations/wildquest.db") as service:
            result = service.record({
                "request_id": "upload-7f3c:0", "user_id": "ege", "class_id": 17,
                "confidence": 0.93, "observed_at": "2026-11-20T14:05:00Z",
                "latitude": 38.8996, "longitude": -77.0490,
            })
            print(result.outcome, result.xp_awarded, result.total_xp)
    """

    def __init__(self, db_path, config: Optional[GamificationConfig] = None,
                 class_names: Optional[Sequence[str]] = None, clock: Clock = utc_now):
        self.config = config if config is not None else GamificationConfig.load()
        self.class_names = tuple(class_names) if class_names is not None else load_species_names()
        self._clock = clock
        self.store = ObservationStore(db_path, self.class_names)

    def __enter__(self) -> "ObservationService":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self.store.close()

    def _now(self) -> datetime:
        now = self._clock()
        if now.tzinfo is None:
            raise ValueError("clock must return a timezone-aware datetime")
        return now.astimezone(timezone.utc)

    # ----- writes -------------------------------------------------------------------

    def record(self, event: Union[ObservationEvent, Mapping[str, Any]], *,
               check_automatic_photo: Optional[Callable[[Observation], bool]] = None) -> RecordResult:
        """Store one classified animal and award XP if it qualifies.

        * app discoveries start pending and may qualify for automatic acceptance in this transaction
        * legacy confidence below threshold -> NEEDS_REVIEW
        * a retried request_id with the same payload -> DUPLICATE_REQUEST, nothing awarded
        * a reused request_id with a different payload -> RequestConflictError
        """
        event = ObservationEvent.from_dict(
            asdict(event) if isinstance(event, ObservationEvent) else event, len(self.class_names))
        if event.request_id.startswith(DISCOVERY_REQUEST_PREFIX) and event.requires_verification is not True:
            raise ObservationError("Discovery requests require explicit verification")

        with self.store.transaction():
            existing = self.store.get_by_request_id(event.request_id)
            if existing is not None:
                if not existing.same_payload(event):
                    raise RequestConflictError(
                        f"request_id {event.request_id!r} was already used for a different "
                        "observation")
                return self._result(existing, XPOutcome.DUPLICATE_REQUEST, 0, False)

            now = self._now()
            if event.observed_at > now + timedelta(minutes=self.config.max_future_skew_minutes):
                raise ObservationError(
                    f"observed_at {to_utc_text(event.observed_at)} is in the future")
            if not event.requires_verification and event.confidence >= self.config.review_threshold:
                observation = self.store.insert_observation(event, Status.VERIFIED, now)
                encounter_id, outcome, points = self._verified_reward(observation, event.class_id, now)
                self.store.set_encounter(observation.id, encounter_id)
                if points:
                    self.store.insert_award(observation, outcome, points, now)
            else:
                observation = self.store.insert_observation(event, Status.NEEDS_REVIEW, now)
                outcome, points = XPOutcome.PENDING_REVIEW, 0
                if check_automatic_photo is not None and event.request_id.startswith(DISCOVERY_REQUEST_PREFIX):
                    policy = self.store.automatic_policy(observation)
                    if policy is not None and check_automatic_photo(observation) is True:
                        encounter_id, outcome, points = self._verified_reward(observation, event.class_id, now)
                        observation = self.store.save_automatic_acceptance(observation, policy, encounter_id, outcome)
                        if points:
                            self.store.insert_award(observation, outcome, points, now)
            return self._result(self.store.get(observation.id), outcome, points,
                                outcome is XPOutcome.FIRST_DISCOVERY)

    def review(self, observation_id: int, decision: ReviewDecision, *, reviewer_id: Optional[str] = None,
               corrected_class_id: Optional[int] = None, reason: Optional[str] = None,
               check_evidence: Optional[Callable[[Observation], bool]] = None) -> RecordResult:
        """Commit a local profile's terminal decision and reward. For app discovery approvals,
        the caller must supply the app's retained-evidence check."""
        if type(observation_id) is not int or not 0 < observation_id <= 2**63 - 1:
            raise ObservationError("observation_id must be a positive integer")
        reviewer_id = _text(reviewer_id, "reviewer_id", required=True)
        if not reviewer_id.isprintable():
            raise ObservationError("reviewer_id must contain printable characters")
        try:
            decision = ReviewDecision(decision)
        except (TypeError, ValueError):
            raise ObservationError("Choose a valid review decision") from None
        correcting = decision is ReviewDecision.CORRECT_AND_APPROVE
        reason = _text(reason, "reason", required=decision is not ReviewDecision.APPROVE)
        if reason is not None and not all(not line or line.isprintable() for line in reason.splitlines()):
            raise ObservationError("reason must contain printable text")
        if correcting:
            num_classes = min(25, len(self.class_names))
            if type(corrected_class_id) is not int or not 0 <= corrected_class_id < num_classes:
                raise ObservationError("Choose a supported species for the correction")
        elif corrected_class_id is not None:
            raise ObservationError("A corrected species is only allowed when correcting and approving")

        with self.store.transaction():
            observation = self.store.get(observation_id)
            if observation is None or observation.user_id != reviewer_id:
                raise ObservationNotFoundError("No observation with that ID belongs to this profile")
            if correcting and corrected_class_id == observation.class_id:
                raise ObservationError("Choose a different species or approve the suggestion")
            final_class_id = corrected_class_id if correcting else (
                observation.class_id if decision.approves else None)
            if observation.status is not Status.NEEDS_REVIEW:
                if (observation.review_decision, observation.reviewer_id, observation.review_reason,
                        observation.verified_class_id) == (decision, reviewer_id, reason, final_class_id):
                    return self._result(observation, XPOutcome.DUPLICATE_REQUEST, 0, False)
                raise ObservationError(
                    f"Observation {observation_id} is already {observation.status.value}")
            if decision.approves:
                if check_evidence is None and observation.request_id.startswith(DISCOVERY_REQUEST_PREFIX):
                    raise ObservationError("Discovery approval requires the original animal photo")
                if check_evidence is not None and check_evidence(observation) is not True:
                    raise ObservationError("The original animal photo could not be verified")
                now = self._now()
                encounter_id, outcome, points = self._verified_reward(observation, final_class_id, now)
            else:
                now = self._now()
                encounter_id, outcome, points = None, XPOutcome.REJECTED, 0
            reviewed = self.store.save_review(observation_id, decision, reviewer_id, reason, now,
                                              final_class_id, encounter_id, outcome)
            if points:
                self.store.insert_award(reviewed, outcome, points, now)
            return self._result(reviewed, outcome, points, outcome is XPOutcome.FIRST_DISCOVERY)

    def _verified_reward(self, observation: Observation, class_id: int,
                         now: datetime) -> Tuple[int, XPOutcome, int]:
        """Determine encounter and reward together under the caller's write lock."""
        window = encounter_window(self.config)
        candidates = self.store.verified_between(
            observation.user_id, class_id, observation.observed_at - window,
            observation.observed_at + window, exclude_id=observation.id)
        match = matching_encounter(candidates, observation.observed_at, observation.latitude,
                                   observation.longitude, self.config)
        if match is not None:
            return match.encounter_id or match.id, XPOutcome.SAME_ENCOUNTER, 0

        if not self.store.has_verified_observation(observation.user_id, class_id,
                                                   exclude_id=observation.id):
            outcome, points = XPOutcome.FIRST_DISCOVERY, self.config.first_discovery_xp
        else:
            outcome, points = XPOutcome.NEW_ENCOUNTER, self.config.encounter_xp
            if points > 0:
                # Use the server clock so back-dating an observation cannot bypass the cap.
                day_start = datetime.combine(now.date(), time.min, tzinfo=timezone.utc)
                used = self.store.count_awards(observation.user_id, class_id,
                                               outcome, day_start, day_start + timedelta(days=1))
                if used >= self.config.max_encounter_awards_per_species_per_day:
                    return observation.id, XPOutcome.DAILY_LIMIT_REACHED, 0
        return observation.id, outcome, points

    def _result(self, observation: Observation, outcome: XPOutcome, points: int,
                new_species: bool) -> RecordResult:
        return RecordResult(observation=observation, outcome=outcome, xp_awarded=points,
                            total_xp=self.store.total_xp(observation.user_id),
                            new_species=new_species)

    # ----- reads --------------------------------------------------------------------

    def get(self, observation_id: int) -> Observation:
        observation = self.store.get(observation_id)
        if observation is None:
            raise ObservationNotFoundError(f"No observation with id {observation_id}")
        return observation

    def history(self, user_id: str, limit: Optional[int] = 50,
                status: Optional[Status] = None) -> List[Observation]:
        """A user's observations, newest first."""
        return self.store.history(user_id, limit, status)

    def pending_review(self, user_id: str) -> List[Observation]:
        return self.store.history(user_id, None, Status.NEEDS_REVIEW)

    def total_xp(self, user_id: str) -> int:
        return self.store.total_xp(user_id)

    def xp_history(self, user_id: str) -> List[dict]:
        return self.store.awards(user_id)

    def collection(self, user_id: str) -> Dict[str, Any]:
        """One entry per species (all 25), with discovery state and counts."""
        stats = {row["species_id"]: row for row in self.store.species_stats(user_id)}
        species = []
        for class_id, name in enumerate(self.class_names):
            row = stats.get(class_id)
            verified = row["verified"] if row else 0
            species.append({
                "class_id": class_id,
                "species": name,
                "discovered": bool(verified),
                "verified_observations": verified,
                "model_accepted": row["model_accepted"] if row else 0,
                "pending_review": row["pending"] if row else 0,
                "encounters": row["encounters"] if row else 0,
                "first_seen": row["first_seen"] if row and verified else None,
                "last_seen": row["last_seen"] if row and verified else None,
                "best_confidence": row["best_confidence"] if row and verified else None,
            })
        discovered = sum(entry["discovered"] for entry in species)
        return {
            "user_id": user_id,
            "discovered": discovered,
            "total_species": len(self.class_names),
            "progress": discovered / len(self.class_names),
            "species": species,
        }

    def summary(self, user_id: str) -> Dict[str, Any]:
        """Profile numbers for the UI header."""
        collection = self.collection(user_id)
        counts = self.store.status_counts(user_id)
        latest = self.store.history(user_id, 1)
        return {
            "user_id": user_id,
            "total_xp": self.store.total_xp(user_id),
            "discovered_species": collection["discovered"],
            "total_species": collection["total_species"],
            "observations": sum(counts.values()),
            "verified": counts[Status.VERIFIED.value],
            "needs_review": counts[Status.NEEDS_REVIEW.value],
            "rejected": counts[Status.REJECTED.value],
            "last_observed_at": to_utc_text(latest[0].observed_at) if latest else None,
        }

