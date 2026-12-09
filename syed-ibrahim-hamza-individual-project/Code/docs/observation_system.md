# Observation Storage, XP and Encounter Deduplication

The gamification backend records classified animals, builds the user's 25-species collection, and deduplicates XP for repeat sightings. Its core uses SQLite and the Python standard library. The Streamlit app supplies the original-photo check for discovery approvals.

| Package | Contents |
|---|---|
| `wildquest.observations` | `ObservationEvent`, `Observation`, `RecordResult`, `Status`, `ReviewDecision`, `XPOutcome`, `ObservationStore` (SQLite) |
| `wildquest.gamification` | `GamificationConfig`, pure encounter rules (`is_same_encounter`, `haversine_m`), `ObservationService` (the API) |

Rules are configured in `Code/configs/gamification.json`.

## Quick start

Run this standalone example from the repository root with `Code/src` on `PYTHONPATH`. The app records discoveries through its persisted animal events.

```python
from wildquest.gamification import ObservationService
from wildquest.observations import ReviewDecision

with ObservationService("outputs/observations/wildquest.db") as service:
    result = service.record({
        "request_id": "upload-7f3c:0",      # client-generated, unique per detection
        "user_id": "ege",
        "class_id": 17,                      # Code/configs/class_mapping.json
        "confidence": 0.93,                  # classifier probability of class_id
        "observed_at": "2026-11-20T14:05:00Z",
        "latitude": 38.8996, "longitude": -77.0490,   # optional, both or neither
        "image_ref": "uploads/7f3c.jpg",               # optional
        "requires_verification": True,
    })
    result = service.review(result.observation.id, ReviewDecision.APPROVE, reviewer_id="ege")
    print(result.to_dict())
    print(service.summary("ege"))
    print(service.collection("ege")["discovered"])
```

The database file and its folder are created on first use. `outputs/` is ignored by Git. Use `":memory:"` for throwaway tests.

## Input event

| Field | Required | Rules |
|---|---|---|
| `request_id` | yes | Client-chosen idempotency key, ≤ 256 chars. For a photo with several animals use `"<upload id>:<detection index>"` |
| `user_id` | yes | Non-empty string (user or session ID) |
| `class_id` | yes | Integer 0–24 |
| `confidence` | yes | Number in [0, 1] |
| `observed_at` | yes | ISO-8601 with a timezone (`Z` or `±HH:MM`); stored in UTC. More than 10 minutes in the future is rejected |
| `latitude`, `longitude` | no | Both or neither; [-90, 90] and [-180, 180] |
| `image_ref` | no | Free text, such as a stored image reference |
| `requires_verification` | yes for V2 discovery | Boolean. V2 requests use `true` to require a recorded acceptance decision. The legacy default is `false`. |

Invalid events raise `ObservationError` with a message naming the field.

The app queues one immutable event per finalized localized animal, using its suggested class and calibrated confidence. The animal ID, boxes, raw scores, top three and model provenance live in the app session tables. Photo-level suggestions are stored outside the journal. [Streamlit session persistence](app_integration.md)

## Rules

### Verification status

| Status | When | XP |
|---|---|---|
| `VERIFIED` | Model accepted the localized suggestion under the application rule, or a local reviewer approved the original or corrected species. Historical legacy records may be threshold-verified. | Eligible |
| `NEEDS_REVIEW` | Every new discovery starts pending inside the record transaction. Observations that stay pending require human review. | None |
| `REJECTED` | Reviewer marked the observation unsupported, invalid or unidentifiable. | None |

`service.review(observation_id, decision, reviewer_id=..., corrected_class_id=..., reason=...)` accepts `APPROVE`, `CORRECT_AND_APPROVE`, `REJECT_UNSUPPORTED` or `REJECT_INVALID`. The reviewer ID must match the local profile that owns the observation. Corrections require a different supported class and a reason. Rejections require a reason and have an empty final species. The app supplies the retained-photo check when approving a discovery. A retry with the same reviewer, decision, species and reason returns `DUPLICATE_REQUEST` with zero newly awarded XP. Any conflicting terminal decision raises `ObservationError`.

The original `class_id`, `species`, and `confidence` always describe the model prediction. `verified_class_id` and `verified_species` hold the accepted class. `automatic_policy` identifies model acceptance and is stored separately from the human review fields. For an automatic decision, the `created_at` timestamp records when the observation and decision committed. Historical verified records retain their old status, timestamp and awards. The standalone service retains the legacy confidence threshold for reproduction in a separate journal. [Model acceptance and correction limits](discovery_acceptance.md)

### Encounters

An **encounter** is one real-world sighting of an animal. A new verified observation joins an existing encounter when the same user has a verified observation of the same species:

- taken within `encounter_window_hours` (default 6 h) before or after it, **and**
- within `encounter_radius_m` (default 500 m), when both observations have a location.

If either observation has no location, only the time rule applies. Leaving out GPS therefore cannot earn extra XP.

Matching uses the final verified species and the original capture time and location. Observations in the same encounter share the ID of its first verified observation. Matching works in both time directions. Multiple detections remain distinct observations. Two animals verified as the same species in the same photo share a reward encounter under the existing heuristic. Different verified species can each earn a discovery. The first verified observation earns the discovery for that species, regardless of capture order. A later-approved sighting that matches more than one encounter uses the closest qualifying observation in time, with ties resolved by ID. Existing encounter IDs and awards are retained.

### XP

Each verified observation gets one outcome:

| Outcome | When | XP (default) |
|---|---|---|
| `FIRST_DISCOVERY` | First verified observation of this species for this user | 100 |
| `NEW_ENCOUNTER` | Distinct encounter of an already discovered species, with any positive award within the daily cap | 10 |
| `SAME_ENCOUNTER` | Part of an existing encounter | 0 |
| `DAILY_LIMIT_REACHED` | A positive encounter award would exceed the species' daily cap (default 3 awards) | 0 |

The other outcomes are `PENDING_REVIEW`, `REJECTED`, and `DUPLICATE_REQUEST`.

A user's first verified observation of a species marks it as discovered. With `first_discovery_xp = 0`, it still returns `FIRST_DISCOVERY` with `new_species = True` and appears in the collection. The XP ledger records positive awards. New reviews also persist the outcome so History can distinguish a same-encounter result, a daily-limit result and a configured zero-point discovery.

The daily cap counts positive `NEW_ENCOUNTER` awards by **server time** (UTC day). Photo timestamps come from the client and could be back-dated to spread one animal across many fake encounters. With `encounter_xp = 0`, distinct encounters of a discovered species return `NEW_ENCOUNTER` with zero XP and use none of the award quota.

### Duplicate requests

- **Retried `request_id` with the same payload:** returns `DUPLICATE_REQUEST` with the original observation and `xp_awarded = 0`. Nothing new is stored, so clients can safely retry after timeouts.
- **Reused `request_id` with a different payload:** raises `RequestConflictError`.
- **Database guarantees:**
  - `BEGIN IMMEDIATE` serializes checks, the terminal decision, encounter assignment and the XP insert. A failed write rolls all of them back.
  - `xp_awards.observation_id` is unique and the ledger requires a matching verified species and profile.
  - A partial unique index allows one positive `FIRST_DISCOVERY` award per user and species.

## Reading data

| Method | Returns |
|---|---|
| `history(user_id, limit=50, status=None)` | Observations, newest first |
| `pending_review(user_id)` | `NEEDS_REVIEW` observations |
| `collection(user_id)` | All 25 species, including accepted, model-accepted and pending counts, encounter totals and first/last seen, plus overall progress |
| `summary(user_id)` | `total_xp`, discovered count, observation counts by status, `last_observed_at` |
| `total_xp(user_id)`, `xp_history(user_id)` | XP total and the ledger entries behind it |
| `get(observation_id)` | One observation (raises `ObservationNotFoundError`) |

`Observation.to_dict()` and `RecordResult.to_dict()` return JSON-ready dicts for the UI.

A species counts as discovered after verification. Pending counts are grouped by the suggestion. Verified counts and encounter totals use the final species. `best_confidence` only summarizes original model predictions for verified sightings where the suggested species matches the final species.

## Storage

The SQLite journal uses `PRAGMA user_version`. Version 4 adds the automatic policy field and checks that a model decision matches the app’s eligible evidence. App session schema v6 pins the policy on new real Discovery submissions and leaves earlier submissions under manual review. Both schemas migrate in SQLite write transactions and retain historical IDs, statuses, timestamps, encounters and awards. Triggers protect the original request, terminal decisions and ledger.

| Table | Contents |
|---|---|
| `observations` | Original request and suggestion with UTC timestamps, optional location, status and encounter ID. New reviews add reviewer ID, decision, reason, outcome and final class ID. |
| `xp_awards` | Append-only ledger with observation ID, profile, verified class, reward reason, points and award time. Total XP is the sum of the positive awards. |

CHECK constraints repeat the main validation rules in the database.

## Configuration

`Code/configs/gamification.json`:

| Setting | Default | Meaning |
|---|---|---|
| `review_threshold` | 0.70 | Minimum confidence for automatic verification of legacy events |
| `first_discovery_xp` | 100 | XP for a new species |
| `encounter_xp` | 10 | XP for a new encounter of a known species |
| `encounter_window_hours` | 6 | Time window for one encounter |
| `encounter_radius_m` | 500 | Distance for one encounter, when locations are known |
| `max_encounter_awards_per_species_per_day` | 3 | Daily `NEW_ENCOUNTER` cap per species |
| `max_future_skew_minutes` | 10 | Allowed client clock skew |

Unknown keys and invalid values are rejected. Pass `GamificationConfig(...)` to the service to override settings in code.

## Out of scope

- Identifying individual animals. Encounters are a time and distance heuristic, not re-identification.
- Authentication: `user_id` is trusted as given.
- Revoking XP.
- Levels and badges.

## Tests

```bash
python -m unittest Code/tests/test_observations.py Code/tests/test_gamification.py -v
```

The tests use synthetic events and a fake clock. They cover:

- validation and missing locations
- persistence across reopening and schema-version protection
- history and the collection
- first discovery, encounter time and radius rules, the GPS-less fallback, and out-of-order uploads
- the daily cap against back-dating
- review flows
- idempotent and conflicting requests, including 8 concurrent duplicate submissions
- configuration validation
