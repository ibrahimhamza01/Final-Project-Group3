"""The response format the UI expects from an inference provider, and its parser.

A provider returns a plain dict (JSON-compatible) so a real backend (issue #11)
can replace the mock without changing the UI:

    {
      "status": "ok" | "no_animal" | "error",
      "message": "optional text, required for errors",
      "is_mock": true,
      "warnings": ["optional notes, e.g. one of two animals could not be classified"],
      "detections": [
        {
          "detection_index": 0,                      # original detector position (diagnostic)
          "animal_id": "…", "request_id": "…",        # required together for durable results
          "box": [x_min, y_min, x_max, y_max],      # normalized to 0..1
          "detector_confidence": 0.97,               # MegaDetector score
          "predictions": [                           # classifier output, any order
            {"class_id": 17, "confidence": 0.94},
            {"class_id": 9, "confidence": 0.03}
          ]
        }
      ]
    }

`parse_prediction` validates that dict and turns it into objects the UI renders.
V2 evidence keeps confidence decisions separate from journal verification.
"""

from dataclasses import dataclass
from typing import Optional

from .species import SPECIES

TOP_K = 3
STATUSES = ("ok", "no_animal", "error")


class ResponseError(ValueError):
    """The provider returned something the UI cannot display."""


@dataclass(frozen=True)
class Guess:
    class_id: int
    common_name: str
    scientific_name: str
    confidence: float


@dataclass(frozen=True)
class AnimalResult:
    box: tuple            # (x_min, y_min, x_max, y_max), normalized
    detector_confidence: float
    top: tuple            # up to TOP_K Guess objects, highest confidence first
    detection_index: int = 0
    animal_id: str | None = None
    request_id: str | None = None

    @property
    def best(self) -> Guess:
        return self.top[0]


@dataclass(frozen=True)
class PredictionResult:
    status: str           # "ok", "no_animal" or "error"
    animals: tuple
    message: Optional[str]
    is_mock: bool
    warnings: tuple = ()


def _number(value, name, low=0.0, high=1.0):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ResponseError(f"{name} must be a number, got {value!r}")
    if not low <= value <= high:
        raise ResponseError(f"{name} must be between {low} and {high}, got {value!r}")
    return float(value)


def _guess(raw, where):
    if not isinstance(raw, dict):
        raise ResponseError(f"{where} must be an object")
    class_id = raw.get("class_id")
    if isinstance(class_id, bool) or not isinstance(class_id, int) \
            or not 0 <= class_id < len(SPECIES):
        raise ResponseError(f"{where}.class_id must be an integer 0-{len(SPECIES) - 1}")
    species = SPECIES[class_id]
    confidence = _number(raw.get("confidence"), f"{where}.confidence")
    return Guess(class_id, species.common_name, species.scientific_name, confidence)


def _box(raw, where):
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise ResponseError(f"{where}.box must be [x_min, y_min, x_max, y_max]")
    x0, y0, x1, y1 = (_number(v, f"{where}.box") for v in raw)
    if x1 <= x0 or y1 <= y0:
        raise ResponseError(f"{where}.box must have x_max > x_min and y_max > y_min")
    return (x0, y0, x1, y1)


def _animal(raw, index):
    where = f"detections[{index}]"
    if not isinstance(raw, dict):
        raise ResponseError(f"{where} must be an object")
    predictions = raw.get("predictions")
    if not isinstance(predictions, list) or not predictions:
        raise ResponseError(f"{where}.predictions must be a non-empty list")
    guesses = [_guess(p, f"{where}.predictions[{i}]") for i, p in enumerate(predictions)]
    guesses.sort(key=lambda g: g.confidence, reverse=True)
    detection_index = raw.get("detection_index", index)
    if isinstance(detection_index, bool) or not isinstance(detection_index, int) \
            or detection_index < 0:
        raise ResponseError(f"{where}.detection_index must be a non-negative integer")
    animal_id, request_id = raw.get("animal_id"), raw.get("request_id")
    if animal_id is not None or request_id is not None:
        if not all(isinstance(value, str) and value.strip() for value in (animal_id, request_id)):
            raise ResponseError(f"{where} needs both animal_id and request_id")
    return AnimalResult(
        box=_box(raw.get("box"), where),
        detector_confidence=_number(raw.get("detector_confidence"),
                                    f"{where}.detector_confidence"),
        top=tuple(guesses[:TOP_K]),
        detection_index=detection_index,
        animal_id=animal_id,
        request_id=request_id,
    )


def parse_prediction(response) -> PredictionResult:
    """Validate a provider response. Raises ResponseError if it is malformed."""
    if not isinstance(response, dict):
        raise ResponseError("Response must be an object")
    status = response.get("status")
    if status not in STATUSES:
        raise ResponseError(f"status must be one of {STATUSES}, got {status!r}")
    message = response.get("message")
    is_mock = bool(response.get("is_mock", False))
    warnings = response.get("warnings", [])
    if not isinstance(warnings, list) or not all(isinstance(w, str) for w in warnings):
        raise ResponseError("warnings must be a list of strings")
    warnings = tuple(warnings)

    if status == "error":
        if not isinstance(message, str) or not message.strip():
            raise ResponseError("An error response needs a message")
        return PredictionResult("error", (), message, is_mock, warnings)

    detections = response.get("detections", [])
    if not isinstance(detections, list):
        raise ResponseError("detections must be a list")
    animals = tuple(_animal(d, i) for i, d in enumerate(detections))
    indices = [a.detection_index for a in animals]
    if len(set(indices)) != len(indices):
        raise ResponseError("detection_index values must be unique")
    for field in ("animal_id", "request_id"):
        values = [getattr(animal, field) for animal in animals if animal.animal_id is not None]
        if values and (len(values) != len(animals) or len(set(values)) != len(values)):
            raise ResponseError(f"{field} values must be present and unique for durable results")
    if status == "no_animal" and animals:
        raise ResponseError("status is no_animal but detections were returned")
    if not animals:
        status = "no_animal"
    return PredictionResult(status, animals, message, is_mock, warnings)


def associate_outcomes(result: PredictionResult, outcomes) -> dict:
    """Validate journal links before exposing any status badges or XP in the UI."""
    animals = {animal.animal_id: animal for animal in result.animals if animal.animal_id}
    matched, observation_ids = {}, set()
    for outcome in outcomes:
        animal_id = outcome.get("animal_id")
        animal = animals.get(animal_id)
        if animal is None or animal_id in matched or outcome.get("request_id") != animal.request_id:
            raise ResponseError("Journal outcome does not match a unique identified animal")
        if not outcome.get("error"):
            obs_id = outcome.get("observation_id")
            class_id = outcome.get("class_id")
            if (type(obs_id) is not int or obs_id <= 0 or obs_id in observation_ids
                    or type(class_id) is not int or class_id != animal.best.class_id):
                raise ResponseError("Journal observation does not match the identified animal")
            if outcome.get("outcome") == "DUPLICATE_REQUEST" and (
                    outcome.get("xp_awarded") != 0 or outcome.get("new_species")):
                raise ResponseError("A duplicate journal request cannot award XP")
            observation_ids.add(obs_id)
        matched[animal_id] = outcome
    return matched


def evidence_guesses(evidence, scope):
    """Validate photo-level and localized evidence without inventing geometry."""
    if evidence.get("scope") != scope:
        raise ResponseError(f"Expected {scope} evidence")
    if evidence.get("identification_status") not in ("suggested", "abstained"):
        raise ResponseError("Evidence needs a confidence decision")
    top3 = evidence["classification"]["top3"]
    if len(top3) != TOP_K:
        raise ResponseError("Evidence needs three ranked suggestions")
    ranked = tuple(_guess(item, "suggestion") for item in top3)
    probabilities = evidence["classification"]["probabilities"]
    ranked_ids = {guess.class_id for guess in ranked}
    fourth = max((class_id for class_id in range(len(SPECIES)) if class_id not in ranked_ids),
                 key=probabilities.__getitem__)
    return ranked[0], (*ranked[1:], _guess(
        {"class_id": fourth, "confidence": probabilities[fourth]}, "suggestion",
    ))
