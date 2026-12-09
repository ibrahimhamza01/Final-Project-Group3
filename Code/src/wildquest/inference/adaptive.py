"""Opt-in identification and localization with independently scoped predictions."""

from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from math import fsum
from typing import Protocol

from PIL import Image

from wildquest.detection import Detection, prepare_image
from wildquest.detection.crops import is_valid_pixel_box
from wildquest.evaluation.pipeline_validation import padded_box, unit_number, validate_prediction

from .classifier import ClassificationResult, ProbabilityResult, SpeciesPrediction
from .pipeline import InferenceError

MODES = ("full_image", "legacy_crop", "padded_crop", "crop_fallback", "adaptive")


class IndexedDetector(Protocol):
    def detect_indexed(self, image: Image.Image) -> list[tuple[int, Detection]]: ...


class ProbabilityClassifier(Protocol):
    def predict_probabilities(self, image: Image.Image) -> ProbabilityResult: ...


def rank_probabilities(probabilities, species):
    scores = tuple(probabilities)
    ids = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:3]
    ranked = tuple(SpeciesPrediction(i, species[i], scores[i]) for i in ids)
    result = ProbabilityResult(ClassificationResult(ranked[0], ranked), scores)
    validate_prediction(result, species)
    return result


def margin(result):
    first, second, _ = result.classification.top3
    return first.confidence - second.confidence


def temperature_probs(probabilities, temperature):
    """Equivalent to dividing logits by temperature before softmax."""
    peak = max(probabilities)
    scores = [(p / peak) ** (1 / temperature) for p in probabilities]
    normalizer = fsum(scores)
    return tuple(p / normalizer for p in scores)


def calibrated_result(result, temperature):
    probabilities = temperature_probs(result.probabilities, temperature)
    ranked = tuple(replace(item, confidence=probabilities[item.class_id])
                   for item in result.classification.top3)
    return ProbabilityResult(ClassificationResult(ranked[0], ranked), probabilities)


def combine(full, crop, species, alpha, *, min_full_margin=None):
    """Return a recognition result and its evidence source without looking at labels."""
    if full is None:
        return crop, "crop"
    if crop is None or (min_full_margin is not None and margin(full) >= min_full_margin):
        return full, "full_image"
    if not unit_number(alpha):
        raise ValueError("Fusion alpha must be between 0 and 1")
    if alpha == 1:
        return full, "full_image"
    if alpha == 0:
        return crop, "crop"
    scores = (alpha * a + (1 - alpha) * b
              for a, b in zip(full.probabilities, crop.probabilities, strict=True))
    return rank_probabilities(scores, species), "fusion"


@dataclass(frozen=True)
class AdaptivePolicy:
    padding: float = 0.15
    alpha: float = 0.5
    min_full_margin: float | None = None
    confidence_threshold: float | None = None
    confidence_by_source: dict[str, float] = field(default_factory=dict)
    temperature_by_source: dict[str, float] = field(default_factory=dict)
    minimum_margin: float | None = None
    review_disagreement: bool = False
    minimum_crop_side: int = 16

    def __post_init__(self):
        for field in ("padding", "alpha", "min_full_margin", "confidence_threshold", "minimum_margin"):
            value = getattr(self, field)
            if (value is not None or field in {"padding", "alpha"}) and not unit_number(value):
                raise ValueError(f"{field} must be between 0 and 1")
        sources = {"full_image", "crop", "legacy_crop", "fusion"}
        for field_name, predicate in (("confidence_by_source", unit_number),
                                      ("temperature_by_source", lambda t: type(t) in (int, float) and .1 <= t <= 10)):
            mapping = getattr(self, field_name)
            if (not isinstance(mapping, dict) or set(mapping) - sources or not all(map(predicate, mapping.values()))):
                raise ValueError(f"Invalid {field_name} settings")
            object.__setattr__(self, field_name, dict(mapping))
        if type(self.minimum_crop_side) is not int or self.minimum_crop_side < 1:
            raise ValueError("minimum_crop_side must be a positive integer")
        if type(self.review_disagreement) is not bool:
            raise ValueError("review_disagreement must be a boolean")


@dataclass(frozen=True)
class Evidence:
    scope: str
    source: str
    classification: ProbabilityResult
    review_reasons: tuple[str, ...]
    detection_id: str | None = None
    detection_index: int | None = None
    detection: Detection | None = None
    crop_box: tuple[int, int, int, int] | None = None
    disagreement: bool | None = None
    calibration_temperature: float | None = None
    raw_confidence: float | None = None

    def to_dict(self):
        data = asdict(self)
        classification = data["classification"]
        data["classification"] = {**classification["classification"],
                                  "probabilities": classification["probabilities"],
                                  "top1_top2_margin": margin(self.classification)}
        data.update(
            identification_status="abstained" if self.review_reasons else "suggested",
            verification_status="pending_review",
            automatic_xp_eligible=False,
            unsupported_species_status=("possible" if {"low_confidence", "small_class_margin"}
                                        <= set(self.review_reasons) else "unassessed"),
        )
        return data


@dataclass(frozen=True)
class AdaptiveResult:
    status: str
    localization_status: str
    oriented_size: tuple[int, int] | None = None
    whole_image: Evidence | None = None
    localized: tuple[Evidence, ...] = ()
    errors: tuple[InferenceError, ...] = ()
    detector_calls: int = 0
    classifier_calls: int = 0
    accepted_detections: int | None = None

    def to_dict(self):
        data = asdict(self)
        data["whole_image"] = self.whole_image.to_dict() if self.whole_image else None
        data["localized"] = [item.to_dict() for item in self.localized]
        return data


@dataclass(frozen=True)
class PlannedAnimal:
    index: int
    detection: Detection
    crop_box: tuple[int, int, int, int]


@dataclass(frozen=True)
class DetectionPlan:
    animals: tuple[PlannedAnimal, ...]
    accepted_count: int
    errors: tuple[InferenceError, ...]


class AdaptivePipeline:
    """Reuse model instances across requests. Detection IDs are response-local."""

    def __init__(self, classifier: ProbabilityClassifier, species, detector: IndexedDetector | None = None,
                 policy: AdaptivePolicy | None = None):
        self.classifier = classifier
        self.species = tuple(species)
        self.detector = detector
        self.policy = policy if policy is not None else AdaptivePolicy()

    def _evidence(self, result, scope, source, *, disagreement=None, **box_data):
        reasons = []
        policy = self.policy
        temperature = policy.temperature_by_source.get(source)
        raw_confidence = result.classification.primary.confidence
        if temperature is not None:
            result = calibrated_result(result, temperature)
        confidence_threshold = policy.confidence_by_source.get(source, policy.confidence_threshold)
        if confidence_threshold is not None and result.classification.primary.confidence < confidence_threshold:
            reasons.append("low_confidence")
        if policy.minimum_margin is not None and margin(result) < policy.minimum_margin:
            reasons.append("small_class_margin")
        if policy.review_disagreement and disagreement:
            reasons.append("full_crop_disagreement")
        box = box_data.get("crop_box")
        if box and min(box[2] - box[0], box[3] - box[1]) < policy.minimum_crop_side:
            reasons.append("small_crop")
        return Evidence(scope, source, result, tuple(reasons), disagreement=disagreement,
                        calibration_temperature=temperature, raw_confidence=raw_confidence, **box_data)

    def classify_pixels(self, pixels):
        """Validate raw classifier output before it is used for any evidence."""
        result = self.classifier.predict_probabilities(pixels)
        validate_prediction(result, self.species)
        return result

    def detection_plan(self, source, *, mode="adaptive"):
        """Freeze original detector indices and crop geometry in oriented pixels."""
        if self.detector is None:
            raise ValueError("A detector is required for localization")
        detections = self.detector.detect_indexed(source)
        if not isinstance(detections, list):
            raise TypeError("Expected an indexed detection list")

        animals, errors = [], []
        indices = Counter(item[0] for item in detections
                          if isinstance(item, (list, tuple)) and len(item) == 2
                          and type(item[0]) is int and item[0] >= 0)
        duplicates = {index for index, count in indices.items() if count > 1}
        errors.extend(InferenceError("detector", "ValueError", "Duplicate detector index", index)
                      for index in sorted(duplicates))
        for item in detections:
            index = None
            stage = "detector"
            try:
                if not isinstance(item, (list, tuple)) or len(item) != 2:
                    raise ValueError("Expected an indexed animal detection")
                index, detection = item
                if type(index) is int and index in duplicates:
                    continue
                if (type(index) is not int or index < 0
                        or not isinstance(detection, Detection) or detection.category != "animal"
                        or not unit_number(detection.confidence)):
                    raise ValueError("Invalid indexed animal detection")
                stage = "crop"
                if not is_valid_pixel_box(detection.box, source.size):
                    raise ValueError("Invalid oriented detector box")
                crop_box = (detection.box if mode == "legacy_crop"
                            else padded_box(detection.box, source.size, self.policy.padding))
                animals.append(PlannedAnimal(index, detection, crop_box))
            except Exception as exc:
                errors.append(InferenceError(stage, type(exc).__name__, str(exc),
                                             index if type(index) is int else None))
        return DetectionPlan(tuple(animals), len(detections), tuple(errors))

    def whole_evidence(self, full):
        return self._evidence(full, "whole_image", "full_image")

    def localized_evidence(self, animal, crop, *, full=None, mode="adaptive"):
        """Build localized evidence. Supply full only for the adaptive single-animal route."""
        result = crop
        source = "legacy_crop" if mode == "legacy_crop" else "crop"
        disagreement = None
        if full is not None:
            disagreement = full.classification.primary.class_id != crop.classification.primary.class_id
            result, source = combine(full, crop, self.species, self.policy.alpha,
                                     min_full_margin=self.policy.min_full_margin)
        return self._evidence(
            result, "localized", source, disagreement=disagreement,
            detection_id=f"animal-{animal.index}", detection_index=animal.index,
            detection=animal.detection, crop_box=animal.crop_box,
        )

    def predict(self, image, *, mode="adaptive"):
        if mode not in MODES:
            raise ValueError(f"Unknown inference mode: {mode}")
        try:
            source = prepare_image(image)
            if not source.width or not source.height:
                raise ValueError("Photograph must have positive dimensions")
        except Exception as exc:
            error = InferenceError("input", type(exc).__name__, str(exc))
            return AdaptiveResult("error", "not_requested", errors=(error,))

        errors, localized = [], []
        full = None
        classifier_calls = detector_calls = 0
        accepted_count = None
        localization = "not_requested"

        def classify(pixels, index=None):
            nonlocal classifier_calls
            try:
                classifier_calls += 1
                return self.classify_pixels(pixels)
            except Exception as exc:
                errors.append(InferenceError("classifier", type(exc).__name__, str(exc), index))
                return None

        if mode in {"full_image", "adaptive"}:
            full = classify(source)
        if mode != "full_image":
            try:
                if self.detector is not None:
                    detector_calls += 1
                plan = self.detection_plan(source, mode=mode)
            except Exception as exc:
                errors.append(InferenceError("detector", type(exc).__name__, str(exc)))
                localization = "error"
            else:
                accepted_count = plan.accepted_count
                localization = "no_qualifying_detection"
                errors.extend(plan.errors)
                for animal in plan.animals:
                    try:
                        crop = source.crop(animal.crop_box)
                    except Exception as exc:
                        errors.append(InferenceError("crop", type(exc).__name__, str(exc), animal.index))
                        continue
                    localization = "detected"
                    crop_result = classify(crop, animal.index)
                    if crop_result is None:
                        continue
                    paired_full = full if mode == "adaptive" and accepted_count == 1 else None
                    localized.append(self.localized_evidence(
                        animal, crop_result, full=paired_full, mode=mode,
                    ))
                if mode == "crop_fallback" and not accepted_count:
                    full = classify(source)

        whole = self.whole_evidence(full) if full is not None else None
        evidence = [*localized, *([whole] if whole else [])]
        if errors:
            status = "partial" if evidence else "error"
        elif localization == "no_qualifying_detection":
            status = "no_detection"
        elif evidence and all(item.review_reasons for item in (localized or [whole])):
            status = "abstained"
        else:
            status = "ok"
        return AdaptiveResult(status, localization, source.size, whole, tuple(localized), tuple(errors),
                              detector_calls, classifier_calls, accepted_count)
