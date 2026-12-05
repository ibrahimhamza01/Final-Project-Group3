"""Run animal detection and crop classification on a single photograph."""

from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from typing import Literal, Protocol

from PIL import Image

from wildquest.detection import Detection, box_area_ratio, box_iou, crop_animal, prepare_image
from wildquest.detection.crops import ImageSource, is_valid_pixel_box

from .classifier import ClassificationResult

DEFAULT_CROP_PADDING = 0.15
DEFAULT_MIN_BOX_AREA_RATIO = 0.005
DEFAULT_NMS_IOU_THRESHOLD = 0.50
DEFAULT_FALLBACK_MIN_CONFIDENCE = 0.25

InferenceStatus = Literal["ok", "no_detection", "partial", "error"]
InferenceStage = Literal["input", "detector", "crop", "classifier"]


class _Detector(Protocol):
    def detect(self, image: Image.Image) -> list[Detection]: ...


class _Classifier(Protocol):
    def predict(self, crop: Image.Image) -> ClassificationResult: ...


@dataclass(frozen=True)
class AnimalPrediction:
    """The detector record and species predictions for the same crop."""

    detection: Detection
    classification: ClassificationResult

    def to_dict(self) -> dict:
        """Return the animal's box and scores as JSON-compatible values."""
        primary = self.classification.primary
        return {
            "box_xyxy": list(self.detection.box),
            "category": self.detection.category,
            "detector_confidence": self.detection.confidence,
            "class_id": primary.class_id,
            "scientific_name": primary.scientific_name,
            "classification_confidence": primary.confidence,
            "top3": [asdict(item) for item in self.classification.top3],
        }


@dataclass(frozen=True)
class InferenceError:
    """A failed stage and, for crop-level failures, a zero-based detector index."""

    stage: InferenceStage
    error_type: str
    message: str
    detection_index: int | None = None


@dataclass(frozen=True)
class PhotoInferenceResult:
    """A photograph's outcome and any successful predictions in detector order.

    Partial results contain both predictions and errors. The oriented size is
    (width, height) in the same pixel grid as the half-open XYXY boxes.
    """

    status: InferenceStatus
    oriented_size: tuple[int, int] | None = None
    predictions: tuple[AnimalPrediction, ...] = ()
    errors: tuple[InferenceError, ...] = ()

    def to_dict(self) -> dict:
        """Return a JSON-compatible representation of this result."""
        return {
            "status": self.status,
            "oriented_size": list(self.oriented_size) if self.oriented_size is not None else None,
            "predictions": [item.to_dict() for item in self.predictions],
            "errors": [asdict(error) for error in self.errors],
        }


class InferencePipeline:
    """Reuse one detector and one loaded classifier across photographs."""

    def __init__(
        self,
        detector: _Detector,
        classifier: _Classifier,
        *,
        crop_padding: float = DEFAULT_CROP_PADDING,
        fallback_to_full_image: bool = True,
        min_box_area_ratio: float = DEFAULT_MIN_BOX_AREA_RATIO,
        nms_iou_threshold: float | None = DEFAULT_NMS_IOU_THRESHOLD,
        fallback_min_confidence: float = DEFAULT_FALLBACK_MIN_CONFIDENCE,
    ):
        if (isinstance(crop_padding, bool) or not isinstance(crop_padding, (int, float))
                or not isfinite(crop_padding) or crop_padding < 0):
            raise ValueError("crop_padding must be a finite non-negative number")
        if (isinstance(min_box_area_ratio, bool) or not isinstance(min_box_area_ratio, (int, float))
                or not isfinite(min_box_area_ratio) or not 0.0 <= min_box_area_ratio <= 1.0):
            raise ValueError("min_box_area_ratio must be between 0 and 1")
        if nms_iou_threshold is not None and (
            isinstance(nms_iou_threshold, bool) or not isinstance(nms_iou_threshold, (int, float))
            or not isfinite(nms_iou_threshold) or not 0.0 < nms_iou_threshold <= 1.0
        ):
            raise ValueError("nms_iou_threshold must be None or in (0, 1]")
        if (isinstance(fallback_min_confidence, bool) or not isinstance(fallback_min_confidence, (int, float))
                or not isfinite(fallback_min_confidence) or not 0.0 <= fallback_min_confidence <= 1.0):
            raise ValueError("fallback_min_confidence must be between 0 and 1")
        self._detector = detector
        self._classifier = classifier
        self._crop_padding = float(crop_padding)
        self._fallback_to_full_image = bool(fallback_to_full_image)
        self._min_box_area_ratio = float(min_box_area_ratio)
        self._nms_iou_threshold = float(nms_iou_threshold) if nms_iou_threshold is not None else None
        self._fallback_min_confidence = float(fallback_min_confidence)

    def predict(self, image: ImageSource) -> PhotoInferenceResult:
        """Detect and classify each animal in a path or in-memory PIL photograph."""
        try:
            if not isinstance(image, (str, Path, Image.Image)):
                raise TypeError("Expected a filesystem path or PIL image")
            source = prepare_image(image)
            if source.width == 0 or source.height == 0:
                raise ValueError("Photograph must have positive width and height")
        except Exception as exc:
            location = f" {image!s}" if isinstance(image, (str, Path)) else ""
            error = InferenceError("input", type(exc).__name__, f"Could not read photograph{location}: {exc}")
            return PhotoInferenceResult("error", errors=(error,))

        detections, plan_errors = self.detect_animals(source)
        if not detections and not plan_errors:
            return PhotoInferenceResult("no_detection", source.size)

        predictions = []
        errors = list(plan_errors)
        for index, detection in detections:
            result = self.classify_detection(source, detection, index)
            if isinstance(result, InferenceError):
                errors.append(result)
            else:
                predictions.append(result)
        errors.sort(key=lambda error: -1 if error.detection_index is None else error.detection_index)
        status: InferenceStatus = "ok"
        if errors:
            status = "partial" if predictions else "error"
        return PhotoInferenceResult(status, source.size, tuple(predictions), tuple(errors))

    def detect_animals(
        self, source: Image.Image,
    ) -> tuple[tuple[tuple[int, Detection], ...], tuple[InferenceError, ...]]:
        """Plan all usable detections on an oriented RGB image, without classifying."""
        try:
            detections = self._detector.detect(source)
            if not isinstance(detections, list):
                raise TypeError("Detector must return a list of Detection records")
        except Exception as exc:
            return (), (InferenceError("detector", type(exc).__name__, str(exc)),)

        plan, errors = [], []
        for index, detection in enumerate(detections):
            if not isinstance(detection, Detection):
                errors.append(InferenceError("detector", "TypeError", "Expected a Detection record", index))
                continue
            if not is_valid_pixel_box(detection.box, source.size):
                message = (f"Invalid detector box for a {source.width}×{source.height} "
                           f"image: {detection.box!r}")
                errors.append(InferenceError("crop", "ValueError", message, index))
                continue
            confidence = detection.confidence
            if (isinstance(confidence, bool) or not isinstance(confidence, (int, float))
                    or not 0 <= confidence <= 1):
                errors.append(InferenceError("detector", "ValueError", "Invalid detection confidence", index))
                continue
            plan.append((index, detection))

        plan = self._filter_and_deduplicate_plan(plan, source.size)
        if not errors and self._fallback_to_full_image:
            if not plan or max(det.confidence for _, det in plan) < self._fallback_min_confidence:
                plan = [(0, Detection("animal", 0.0, (0, 0, source.width, source.height)))]
        return tuple(plan), tuple(errors)

    def _filter_and_deduplicate_plan(
        self,
        plan: list[tuple[int, Detection]],
        size: tuple[int, int],
    ) -> list[tuple[int, Detection]]:
        """Drop tiny fragment boxes and suppress highly overlapping duplicates."""
        if self._min_box_area_ratio > 0.0:
            plan = [
                (index, detection)
                for index, detection in plan
                if box_area_ratio(detection.box, size) >= self._min_box_area_ratio
            ]
        if self._nms_iou_threshold is None or len(plan) <= 1:
            return plan

        kept: list[tuple[int, Detection]] = []
        for index, detection in sorted(plan, key=lambda item: (-item[1].confidence, item[0])):
            if any(box_iou(kept_det.box, detection.box) >= self._nms_iou_threshold for _, kept_det in kept):
                continue
            kept.append((index, detection))
        kept.sort(key=lambda item: item[0])
        return kept

    def classify_detection(
        self, source: Image.Image, detection: Detection, index: int | None = None,
    ) -> AnimalPrediction | InferenceError:
        """Classify just the saved half-open box on the same oriented RGB image."""
        try:
            if not is_valid_pixel_box(detection.box, source.size):
                raise ValueError(f"Invalid detector box for a {source.width}×{source.height} image: {detection.box!r}")
            if detection.box == (0, 0, source.width, source.height):
                crop = source
            else:
                crop = crop_animal(source, detection.box, padding=self._crop_padding)
            if crop is None or crop.width == 0 or crop.height == 0:
                raise ValueError(f"Detector box did not yield a nonempty crop: {detection.box}")
        except Exception as exc:
            return InferenceError("crop", type(exc).__name__, str(exc), index)

        try:
            classification = self._classifier.predict(crop)
            if not isinstance(classification, ClassificationResult):
                raise TypeError("Classifier must return a ClassificationResult")
        except Exception as exc:
            return InferenceError("classifier", type(exc).__name__, str(exc), index)
        return AnimalPrediction(detection, classification)
