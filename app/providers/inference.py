"""Real species identification: the existing MegaDetector + EfficientNet pipeline (#11).

The app never re-implements detection or classification. It loads the shared
``InferencePipeline`` once, runs it on an uploaded photo, and converts the result
into the UI response format documented in ``app/contracts.py``.
"""

from dataclasses import asdict
from pathlib import Path

STAGE_LABELS = {
    "input": "The photo could not be read",
    "detector": "Animal detection failed",
    "crop": "An animal could not be cropped",
    "classifier": "Species classification failed",
}


class ModelSetupError(RuntimeError):
    """The real models are missing or could not be loaded."""


def _clamp(value: float) -> float:
    return min(1.0, max(0.0, value))


def normalize_box(box_xyxy, oriented_size):
    """Pixel [left, top, right, bottom] -> fractions of the oriented image width/height."""
    width, height = oriented_size
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size {oriented_size!r}")
    left, top, right, bottom = box_xyxy
    return [_clamp(left / width), _clamp(top / height),
            _clamp(right / width), _clamp(bottom / height)]


def describe_failure(error: dict) -> str:
    label = STAGE_LABELS.get(error.get("stage"), "Identification failed")
    index = error.get("detection_index")
    animal = f" (detected animal {index + 1})" if isinstance(index, int) else ""
    message = error.get("message") or error.get("error_type") or "unknown error"
    return f"{label}{animal}: {message}"


def detector_indices(predictions, errors):
    """The detector-output index of each successful prediction.

    The pipeline lists successful predictions in detector order and reports every failed
    crop with its ``detection_index``. Every detector index is therefore either a failure
    or the next prediction. An explicit index takes precedence. These indices describe
    this result only.
    """
    failed = {e.get("detection_index") for e in errors
              if isinstance(e.get("detection_index"), int)}
    indices, candidate = [], 0
    for prediction in predictions:
        explicit = prediction.get("detection_index")
        if isinstance(explicit, int) and not isinstance(explicit, bool):
            indices.append(explicit)
            candidate = max(candidate, explicit + 1)
            continue
        while candidate in failed:
            candidate += 1
        indices.append(candidate)
        candidate += 1
    return indices


def adapt_inference_result(result: dict) -> dict:
    """Convert ``PhotoInferenceResult.to_dict()`` into the app's prediction response.

    ok -> ok; no_detection -> no_animal; error -> error; partial -> ok with warnings
    describing the animals that failed.
    """
    status = result.get("status")
    errors = result.get("errors") or []
    if status == "error":
        message = describe_failure(errors[0]) if errors else "Identification failed."
        return {"status": "error", "message": message, "is_mock": False}
    if status == "no_detection":
        return {"status": "no_animal", "detections": [], "is_mock": False}
    if status not in ("ok", "partial"):
        return {"status": "error", "message": f"Unknown inference status {status!r}",
                "is_mock": False}

    size = result.get("oriented_size")
    if not size or len(size) != 2:
        return {"status": "error", "message": "Inference result has no image size",
                "is_mock": False}
    detections = []
    indices = detector_indices(result.get("predictions") or [], errors)
    for prediction, index in zip(result.get("predictions") or [], indices):
        detections.append({
            "detection_index": index,
            "box": normalize_box(prediction["box_xyxy"], size),
            "detector_confidence": float(prediction["detector_confidence"]),
            "predictions": [{"class_id": int(item["class_id"]),
                             "confidence": float(item["confidence"])}
                            for item in prediction["top3"]],
        })
    if not detections:  # partial with nothing usable
        message = describe_failure(errors[0]) if errors else "No animal could be identified."
        return {"status": "error", "message": message, "is_mock": False}
    return {"status": "ok", "detections": detections, "is_mock": False,
            "warnings": [describe_failure(error) for error in errors]}


class RealInferenceProvider:
    """Runs the shared InferencePipeline on an already EXIF-oriented RGB image."""

    is_mock = False

    def detect_plan(self, image, scenario=None):
        detections, errors = self.pipeline.detect_animals(image)
        return detections, [asdict(error) for error in errors]

    def classify_animal(self, image, index, detection, scenario=None):
        from wildquest.inference import InferenceError

        result = self.pipeline.classify_detection(image, detection, index)
        if isinstance(result, InferenceError):
            return None, asdict(result)
        classification = result.classification
        return ([{"class_id": item.class_id, "confidence": item.confidence}
                 for item in classification.top3], None)

    def __init__(self, pipeline):
        self.pipeline = pipeline

    def predict(self, image_bytes: bytes, filename: str = "", scenario=None, image=None) -> dict:
        """`image` is the EXIF-oriented RGB photo the UI displays, so boxes line up with it.
        `scenario` only applies to the mock provider."""
        if image is None:
            from app.render import load_image

            image = load_image(image_bytes)
        return adapt_inference_result(self.pipeline.predict(image).to_dict())


def check_model_files(config) -> None:
    """Fail early, with setup instructions, if a model file is missing."""
    missing = []
    if not Path(config.checkpoint).is_file():
        missing.append(f"classifier checkpoint: {config.checkpoint}")
    if not (Path(config.detector_bundle) / "manifest.toml").is_file():
        missing.append(f"MegaDetector bundle (manifest.toml): {config.detector_bundle}")
    if missing:
        raise ModelSetupError(
            "Real mode needs the trained models, but these were not found:\n- "
            + "\n- ".join(missing)
            + "\n\nSee Code/docs/app_setup.md for setup, or start the clearly labelled demo "
              "mode with: streamlit run app/streamlit_app.py -- --mode mock")


def build_real_pipeline(config):
    """Load MegaDetector and EfficientNet once. Raises ModelSetupError with a clear reason."""
    check_model_files(config)
    try:
        from wildquest.detection.megadetector import MegaDetector, read_model_bundle
        from wildquest.inference import EfficientNetClassifier, InferencePipeline
    except ImportError as exc:
        raise ModelSetupError(f"Model packages are not installed ({exc}). "
                              "Install Code/requirements.txt.") from exc
    bundle = Path(config.detector_bundle).resolve()
    try:
        read_model_bundle(bundle)
        import sparrow_engine

        sparrow_engine.init(device=config.detector_device, model_dir=str(bundle.parent))
        active = sparrow_engine.active_device()
        if active != config.detector_device:
            raise RuntimeError(f"requested detector device {config.detector_device}, "
                               f"but SPARROW-Engine is using {active}")
        detector = MegaDetector(confidence_threshold=config.detector_threshold)
    except Exception as exc:
        raise ModelSetupError(f"MegaDetector could not be loaded: {exc}") from exc
    try:
        classifier = EfficientNetClassifier(config.checkpoint, device=config.classifier_device)
    except Exception as exc:
        raise ModelSetupError(f"The species classifier could not be loaded: {exc}") from exc
    return InferencePipeline(detector, classifier)
