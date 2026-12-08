"""V2 model resources and adapters for historical inference responses."""

from dataclasses import asdict
from functools import cached_property
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from platform import python_version

from app import REPO_ROOT


def _implementation_digest():
    """Fingerprint the source involved in producing and persisting V2 evidence."""
    code = "Code/src/wildquest/"
    paths = (
        "app/providers/inference.py", "app/identification_sessions.py", "app/render.py",
        "app/mock_data/__init__.py", code + "evaluation/pipeline_validation.py",
        *(code + f"classifier/{name}.py" for name in ("backbones", "preprocessing", "model")),
        *(code + f"detection/{name}.py" for name in ("crops", "megadetector")),
        *(code + f"inference/{name}.py" for name in
          ("adaptive", "checkpoint_classifier", "classifier", "model_artifacts", "pipeline", "v2")),
    )
    digest = sha256()
    for path in paths:
        digest.update(path.encode() + b"\0" + sha256((REPO_ROOT / path).read_bytes()).digest())
    return digest.hexdigest()


INFERENCE_IMPLEMENTATION = _implementation_digest()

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


def _package_versions(packages):
    versions = {}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    return versions


def v2_provenance(config, experience, scenario):
    """Resolve the effective policy without opening either model artifact."""
    from app.species import SPECIES
    from wildquest.inference.adaptive import AdaptivePolicy
    from wildquest.inference.v2 import load_v2_config

    discovery = experience == "discovery"
    name = "inference_v2.json" if discovery else "identification_v2.json"
    settings = load_v2_config(REPO_ROOT / "Code/configs" / name)
    provenance = {
        "provider": "v2-demo" if config.is_mock else "v2",
        "evidence_version": 1,
        "implementation_sha256": INFERENCE_IMPLEMENTATION,
        "mode": settings["mode"],
        "config": f"Code/configs/{name}",
        "policy": asdict(AdaptivePolicy(**settings["policy"])),
        "species": [item.scientific_name for item in SPECIES],
        "runtime": {"python": python_version(), **_package_versions(("Pillow",))},
    }
    if config.is_mock:
        from app.mock_data import DATA_DIR

        provenance.update(scenario=scenario, fixture_sha256=sha256(
            (DATA_DIR / "sample_responses.json").read_bytes()).hexdigest())
        return provenance

    provenance["runtime"].update(_package_versions(("torch", "torchvision")))
    provenance["classifier"] = {
        **settings["classifier"], "device": config.classifier_device,
        "checkpoint": str((REPO_ROOT / (config.checkpoint or settings["checkpoint"])).resolve()),
    }
    if discovery:
        provenance["runtime"].update(_package_versions(
            ("sparrow-engine", "sparrow-engine-gpu", "onnxruntime", "onnxruntime-gpu"),
        ))
        detector = settings["detector"]
        provenance["detector"] = {
            **detector, "device": config.detector_device,
            "bundle": str((REPO_ROOT / (config.detector_bundle or detector["bundle"])).resolve()),
        }
    return provenance


def load_app_classifier(settings):
    from wildquest.inference.v2 import load_v2_classifier

    metadata = {k: v for k, v in settings.items() if k not in {"checkpoint", "device"}}
    try:
        return load_v2_classifier({**settings, "classifier": metadata})
    except Exception as exc:
        raise ModelSetupError(f"ConvNeXt-Small 384 could not be loaded: {exc}. "
                              "See Code/docs/app_setup.md or start with --mode mock.") from exc


class DetectorResource:
    """Serialize calls to the process-global SPARROW engine and pin its configuration."""

    def __init__(self):
        from threading import Lock

        self.lock = Lock()
        self.settings = None
        self.detector = None

    def detect(self, settings, image):
        from wildquest.inference.v2 import load_v2_detector

        with self.lock:
            if self.settings is not None and self.settings != settings:
                raise ModelSetupError("MegaDetector settings changed. Restart Streamlit to use a different "
                                      "device or bundle.")
            if self.detector is None:
                try:
                    device = settings["device"]
                    self.detector = load_v2_detector(
                        {key: value for key, value in settings.items() if key != "device"}, device,
                    )
                    self.settings = dict(settings)
                except Exception as exc:
                    raise ModelSetupError(f"MegaDetector could not be loaded: {exc}. "
                                          "See Code/docs/app_setup.md or start with --mode mock.") from exc
            return self.detector.detect_indexed(image)


class V2InferenceProvider:
    """Bind resource access to the resolved policy used by a durable submission."""

    def __init__(self, provenance, classifier_resource, detector_resource):
        from wildquest.inference.adaptive import AdaptivePipeline, AdaptivePolicy

        self.settings = provenance
        self.classifier_resource = classifier_resource
        self.detector_resource = detector_resource
        self.is_mock = provenance["provider"] == "v2-demo"
        self.pipeline = AdaptivePipeline(
            self, provenance["species"], self, AdaptivePolicy(**provenance["policy"]),
        )
        if self.is_mock:
            from app.mock_data import MockInferenceProvider

            self.mock = MockInferenceProvider()

    @cached_property
    def _classifier(self):
        # Retry setup on the next submission attempt. One failure applies to every crop in this attempt.
        try:
            return self.classifier_resource(self.settings["classifier"]), None
        except Exception as exc:
            return None, exc

    def predict_probabilities(self, pixels):
        resource, error = self._classifier
        if error is not None:
            raise error
        classifier, lock = resource
        with lock:
            return classifier.predict_probabilities(pixels)

    def detect_indexed(self, image):
        if self.is_mock:
            detections, errors = self.mock.detect_plan(image, self.settings["scenario"])
            if errors:
                raise RuntimeError(errors[0]["message"])
            return list(detections)
        return self.detector_resource().detect(self.settings["detector"], image)

    def classify(self, pixels, index=None):
        if not self.is_mock:
            return self.pipeline.classify_pixels(pixels)

        from wildquest.inference.adaptive import rank_probabilities

        scenario = self.settings["scenario"]
        response = self.mock.predict(b"", scenario=scenario)
        if response["status"] == "error":
            raise RuntimeError(response["message"])
        detections = response["detections"]
        if not detections:
            detections = self.mock.predict(b"", scenario="uncertain")["detections"]
        predictions = detections[0 if index is None else index]["predictions"]
        remainder = (1 - sum(item["confidence"] for item in predictions))
        remainder /= len(self.pipeline.species) - len(predictions)
        probabilities = [remainder] * len(self.pipeline.species)
        for item in predictions:
            probabilities[item["class_id"]] = item["confidence"]
        return rank_probabilities(probabilities, self.pipeline.species)
