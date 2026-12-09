"""Resolve V2 inference configurations and load their reusable models."""

import hashlib
import json
from pathlib import Path

from wildquest.detection.megadetector import MegaDetector, check_detector_device, read_model_bundle

from .classifier import _CONFIG_DIR, EfficientNetClassifier

_ROOT = _CONFIG_DIR.parents[1]
_SELECTED_POLICIES = (
    _CONFIG_DIR.parent / "experiments/classifier_improvement/results/selected_policies.json"
)
_CHECKPOINT_METADATA = (
    "arch", "image_size", "resize_short_edge", "preprocessing", "dataset",
    "checkpoint_bytes", "provenance_sha256",
)
# Both files were verified against the detector trace in the independent Issue #32 review.
_SELECTED_DETECTOR_METADATA = {
    "manifest_sha256": "56ecf2dc6f43442d8710ea4d3d4b239b3032373fe6b85298a5befede3bb207fe",
    "labels_sha256": "71bd370ed7edc514c5acfc2fc352363b17585fe6ea7934a32f8933776ba94171",
}


def load_v2_config(path):
    """Resolve the selected policy or return a self-contained legacy configuration."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if "selected_policy" not in config:
        return config

    mode = config.pop("selected_policy")
    if mode not in ("full_image", "adaptive") or config["mode"] != mode:
        raise ValueError("Selected V2 inference policy must match the configured mode")
    if config.keys() - {"mode", "device", "detector_bundle"}:
        raise ValueError("Selected V2 configs take their classifier and policy from selected_policies.json")
    selected = json.loads(_SELECTED_POLICIES.read_text(encoding="utf-8"))[mode]
    config["checkpoint"] = selected["checkpoint"]
    config["classifier"] = {
        key: selected[key] for key in ("candidate", "checkpoint_sha256", *_CHECKPOINT_METADATA)
    }
    config["policy"] = selected["target_95_accuracy_policy"]
    if mode == "adaptive":
        detector = selected["detector"]
        bundle = config.pop("detector_bundle")
        if Path(bundle).name != detector["model"]:
            raise ValueError("Detector bundle must match the selected V2 detector")
        config["detector"] = {
            "kind": "megadetector", "bundle": bundle, "threshold": detector["threshold"],
            "onnx_sha256": detector["onnx_sha256"], **_SELECTED_DETECTOR_METADATA,
        }
    return config


def load_v2_classifier(config, *, device=None):
    """Load once and pass the returned raw-probability classifier to one or more pipelines."""
    device = config["device"] if device is None else device
    checkpoint = _ROOT / config["checkpoint"]
    if "classifier" not in config:
        return EfficientNetClassifier(checkpoint, device=device)

    from .checkpoint_classifier import CheckpointClassifier

    selected = config["classifier"]
    digest = selected["checkpoint_sha256"]
    return CheckpointClassifier(
        checkpoint, device=device, checkpoint_sha256=digest,
        received={selected["candidate"]: (digest, selected["provenance_sha256"])},
        expected_metadata={key: selected[key] for key in _CHECKPOINT_METADATA},
    )


def load_v2_detector(settings, device):
    """Load the configured detector, verifying every pinned bundle file first."""
    kind = settings["kind"]
    bundle = (_ROOT / settings["bundle"]).resolve()
    if kind == "grounding_dino":
        from wildquest.detection.grounding_dino import GroundingDino
        options = {key: value for key, value in settings.items() if key not in {"kind", "bundle"}}
        return GroundingDino(bundle, device=device, **options)
    if kind != "megadetector":
        raise ValueError(f"Unknown detector type: {kind}")

    manifest, _, weights = read_model_bundle(bundle)
    for path, field, label in (
        (manifest, "manifest_sha256", "manifest"),
        (bundle / "labels.txt", "labels_sha256", "labels"),
        (weights, "onnx_sha256", "ONNX"),
    ):
        if field in settings:
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != settings[field]:
                raise ValueError(f"Selected detector {label} SHA-256 mismatch: {path}")

    import sparrow_engine

    if device.startswith("cuda:"):
        import onnxruntime
        if "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
            raise RuntimeError("ONNX Runtime CUDAExecutionProvider is unavailable")
    sparrow_engine.init(device=device, model_dir=str(bundle.parent))
    check_detector_device(sparrow_engine, device)
    return MegaDetector(confidence_threshold=settings["threshold"], expected_device=device)
