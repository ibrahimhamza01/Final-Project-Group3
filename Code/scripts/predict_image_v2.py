#!/usr/bin/env python3
"""Run opt-in WildQuest identification or localized multi-animal inference."""

import argparse
import json
import os
import sys
from pathlib import Path

from predict_image import ROOT, _check_detector_device, _device, _image_path

from wildquest.detection.megadetector import MegaDetector, read_model_bundle
from wildquest.inference.adaptive import MODES, AdaptivePipeline, AdaptivePolicy, AdaptiveResult
from wildquest.inference.classifier import EfficientNetClassifier
from wildquest.inference.pipeline import InferenceError

DEFAULT_CONFIG = ROOT / "Code/configs/inference_v2.json"


def make_detector(settings, device):
    kind = settings["kind"]
    bundle = (ROOT / settings["bundle"]).resolve()
    if kind == "grounding_dino":
        from wildquest.detection.grounding_dino import GroundingDino
        options = {key: value for key, value in settings.items() if key not in {"kind", "bundle"}}
        return GroundingDino(bundle, device=device, **options)
    if kind != "megadetector":
        raise ValueError(f"Unknown detector type: {kind}")
    read_model_bundle(bundle)
    import sparrow_engine
    if device.startswith("cuda:"):
        import onnxruntime
        if "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
            raise RuntimeError("ONNX Runtime CUDAExecutionProvider is unavailable")
    sparrow_engine.init(device=device, model_dir=str(bundle.parent))
    _check_detector_device(sparrow_engine, device)
    return MegaDetector(confidence_threshold=settings["threshold"])


def load_config(path):
    return json.loads(Path(path).read_text())


def main(argv=None, *, stream=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--device", type=_device)
    args = parser.parse_args(argv)
    location = "not_requested"
    stage = "input"
    try:
        config = load_config(args.config)
        image = _image_path(args.image)
        mode = args.mode or config["mode"]
        if mode not in MODES:
            raise ValueError(f"Unknown inference mode: {mode}")
        device = args.device or _device(config["device"])
        policy = AdaptivePolicy(**config["policy"])
        stage = "classifier"
        classifier = EfficientNetClassifier(ROOT / config["checkpoint"], device=device)
        stage = "detector"
        detector = None
        if mode != "full_image":
            location = "error"
            detector = make_detector(config["detector"], device)
        pipeline = AdaptivePipeline(classifier, classifier.species, detector, policy)
        result = pipeline.predict(image, mode=mode)
    except Exception as exc:
        result = AdaptiveResult("error", location, errors=(
            InferenceError(stage, type(exc).__name__, str(exc)),))
    print(json.dumps(result.to_dict(), indent=2, allow_nan=False), file=stream or sys.stdout)
    return {"error": 1, "partial": 3}.get(result.status, 0)


if __name__ == "__main__":
    sys.stdout.flush()
    with os.fdopen(os.dup(sys.stdout.fileno()), "w") as original:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        sys.exit(main(stream=original))
