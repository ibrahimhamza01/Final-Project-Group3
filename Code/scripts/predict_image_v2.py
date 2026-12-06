#!/usr/bin/env python3
"""Run opt-in WildQuest identification or localized multi-animal inference."""

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

from predict_image import ROOT, _device, _image_path

from wildquest.detection.megadetector import MegaDetector, check_detector_device, read_model_bundle
from wildquest.inference.adaptive import MODES, AdaptivePipeline, AdaptivePolicy, AdaptiveResult
from wildquest.inference.classifier import EfficientNetClassifier
from wildquest.inference.pipeline import InferenceError

DEFAULT_CONFIG = ROOT / "Code/configs/inference_v2.json"
IDENTIFICATION_CONFIG = ROOT / "Code/configs/identification_v2.json"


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
    check_detector_device(sparrow_engine, device)
    return MegaDetector(confidence_threshold=settings["threshold"], expected_device=device)


def load_config(path):
    return json.loads(Path(path).read_text())


def _predict(image, config, mode, device, policy, classifier):
    detector = None
    if mode != "full_image":
        try:
            detector = make_detector(config["detector"], device)
        except Exception as exc:
            error = InferenceError("detector", type(exc).__name__, str(exc))
            if mode != "adaptive":
                return AdaptiveResult("error", "error", errors=(error,))
            result = AdaptivePipeline(classifier, classifier.species, policy=policy).predict(
                image, mode="full_image",
            )
            return replace(result, status="partial" if result.whole_image else "error",
                           localization_status="error", errors=(*result.errors, error))
    return AdaptivePipeline(classifier, classifier.species, detector, policy).predict(image, mode=mode)


def main(argv=None, *, stream=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--device", type=_device)
    args = parser.parse_args(argv)
    stage = "input"
    try:
        default_config = IDENTIFICATION_CONFIG if args.mode == "full_image" else DEFAULT_CONFIG
        config = load_config(args.config or default_config)
        image = _image_path(args.image)
        mode = args.mode or config["mode"]
        if mode not in MODES:
            raise ValueError(f"Unknown inference mode: {mode}")
        if mode != "full_image" and "detector" not in config:
            raise ValueError("Localization requires a detector configuration")
        device = args.device or _device(config["device"])
        policy = AdaptivePolicy(**config["policy"])
        stage = "classifier"
        classifier = EfficientNetClassifier(ROOT / config["checkpoint"], device=device)
        result = _predict(image, config, mode, device, policy, classifier)
    except Exception as exc:
        result = AdaptiveResult("error", "not_requested", errors=(
            InferenceError(stage, type(exc).__name__, str(exc)),))
    print(json.dumps(result.to_dict(), indent=2, allow_nan=False), file=stream or sys.stdout)
    return {"error": 1, "partial": 3}.get(result.status, 0)


if __name__ == "__main__":
    sys.stdout.flush()
    with os.fdopen(os.dup(sys.stdout.fileno()), "w") as original:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        sys.exit(main(stream=original))
