#!/usr/bin/env python3
"""Run WildQuest V2 identification or localized multi-animal inference."""

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

from predict_image import ROOT, _device, _image_path

from wildquest.inference.adaptive import MODES, AdaptivePipeline, AdaptivePolicy, AdaptiveResult
from wildquest.inference.pipeline import InferenceError
from wildquest.inference.v2 import load_v2_classifier, load_v2_config as load_config
from wildquest.inference.v2 import load_v2_detector as make_detector

DEFAULT_CONFIG = ROOT / "Code/configs/inference_v2.json"
IDENTIFICATION_CONFIG = ROOT / "Code/configs/identification_v2.json"
LEGACY_ADAPTIVE_CONFIG = ROOT / "Code/configs/inference_v2_efficientnet.json"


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
        default_config = DEFAULT_CONFIG
        if args.mode == "full_image":
            default_config = IDENTIFICATION_CONFIG
        elif args.mode in ("legacy_crop", "padded_crop", "crop_fallback"):
            default_config = LEGACY_ADAPTIVE_CONFIG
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
        classifier = load_v2_classifier(config, device=device)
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
