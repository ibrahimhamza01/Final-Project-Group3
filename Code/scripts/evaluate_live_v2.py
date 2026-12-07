#!/usr/bin/env python3
"""Reproduce or report the historical EfficientNet V2 validation run."""

import argparse
import json
import sys
from dataclasses import asdict
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image

from predict_image import _device
from predict_image_v2 import DEFAULT_CONFIG, LEGACY_ADAPTIVE_CONFIG, ROOT, load_config, make_detector
from wildquest.detection.megadetector import read_model_bundle
from wildquest.evaluation.cv_validation_reports import dump
from wildquest.evaluation.improvement import BASELINE, MEGA
from wildquest.evaluation.pipeline_validation import sha256, validation_selection, verified_image_bytes
from wildquest.inference.adaptive import AdaptivePipeline, AdaptivePolicy, AdaptiveResult
from wildquest.inference.classifier import EfficientNetClassifier
from wildquest.inference.pipeline import InferenceError


SELECTED_POLICY = AdaptivePolicy(
    padding=0.15, alpha=0.50, minimum_margin=0.15,
    temperature_by_source={"full_image": 1.50, "crop": 1.60},
    confidence_by_source={"full_image": 0.70, "crop": 0.65, "fusion": 0.50},
)


class InferenceTrace:
    """Capture inputs to policy decisions while calling the actual detector and classifier."""

    def __init__(self, detector, classifier):
        self.detector = detector
        self.classifier = classifier
        self.reset()

    def reset(self):
        self.detections = None
        self.classifications = []

    def detect_indexed(self, image):
        detections = self.detector.detect_indexed(image)
        self.detections = detections
        return detections

    def predict_probabilities(self, image):
        self.classifications.append(None)
        result = self.classifier.predict_probabilities(image)
        self.classifications[-1] = result
        return result

    def to_dict(self):
        return {
            "detections": None if self.detections is None else [
                {"index": index, **asdict(detection)} for index, detection in self.detections
            ],
            "classifications": [asdict(result) if result else None for result in self.classifications],
        }


def metadata(config_path, config, rows, manifest_sha):
    device = _device(config["device"])
    if not device.startswith("cuda:"):
        raise ValueError("Use the selected CUDA inference configuration")
    bundle = ROOT / MEGA
    manifest, _, weights = read_model_bundle(bundle)
    artifact_paths = [config_path.resolve(), ROOT / BASELINE, manifest, weights, bundle / "labels.txt"]
    code_paths = [ROOT / "Code/src/wildquest" / f for f in (
        "inference/adaptive.py", "inference/classifier.py", "inference/pipeline.py", "inference/v2.py",
        "detection/megadetector.py", "detection/crops.py", "classifier/dataset.py",
        "classifier/model.py", "evaluation/pipeline_validation.py", "evaluation/live_v2.py",
    )]
    code_paths.extend(ROOT / "Code/scripts" / name for name in (
        "evaluate_live_v2.py", "predict_image_v2.py", "predict_image.py",
    ))
    return {
        "config": config, "manifest_sha256": manifest_sha,
        "mapping_sha256": sha256(ROOT / "Code/configs/class_mapping.json"),
        "artifacts": {str(path): sha256(path) for path in artifact_paths},
        "inference_code": {str(path.relative_to(ROOT)): sha256(path) for path in code_paths},
        "photo_ids": [row["photo_id"] for row in rows], "gpu": torch.cuda.get_device_name(device),
        "software": {package: version(package) for package in (
            "torch", "torchvision", "pillow", "sparrow-engine-gpu", "onnxruntime-gpu",
        )},
    }


def read_attempts(path, ids, *, repair_tail=False):
    attempts = []
    with path.open("rb+" if repair_tail else "rb") as stream:
        tail_offset = None
        while line := stream.readline():
            if repair_tail and not line.endswith(b"\n"):
                tail_offset = stream.tell() - len(line)
                break
            attempts.append(json.loads(line))
        if [row["photo_id"] for row in attempts] != ids[:len(attempts)]:
            raise ValueError("Attempt file does not match the frozen validation prefix")
        if tail_offset is not None:
            stream.truncate(tail_offset)
    return attempts


def run(config_path, output, *, resume=False, report_only=False):
    if not output.resolve().is_relative_to(ROOT / "outputs/cv_improvement"):
        raise ValueError("Write live attempts under the Git-ignored outputs/cv_improvement directory")
    if not (resume or report_only):
        output.mkdir(parents=True, exist_ok=False)
    import fcntl
    with (output / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run_locked(config_path, output, resume=resume, report_only=report_only)


def _run_locked(config_path, output, *, resume, report_only):
    config = load_config(config_path)
    policy = AdaptivePolicy(**config["policy"])
    if (config["mode"] != "adaptive" or config["checkpoint"] != BASELINE
            or config["detector"] != {"kind": "megadetector", "bundle": MEGA, "threshold": 0.20}
            or policy != SELECTED_POLICY):
        raise ValueError("Live comparison requires the selected baseline checkpoint and adaptive policy")
    rows, species, manifest_sha = validation_selection(ROOT / "Code/configs")
    ids = [row["photo_id"] for row in rows]
    attempts_path = output / "live_responses.jsonl"
    metadata_path = output / "run_metadata.json"
    if report_only:
        recorded = json.loads(metadata_path.read_text())
        if (recorded["photo_ids"] != ids or recorded["config"] != config
                or recorded["manifest_sha256"] != manifest_sha
                or recorded["mapping_sha256"] != sha256(ROOT / "Code/configs/class_mapping.json")):
            raise ValueError("Recorded run does not match the selected config and validation population")
        attempts = read_attempts(attempts_path, ids)
    else:
        torch.set_num_threads(2)
        current = metadata(config_path, config, rows, manifest_sha)
        if resume:
            if json.loads(metadata_path.read_text()) != current:
                raise ValueError("Resume inputs differ from the recorded run")
            attempts = (read_attempts(attempts_path, ids, repair_tail=True)
                        if attempts_path.exists() else [])
        else:
            dump(metadata_path, current)
            attempts = []
        if len(attempts) < len(rows):
            device = _device(config["device"])
            classifier = EfficientNetClassifier(ROOT / config["checkpoint"], device=device)
            if classifier.species != species:
                raise ValueError("Classifier mapping differs from the frozen validation mapping")
            trace = InferenceTrace(make_detector(config["detector"], device), classifier)
            backend = AdaptivePipeline(trace, species, trace, policy)
            with attempts_path.open("a" if resume else "x", encoding="utf-8") as stream:
                for row in rows[len(attempts):]:
                    trace.reset()
                    started = perf_counter()
                    try:
                        data = verified_image_bytes(ROOT, row)
                        with Image.open(BytesIO(data)) as image:
                            response = backend.predict(image, mode=config["mode"])
                    except (OSError, ValueError) as exc:
                        response = AdaptiveResult("error", "not_requested", errors=(
                            InferenceError("input", type(exc).__name__, str(exc)),))
                    attempt = {"photo_id": row["photo_id"], "response": response.to_dict(),
                               "trace": trace.to_dict(), "elapsed_ms": (perf_counter() - started) * 1000}
                    stream.write(json.dumps(attempt, allow_nan=False) + "\n")
                    stream.flush()
                    attempts.append(attempt)
                    if len(attempts) % 100 == 0:
                        print(f"Validation photos attempted: {len(attempts)}/{len(rows)}", flush=True)
    if len(attempts) != len(rows):
        raise ValueError("Live validation inventory is incomplete")
    from wildquest.evaluation.live_v2 import write_reports
    recorded = json.loads(metadata_path.read_text())
    for path, digest in recorded["artifacts"].items():
        artifact = Path(path)
        if report_only and artifact == DEFAULT_CONFIG:
            # PR #30 recorded the EfficientNet config at the path now used by ConvNeXt.
            artifact = LEGACY_ADAPTIVE_CONFIG
        if sha256(artifact) != digest:
            raise ValueError(f"A recorded inference artifact changed after initialization: {artifact}")
    summary = write_reports(ROOT, output, rows, species, attempts, config)
    return int(bool(summary["policy_audit_mismatches"] or summary["runtime_errors"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=LEGACY_ADAPTIVE_CONFIG)
    parser.add_argument("--output", required=True, type=Path)
    exclusive = parser.add_mutually_exclusive_group()
    exclusive.add_argument("--resume", action="store_true")
    exclusive.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    return run(args.config, args.output.resolve(), resume=args.resume, report_only=args.report_only)


if __name__ == "__main__":
    sys.exit(main())
