#!/usr/bin/env python3
"""Run independent inference only on frozen validation and approved local examples."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from collections import defaultdict
from importlib.metadata import PackageNotFoundError, version
from io import BytesIO
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image

CODE = Path(__file__).resolve().parents[2]
ROOT = CODE.parent
for path in (CODE, CODE / "src", CODE / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experiments.classifier_improvement.evaluate import evaluate_checkpoint
from experiments.classifier_improvement.model.artifacts import RECEIVED
from experiments.classifier_improvement.model.dataset import load_frozen_splits, verify_population
from experiments.classifier_improvement.predict import ExperimentalClassifier
from evaluate_live_v2 import InferenceTrace
from predict_image_v2 import make_detector
from wildquest.detection import Detection
from wildquest.detection.crops import is_valid_pixel_box
from wildquest.evaluation.cv_validation_reports import distribution
from wildquest.evaluation.live_v2 import select_image_evidence
from wildquest.evaluation.pipeline_validation import sha256, validation_selection, verified_image_bytes
from wildquest.inference.adaptive import AdaptivePipeline, AdaptivePolicy, ProbabilityClassifier
from wildquest.inference.classifier import EfficientNetClassifier, _resolve_device

BASELINES = {
    "original": ("outputs/baselines/efficientnet_b0_v1/best.pt",
                 "4064fa607c19dba134becf5fef2ed2cf95df176595b8406db02c3dcc9c9f8646"),
    "c1": ("outputs/cv_improvement/c1/best.pt",
           "8e5bdb0bd978b37f73360969665d298d0867feee37633f014f09eaa1b2fbf2a2"),
}
TRACE_DIR = ROOT / "outputs/cv_improvement/v2-backend-integration-live-20261206"
TRACE_REVISION = "0b71a517cff05364479e9296b8ca46299fd264dc"  # PR #30 merge
TRACE_HASHES = {
    "run_metadata.json": "bcd8b9e06193ed9932d0e55393e4a4085ee776c339fbf61eefd6af8e981ad48d",
    "live_responses.jsonl": "9545fe85ea23c92ad200d4003712fc4c1429e763496d0e78c9ffba0060bb1e6a",
}
DETECTOR = {
    "kind": "megadetector", "bundle": "outputs/detection/model-zoo-0.33.0.ciHmFu/MDV6-yolov10-e",
    "threshold": 0.20,
}
RAW_POLICY = {"padding": 0.15, "alpha": 0.50}
BENCHMARK_THREADS = 2


def software_versions(device):
    packages = {}
    for name in ("torch", "torchvision", "Pillow", "numpy", "sparrow-engine", "sparrow-engine-gpu",
                 "onnxruntime", "onnxruntime-gpu"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            continue
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": packages, "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "cuda_build": torch.version.cuda, "threads": torch.get_num_threads(),
            "cudnn_tf32": torch.backends.cudnn.allow_tf32}


def write_json(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def read_population(path, rows):
    with path.open() as stream:
        attempts = [json.loads(line) for line in stream]
    if ([(a["photo_id"], a["image_sha256"]) for a in attempts]
            != [(r["photo_id"], r["file_sha256"]) for r in rows]):
        raise ValueError(f"Missing, duplicate or mismatched inference inventory in {path}")
    return attempts


def compare_attempt(cached, live):
    c, result = cached["response"], live["response"]
    chosen = select_image_evidence(result)
    reference = select_image_evidence(c)
    dump = lambda r: [(e["detection_id"], e["crop_box"]) for e in r["localized"]]
    top3 = lambda e: [p["class_id"] for p in e["classification"]["top3"]] if e else []
    vectors = lambda e: e["classification"]["probabilities"] if e else []
    delta = max((abs(a - b) for a, b in zip(vectors(chosen), vectors(reference))), default=0)
    return {
        "detections_exact": cached["trace"]["detections"] == live["trace"]["detections"],
        "detection_ids_and_crop_boxes_exact": dump(c) == dump(result),
        "chosen_source_equal": (chosen or {}).get("source") == (reference or {}).get("source"),
        "chosen_top3_equal": top3(chosen) == top3(reference),
        "chosen_top1_equal": top3(chosen)[:1] == top3(reference)[:1],
        "gate_equal": (chosen or {}).get("review_reasons") == (reference or {}).get("review_reasons"),
        "response_exact": c == result,
        "live_error": bool(result["errors"]),
        "selected_max_probability_delta": delta,
    }


def checkpoint(name):
    if name in BASELINES:
        path, digest = BASELINES[name]
    else:
        path, digest = f"outputs/classifier_experiments/{name}/best.pt", RECEIVED[name][0]
    return ROOT / path, digest


def load_classifier(name, device, species) -> tuple[ProbabilityClassifier, dict]:
    path, digest = checkpoint(name)
    if name in BASELINES:
        if sha256(path) != digest:
            raise ValueError(f"Baseline checkpoint identity mismatch: {name}")
        model = EfficientNetClassifier(path, device=device)
        meta = {
            "arch": "efficientnet_b0", "image_size": 224, "preprocessing": model.preprocessing,
            "epoch": model.training_metadata["epoch"], "checkpoint": str(path.relative_to(ROOT)),
            "checkpoint_sha256": digest, "checkpoint_bytes": path.stat().st_size,
            "parameter_count": sum(param.numel() for param in model._model.parameters()),
        }
    else:
        model = ExperimentalClassifier(path, device=device, checkpoint_sha256=digest)
        meta = model.metadata
    if tuple(species) != model.species:
        raise ValueError(f"Classifier mapping mismatch: {name}")
    return model, meta


def verify_detector_artifacts():
    for name, digest in TRACE_HASHES.items():
        if sha256(TRACE_DIR / name) != digest:
            raise ValueError(f"Historical detector artifact mismatch: {name}")
    meta = json.loads((TRACE_DIR / "run_metadata.json").read_text())
    paths = {str(Path(p).relative_to(ROOT)): digest for p, digest in meta["artifacts"].items()}
    tracked = {p: digest for p, digest in paths.items() if p.startswith(DETECTOR["bundle"] + "/")}
    expected = {f'{DETECTOR["bundle"]}/{p}' for p in ("manifest.toml", "1/model.onnx", "labels.txt")}
    if meta["config"]["detector"] != DETECTOR or set(tracked) != expected:
        raise ValueError("Historical detector settings or artifact inventory differ")
    for path in expected:
        if sha256(ROOT / path) != paths[path]:
            raise ValueError(f"Detector provenance changed: {path}")
    legacy_config = CODE / "configs/inference_v2_efficientnet.json"
    if sha256(legacy_config) != paths["Code/configs/inference_v2.json"]:
        raise ValueError(f"Historical detector configuration changed: {legacy_config}")
    for path, digest in meta["inference_code"].items():
        source = subprocess.check_output(["git", "show", f"{TRACE_REVISION}:{path}"], cwd=ROOT)
        if hashlib.sha256(source).hexdigest() != digest:
            raise ValueError(f"Original V2 trace implementation changed: {path}")
    return meta, tracked


def detector_cache(rows, dataset):
    meta, _ = verify_detector_artifacts()
    ids = [row["photo_id"] for row in rows]
    if (meta["photo_ids"] != ids or meta["manifest_sha256"] != dataset["manifest_sha256"]
            or meta["mapping_sha256"] != dataset["mapping_sha256"]):
        raise ValueError("Detector trace is not bound to this exact frozen dataset")
    detections = {}
    with (TRACE_DIR / "live_responses.jsonl").open() as stream:
        for row, line in zip(rows, stream, strict=True):
            attempt = json.loads(line)
            result = attempt["response"]
            if row["photo_id"] != attempt["photo_id"] or result["errors"]:
                raise ValueError(f"Invalid detector trace row: {row['photo_id']}")
            encoded = attempt["trace"]["detections"]
            items = [(d["index"], Detection(d["category"], d["confidence"], tuple(d["box"])))
                     for d in encoded]
            size = tuple(result["oriented_size"])
            if (result["accepted_detections"] != len(items) or len(items) != len(result["localized"])
                    or len({index for index, _ in items}) != len(items)):
                raise ValueError("Invalid cached detector inventory")
            for (index, item), evidence in zip(items, result["localized"], strict=True):
                if (type(index) is not int or index < 0 or item.category != "animal"
                        or not DETECTOR["threshold"] <= item.confidence <= 1
                        or not is_valid_pixel_box(item.box, size)
                        or evidence["detection_id"] != f"animal-{index}"
                        or evidence["detection"] != dict(
                            category=item.category, confidence=item.confidence, box=list(item.box))):
                    raise ValueError("Invalid cached detector geometry, confidence or detection ID")
            detections[row["photo_id"]] = (size, items)
    return detections


class CachedDetector:
    def __init__(self, entry):
        self.size, self.items = entry

    def detect_indexed(self, image):
        if image.size != self.size:
            raise ValueError("Cached detector dimensions differ from verified decoded source")
        return self.items


def run_population(name, rows, dataset, device, output):
    classifier, meta = load_classifier(name, device, dataset["species"])
    cached = detector_cache(rows, dataset) if name != "c1" else None
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "metadata.json", {
        "classifier": meta, "dataset": dataset, "device": str(device), "policy": RAW_POLICY,
        "trace_artifact_hashes": TRACE_HASHES if cached is not None else None,
        "runtime": software_versions(device),
    })
    trace = InferenceTrace(None, classifier)
    pipeline = AdaptivePipeline(trace, classifier.species, trace, AdaptivePolicy(**RAW_POLICY))
    with (output / "responses.jsonl").open("x") as stream:
        for index, row in enumerate(rows, 1):
            trace.reset()
            if cached is not None:
                trace.detector = CachedDetector(cached[row["photo_id"]])
            data = verified_image_bytes(ROOT, row)
            with Image.open(BytesIO(data)) as image:
                result = pipeline.predict(image, mode="full_image" if cached is None else "adaptive")
            attempt = {"photo_id": row["photo_id"], "image_sha256": row["file_sha256"],
                       "response": result.to_dict(), "trace": trace.to_dict()}
            stream.write(json.dumps(attempt, allow_nan=False) + "\n")
            if index % 250 == 0:
                stream.flush()
                print(f"{name}: {index}/{len(rows)}", flush=True)


def benchmark(name, mode, device, output, species):
    output.mkdir(parents=True, exist_ok=False)
    rows, _, manifest = validation_selection(CODE / "configs", 4, seed=42)
    pictures = [verified_image_bytes(ROOT, row) for row in rows]
    cuda = device.type == "cuda"
    sync = (lambda: torch.cuda.synchronize(device)) if cuda else (lambda: None)
    if cuda:
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    classifier, meta = load_classifier(name, device, species)
    sync()
    load_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    detector = make_detector(DETECTOR, str(device)) if mode == "adaptive" else None
    sync()
    detector_load = (perf_counter() - start) * 1000 if detector else None
    pipeline = AdaptivePipeline(classifier, species, detector, AdaptivePolicy(**RAW_POLICY))
    times, by_count, attempts = [], defaultdict(list), []
    process_samples = []

    nvml = handle = None
    if cuda:
        try:
            import pynvml
        except ImportError:
            pass
        else:
            nvml = pynvml
            nvml.nvmlInit()
            handle = nvml.nvmlDeviceGetHandleByIndex(device.index)

    def gpu_process_sample():
        if nvml:
            process_samples.extend(p.usedGpuMemory / 1024**2 for p in
                                   nvml.nvmlDeviceGetComputeRunningProcesses(handle) if p.pid == os.getpid())
        elif cuda:
            usage = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, check=True,
            )
            process_samples.extend(int(mib) for pid, mib in
                                   (line.split(",") for line in usage.stdout.splitlines())
                                   if int(pid) == os.getpid())

    gpu_process_sample()
    for index in [-3, -2, -1, *range(len(rows))]:
        source = pictures[max(index, 0)]
        sync()
        start = perf_counter()
        with Image.open(BytesIO(source)) as image:
            result = pipeline.predict(image, mode=mode)
        sync()
        elapsed = (perf_counter() - start) * 1000
        if nvml:
            gpu_process_sample()
        if index == -3:
            first_ms = elapsed
        if index >= 0:
            times.append(elapsed)
            by_count[result.accepted_detections].append(elapsed)
            attempts.append({"photo_id": rows[index]["photo_id"], "elapsed_ms": elapsed,
                             "accepted_detections": result.accepted_detections,
                             "classifier_calls": result.classifier_calls,
                             "errors": result.to_dict()["errors"]})
    gpu_process_sample()
    if nvml:
        nvml.nvmlShutdown()
    write_json(output / "benchmark.json", {
        "classifier": meta, "mode": mode, "device": str(device), "manifest_sha256": manifest,
        "gpu": torch.cuda.get_device_name(device) if cuda else None, "threads": BENCHMARK_THREADS,
        "batch_size": 1, "precision": "float32", "warmup": 3, "model_load_ms": load_ms,
        "runtime": software_versions(device), "gpu_process_sampling": "post-request NVML" if nvml else "boundary samples",
        "detector_init_ms": detector_load, "first_ms": first_ms, "latency": distribution(times),
        "timing": "in-memory verified source bytes through decode, orientation, and pipeline result",
        "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
        "gpu_process_mib_sampled_max": max(process_samples, default=None),
        "latency_by_detector_count": {str(k): distribution(v) for k, v in by_count.items()},
        "attempts": attempts,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "batch32", "population", "benchmark", "bench-suite", "live", "investigate"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--model", choices=(*BASELINES, *RECEIVED))
    parser.add_argument("--mode", choices=("full_image", "adaptive"), default="full_image")
    args = parser.parse_args()
    torch.set_num_threads(BENCHMARK_THREADS)
    train, rows, dataset = load_frozen_splits(ROOT, val_partition=None)
    if args.action == "verify":
        write_json(args.output, dataset | verify_population(ROOT, train, rows))
        return
    device = _resolve_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True  # PyTorch/cuDNN default used by the original protocol.
    if args.action == "population":
        for name in ([args.model] if args.model else [*BASELINES, *RECEIVED]):
            run_population(name, rows, dataset, device, args.output / name)
            if device.type == "cuda":
                torch.cuda.empty_cache()
    elif args.action == "batch32":
        for name in ([args.model] if args.model else RECEIVED):
            if name not in RECEIVED:
                parser.error("Batch-32 reproduction requires a received model")
            evaluate_checkpoint(checkpoint(name)[0], args.output / name, device_name=str(device))
    elif args.action == "bench-suite":
        for mode in ("full_image", "adaptive"):
            for name in (*BASELINES, *RECEIVED):
                if mode == "adaptive" and name == "c1":
                    continue
                print(f"Benchmark {device} {mode} {name}", flush=True)
                subprocess.run([sys.executable, __file__, "benchmark", "--model", name, "--mode", mode,
                                "--device", str(device), "--output", str(args.output / mode / name)],
                               check=True)
    elif args.action == "benchmark":
        if not args.model:
            parser.error("Benchmark requires --model to isolate process memory and cold latency")
        verify_detector_artifacts()
        benchmark(args.model, args.mode, device, args.output, dataset["species"])
    elif args.action == "investigate":
        if args.run is None:
            parser.error("Numerical investigation requires the review --run directory")
        from review_numerics import investigate
        investigate(rows, dataset, device, args.run, args.output)
    elif args.action == "live":
        if args.run is None:
            parser.error("Live agreement requires the review --run directory")
        from review_live import live
        live(rows, dataset, device, args.run, args.output)


if __name__ == "__main__":
    main()
