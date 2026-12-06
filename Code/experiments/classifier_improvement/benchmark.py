#!/usr/bin/env python3
"""Latency and resource benchmark for Issue #32 experimental classifiers."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

_EXPERIMENT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _EXPERIMENT_DIR.parents[2]
_CODE_SRC = _REPO_ROOT / "Code" / "src"
for _p in (str(_EXPERIMENT_DIR), str(_CODE_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wildquest.evaluation.pipeline_validation import supervised_selection
from predict import ExperimentalClassifier


def run_benchmark(
    checkpoint_path: Path,
    output_dir: Path,
    *,
    repo_root: Path = _REPO_ROOT,
    device_name: str = "cuda:0",
    samples_per_class: int = 4,
    warmup: int = 3,
) -> dict:
    val_rows, _, _ = supervised_selection(repo_root / "Code" / "configs", "val", count=samples_per_class, seed=42)
    image_paths = [repo_root / r["local_path"] for r in val_rows]

    torch.set_num_threads(2)
    classifier = ExperimentalClassifier(checkpoint_path, device=device_name)

    if classifier.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(classifier.device)

    for path in image_paths[:warmup]:
        classifier.predict(path)
    if classifier.device.type == "cuda":
        torch.cuda.synchronize(classifier.device)

    latencies_ms = []
    for path in image_paths:
        t0 = perf_counter()
        classifier.predict(path)
        if classifier.device.type == "cuda":
            torch.cuda.synchronize(classifier.device)
        latencies_ms.append((perf_counter() - t0) * 1000.0)

    peak_gpu_mib = (
        torch.cuda.max_memory_allocated(classifier.device) / (1024 ** 2)
        if classifier.device.type == "cuda"
        else 0.0
    )
    arr = np.array(latencies_ms, dtype=np.float64)
    result = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_mb": round(checkpoint_path.stat().st_size / (1024 ** 2), 2),
        "arch": classifier.metadata["arch"],
        "image_size": classifier.metadata["image_size"],
        "parameter_count": classifier.metadata["parameter_count"],
        "device": str(classifier.device),
        "num_samples": len(image_paths),
        "warmup": warmup,
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "peak_gpu_memory_mib": round(float(peak_gpu_mib), 2),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "benchmark.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"Benchmark ({result['arch']} @ {result['image_size']}px, {result['device']}): "
        f"median={result['median_ms']}ms, P95={result['p95_ms']}ms, "
        f"params={result['parameter_count']:,}, size={result['checkpoint_mb']}MB",
        flush=True,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Issue #32 experimental classifier")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--samples", type=int, default=4)
    args = parser.parse_args()

    output_dir = args.output or args.checkpoint.parent
    run_benchmark(args.checkpoint, output_dir, device_name=args.device, samples_per_class=args.samples)


if __name__ == "__main__":
    main()
