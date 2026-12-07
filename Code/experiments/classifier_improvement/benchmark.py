#!/usr/bin/env python3
"""Latency and resource benchmark for Issue #32 experimental classifiers."""

from __future__ import annotations

import argparse
import json
import sys
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image

_EXPERIMENT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _EXPERIMENT_DIR.parents[2]
_CODE_SRC = _REPO_ROOT / "Code" / "src"
for _p in (str(_REPO_ROOT / "Code"), str(_CODE_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wildquest.evaluation.pipeline_validation import supervised_selection, verified_image_bytes
from experiments.classifier_improvement.model.dataset import load_frozen_splits
from experiments.classifier_improvement.predict import ExperimentalClassifier


def run_benchmark(
    checkpoint_path: Path,
    output_dir: Path,
    *,
    repo_root: Path = _REPO_ROOT,
    device_name: str = "cuda:0",
    samples_per_class: int = 4,
    warmup: int = 3,
    checkpoint_sha256: str | None = None,
) -> dict:
    if type(warmup) is not int or warmup < 1:
        raise ValueError("Warmup must include at least one request")
    load_frozen_splits(repo_root, val_partition=None)
    val_rows, _, _ = supervised_selection(repo_root / "Code" / "configs", "val",
                                          count=samples_per_class, seed=42)
    contents = [verified_image_bytes(repo_root, row) for row in val_rows]

    torch.set_num_threads(2)
    output_dir.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    classifier = ExperimentalClassifier(checkpoint_path, device=device_name,
                                        checkpoint_sha256=checkpoint_sha256)
    cuda = classifier.device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(classifier.device)
        torch.cuda.reset_peak_memory_stats(classifier.device)
    loading_ms = (perf_counter() - start) * 1000

    latencies_ms = []
    for index in [*range(-warmup, 0), *range(len(contents))]:
        if cuda:
            torch.cuda.synchronize(classifier.device)
        t0 = perf_counter()
        with Image.open(BytesIO(contents[max(index, 0)])) as image:
            classifier.predict_probabilities(image)
        if cuda:
            torch.cuda.synchronize(classifier.device)
        elapsed = (perf_counter() - t0) * 1000
        if index == -warmup:
            first_ms = elapsed
        if index >= 0:
            latencies_ms.append(elapsed)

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
        "num_samples": len(val_rows),
        "photo_ids": [row["photo_id"] for row in val_rows],
        "loading_ms": loading_ms,
        "first_request_ms": first_ms,
        "checkpoint_sha256": classifier.metadata["checkpoint_sha256"],
        "checkpoint_bytes": classifier.metadata["checkpoint_bytes"],
        "timing": "decode verified in-memory bytes, preprocess, infer and rank",
        "warmup": warmup,
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "peak_gpu_memory_mib": round(float(peak_gpu_mib), 2),
    }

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
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--samples", type=int, default=4)
    args = parser.parse_args()

    run_benchmark(args.checkpoint, args.output, device_name=args.device, samples_per_class=args.samples,
                  checkpoint_sha256=args.checkpoint_sha256)


if __name__ == "__main__":
    main()
