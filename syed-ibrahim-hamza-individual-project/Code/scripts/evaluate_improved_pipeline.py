#!/usr/bin/env python3
"""Run WildQuest V2 retrospective comparisons or actual matched inference benchmarks."""

import argparse
import json
import os
import resource
import subprocess
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import torch

from predict_image import _device
from predict_image_v2 import LEGACY_ADAPTIVE_CONFIG, ROOT, load_config, make_detector
from wildquest.evaluation.cv_validation_reports import (
    align, configuration_report, distribution, dump, paired_counts, table,
)
from wildquest.evaluation.improvement import (
    FULL, HISTORICAL, LEGACY, PADDED, POLICIES, breakdown, historical_records,
    partition, policy_record, summarize,
)
from wildquest.evaluation.pipeline_validation import (
    Experiment, sha256, validation_selection, verified_image_bytes,
)
from wildquest.inference.adaptive import MODES, AdaptivePipeline, AdaptivePolicy
from wildquest.inference.v2 import load_v2_classifier


def retrospective(rows, species, output):
    original = historical_records(ROOT, ROOT / HISTORICAL, rows, species)
    results = {name: original[name] for name in (FULL, LEGACY, PADDED)}
    for name in POLICIES:
        results[name] = {photo: policy_record(record, original[PADDED][photo], species, name)
                         for photo, record in original[FULL].items()}
    replay_reports(rows, species, output, results)


def cross_checkpoint(args, rows, species, output):
    files = (args.full_attempts, args.crop_attempts)
    views = []
    for file in files:
        metadata = json.loads((file.parent.parent / "metadata.json").read_text())
        if (metadata["status"] != "complete"
                or metadata["manifest_sha256"] != sha256(ROOT / "Code/configs/dataset_manifest.csv")):
            raise ValueError(f"Incomplete or incompatible candidate run: {file}")
        with file.open() as stream:
            views.append(align(rows, map(json.loads, stream)))
    full, crop = views
    if any(r["detection_count"] is not None for r in full.values()) or any(
            r["threshold"] != 0.20 or r["padding"] != 0.15 for r in crop.values()):
        raise ValueError("Expected full-image and historical MegaDetector padded-crop attempts")
    paired = {photo: policy_record(r, crop[photo], species, "fusion_050")
              for photo, r in full.items()}
    replay_reports(rows, species, output, {FULL: full, "cross_fusion_050": paired})
    dump(output / "metadata.json", {"full_attempts": str(files[0]), "crop_attempts": str(files[1]),
                                    "attempt_sha256": [sha256(file) for file in files]})


def replay_reports(rows, species, output, results):
    ids = [r["photo_id"] for r in rows]
    parts = {r["photo_id"]: partition(r) for r in rows}
    table(output / "partitions.csv", [{"photo_id": i, "partition": parts[i]} for i in ids])
    comparisons, groups, paired = [], {}, {}
    for name, records in results.items():
        for split in ("development", "comparison", "aggregate"):
            batch = [records[i] for i in ids if split == "aggregate" or parts[i] == split]
            comparisons.append({"policy": name, "partition": split, **summarize(batch)})
            if split != "aggregate":
                continue
            groups[name] = breakdown(batch, "group")
            paired[name] = paired_counts(results[FULL], records)
            directory = output / name
            directory.mkdir()
            configuration_report(directory, species, Experiment(name, None, 0), batch)
        with (output / name / "attempts.jsonl").open("x") as stream:
            for record in records.values():
                stream.write(json.dumps(record, allow_nan=False) + "\n")
    table(output / "comparison.csv", comparisons)
    dump(output / "groups.json", groups)
    dump(output / "paired.json", paired)


def process_gpu_mib():
    try:
        result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
        return sum(int(memory) for pid, memory in (line.split(",") for line in result.stdout.splitlines())
                   if int(pid) == os.getpid())
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


def image_level(result, mode):
    if mode == "adaptive":
        if result.accepted_detections == 1 and result.localized:
            return result.localized[0]
        return result.whole_image
    if result.localized:
        return min(result.localized, key=lambda p: (-p.detection.confidence, p.detection.box, p.detection_index))
    return result.whole_image


def benchmark_modes(config, requested):
    if requested:
        modes = requested
    elif config["mode"] == FULL:
        modes = [FULL]
    else:
        modes = ["full_image", "legacy_crop", "padded_crop", "adaptive"]
    if any(mode != FULL for mode in modes) and "detector" not in config:
        raise ValueError("Localization benchmarks require a detector configuration")
    return modes


def benchmark(args, rows, species, output):
    from PIL import Image
    from io import BytesIO

    config = load_config(args.config)
    if args.checkpoint:
        config["checkpoint"] = str(args.checkpoint)
        config.pop("classifier", None)
        config["policy"] = {"padding": 0.15, "alpha": 0.50}
    modes = benchmark_modes(config, args.mode)
    device = _device(args.device or config["device"])
    cuda = device.startswith("cuda")
    sync = (lambda: torch.cuda.synchronize(device)) if cuda else (lambda: None)
    cuda_init_ms = None
    if cuda:
        start = perf_counter()
        torch.cuda.init()
        sync()
        cuda_init_ms = (perf_counter() - start) * 1000
        torch.cuda.reset_peak_memory_stats(device)
    classifier_start = perf_counter()
    classifier = load_v2_classifier(config, device=device)
    if classifier.species != tuple(species):
        raise ValueError("Classifier species order differs from validation")
    sync()
    classifier_init_ms = (perf_counter() - classifier_start) * 1000
    detector, detector_init_ms = None, None
    summary = {}
    source_bytes = [verified_image_bytes(ROOT, r) for r in rows]

    for mode in modes:
        if mode != FULL and detector is None:
            start = perf_counter()
            detector = make_detector(config["detector"], device)
            sync()
            detector_init_ms = (perf_counter() - start) * 1000
        pipeline = AdaptivePipeline(classifier, species, detector, AdaptivePolicy(**config["policy"]))
        attempts, times = [], []
        cold = None
        for index in [-3, -2, -1, *range(len(rows))]:
            row_index = max(0, index)
            sync()
            start = perf_counter()
            with Image.open(BytesIO(source_bytes[row_index])) as image:
                result = pipeline.predict(image, mode=mode)
            sync()
            latency = (perf_counter() - start) * 1000
            actual = int(rows[row_index]["class_id"])
            chosen = image_level(result, mode)
            ranked = [p.class_id for p in chosen.classification.classification.top3] if chosen else []
            attempt = {"photo_id": rows[row_index]["photo_id"], "true_class_id": actual,
                       "latency_ms": latency, "top1_correct": bool(ranked and ranked[0] == actual),
                       "top3_correct": actual in ranked, **result.to_dict()}
            if index == -3:
                cold = attempt
            if index >= 0:
                attempts.append(attempt)
                times.append(latency)
        with (output / f"{mode}.jsonl").open("x") as stream:
            for attempt in attempts:
                stream.write(json.dumps(attempt, allow_nan=False) + "\n")
        summary[mode] = {
            "warm_ms": distribution(times), "first_ms": cold["latency_ms"],
            "first_photo_id": cold["photo_id"], "statuses": dict(Counter(a["status"] for a in attempts)),
            "detector_calls": sum(a["detector_calls"] for a in attempts),
            "classifier_calls": sum(a["classifier_calls"] for a in attempts),
            "image_level_top1": sum(a["top1_correct"] for a in attempts) / len(attempts),
            "image_level_top3": sum(a["top3_correct"] for a in attempts) / len(attempts),
            "localization_statuses": dict(Counter(a["localization_status"] for a in attempts)),
        }
    dump(output / "runtime.json", {
        "device": device, "gpu": torch.cuda.get_device_name(device) if cuda else None,
        "checkpoint_sha256": sha256(ROOT / config["checkpoint"]), "config": config,
        "cuda_init_ms": cuda_init_ms, "classifier_init_ms": classifier_init_ms, "detector_init_ms": detector_init_ms,
        "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
        "gpu_process_memory_mib_at_end": process_gpu_mib() if cuda else None,
        "modes": summary,
    })
    if any("error" in item["statuses"] or "partial" in item["statuses"] for item in summary.values()):
        return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("retrospective", "cross-checkpoint", "benchmark"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=LEGACY_ADAPTIVE_CONFIG,
                        help="Benchmark config (default: historical EfficientNet V2)")
    parser.add_argument("--device")
    parser.add_argument("--checkpoint", type=Path,
                        help="Benchmark a legacy EfficientNet checkpoint with raw equal-weight adaptive scores")
    parser.add_argument("--samples", type=int, default=1,
                        help="Validation photos per species for benchmarks (0 for all validation photos)")
    parser.add_argument("--mode", action="append", choices=MODES)
    parser.add_argument("--full-attempts", type=Path)
    parser.add_argument("--crop-attempts", type=Path)
    args = parser.parse_args()
    if args.action == "cross-checkpoint" and not (args.full_attempts and args.crop_attempts):
        parser.error("Cross-checkpoint replay requires --full-attempts and --crop-attempts")
    args.output.mkdir(parents=True, exist_ok=False)
    rows, species, _ = validation_selection(
        ROOT / "Code/configs", (args.samples or None) if args.action == "benchmark" else None)
    torch.set_num_threads(2)
    if args.action == "retrospective":
        retrospective(rows, species, args.output)
    elif args.action == "cross-checkpoint":
        cross_checkpoint(args, rows, species, args.output)
    else:
        return benchmark(args, rows, species, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
