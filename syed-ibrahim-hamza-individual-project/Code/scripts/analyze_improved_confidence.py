#!/usr/bin/env python3
"""Fit calibration and choose review thresholds on development validation only."""

import argparse
import json
from collections import defaultdict
from math import fsum, log
from pathlib import Path

from analyze_confidence import analyze, threshold_table
from predict_image_v2 import ROOT
from wildquest.evaluation.cv_validation_reports import align, dump, table
from wildquest.evaluation.improvement import from_record, partition, recognition_record
from wildquest.evaluation.pipeline_validation import validation_selection
from wildquest.inference.adaptive import calibrated_result, margin, temperature_probs

TEMPERATURES = tuple(i / 20 for i in range(13, 36))


def nll(records, temperature=1.0):
    return -fsum(log(max(1e-30, temperature_probs(r["probabilities"], temperature)[r["true_class_id"]]))
                 for r in records) / len(records)


def confidence_rows(records):
    return [{"confidence": r["confidence"], "correct": r["top1_correct"]} for r in records]


def export(path, records):
    fields = ["sample_id", "local_path", "true_class_id", "pred_class_id", "confidence"]
    scores = [f"prob_{i}" for i in range(25)]
    table(path, ({"sample_id": r["photo_id"], **{key: r[key] for key in fields[1:]},
                  **dict(zip(scores, r["probabilities"]))} for r in records), fields + scores)


def by_signal(records, species):
    groups = defaultdict(list)
    for record in records:
        result = from_record(record, species)
        margin_group = "small_margin" if margin(result) < 0.15 else "larger_margin"
        groups[margin_group].append(record)
        if record["detection_count"] is not None:
            groups["detected" if record["detection_count"] else "detector_absent"].append(record)
        disagreement = record.get("full_crop_disagreement")
        if disagreement is not None:
            groups["full_crop_disagree" if disagreement else "full_crop_agree"].append(record)
        primary = record.get("primary")
        if primary:
            tag = "small_box" if primary["relative_area"] < 0.025 else "larger_box"
            groups[tag].append(record)
    return {key: {"n": len(items), "accuracy": sum(r["top1_correct"] for r in items) / len(items)}
            for key, items in groups.items()}


def analyze_partitions(source, output, *, target=0.95, prediction_source=None):
    rows, species, _ = validation_selection(ROOT / "Code/configs")
    with source.open() as stream:
        records = align(rows, map(json.loads, stream))
    parts = defaultdict(list)
    for row in rows:
        record = records[row["photo_id"]]
        if from_record(record, species) is not None and (
            prediction_source is None or record.get("prediction_source") == prediction_source
        ):
            parts[partition(row)].append(record)
    develop, comparison = parts["development"], parts["comparison"]
    if not develop or not comparison:
        raise ValueError("Calibration requires both development and comparison predictions")
    temperature = min(TEMPERATURES, key=lambda t: nll(develop, t))
    outputs, selection = {}, {}
    for key, temp in (("raw", 1.0), ("scaled", temperature)):
        for split, items in (("development", develop), ("comparison", comparison)):
            final = [recognition_record(
                record, calibrated_result(from_record(record, species), temp),
                source=record.get("prediction_source"),
            ) for record in items] if temp != 1.0 else items
            directory = output / f"{key}-{split}"
            directory.mkdir()
            export(directory / "predictions.csv", final)
            fixed = selection.get(key)
            metrics = analyze(directory / "predictions.csv", directory, target_accuracy=target,
                              select_threshold=split == "development",
                              fixed_review_threshold=fixed["threshold"] if fixed else None)
            if split == "development":
                selection[key] = metrics["recommended_threshold"]
            frozen = selection.get(key)
            outputs[f"{key}-{split}"] = {
                "temperature": temp, "nll": nll(items, temp),
                "ece": metrics["expected_calibration_error"], "high_confidence_errors": metrics["high_confidence_errors"],
                "operating_point": threshold_table(confidence_rows(final), [frozen["threshold"]])[0] if frozen else None,
                "uncertainty_signals": by_signal(final, species),
            }
    dump(output / "partitions.json", {"temperature": temperature, "selected_on": "development",
                                     "comparison_partition_is_validation": True,
                                     "prediction_source": prediction_source, "results": outputs})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-accuracy", type=float, default=0.95)
    parser.add_argument("--prediction-source", choices=("full_image", "crop", "fusion"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    analyze_partitions(args.attempts, args.output, target=args.target_accuracy,
                       prediction_source=args.prediction_source)


if __name__ == "__main__":
    main()
