"""Metrics and result artifacts for the controlled validation experiment."""

import csv
import json
from collections import Counter, defaultdict
from statistics import mean, median, quantiles

from .metrics import confusion_metrics, evaluate_predictions
from .reporting import (label_per_class, save_confusion_png, top_confusions,
                        write_confusion_csv, write_csv, write_per_class_csv)

PAIRED_OUTCOMES = (
    "both_correct", "full_only_correct", "crop_only_correct", "both_incorrect",
    "crop_unavailable", "full_unavailable", "both_unavailable",
)
TIMING_COLUMNS = ("prepare_ms", "detector_ms", "crop_ms", "classifier_ms",
                  "component_total_ms", "standalone_e2e_ms")


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def table(path, rows, fields=None):
    write_csv(path, fields if fields is not None else list(rows[0]), rows)


def counts(records):
    attempted = len(records)
    successful = sum(r["status"] == "success" for r in records)
    top1 = sum(r["top1_correct"] for r in records)
    top3 = sum(r["top3_correct"] for r in records)
    return {
        "attempted": attempted, "classified": successful, "failed": attempted - successful,
        "top1_correct": top1, "top3_correct": top3,
        "conditional_top1": ratio(top1, successful), "conditional_top3": ratio(top3, successful),
        "end_to_end_top1": ratio(top1, attempted), "end_to_end_top3": ratio(top3, attempted),
    }


def coverage(records):
    observed = [r["detection_count"] for r in records if r["detection_count"] is not None]
    detected = sum(value > 0 for value in observed)
    return {
        "detector_executed_successfully": len(observed),
        "detected": detected, "no_detection": observed.count(0),
        "multiple_detections": sum(value > 1 for value in observed),
        "detector_failures": sum(r["status"] == "detector_failure" for r in records),
        "images_without_usable_crop": sum(r["status"] == "invalid_crop" for r in records),
        "invalid_crops": sum(not d["valid"] for r in records for d in r["detections"]),
        "coverage_given_detector_success": ratio(detected, len(observed)),
        "coverage_all_attempted": ratio(detected, len(records)),
    }


def detection_stats(experiment, records):
    values = coverage(records)
    return values if experiment.threshold is not None else dict.fromkeys(values)


def failure_aware(matrix, missing):
    classes = []
    for i, row in enumerate(matrix):
        support = sum(row) + missing[i]
        predicted = sum(other[i] for other in matrix)
        correct = row[i]
        classes.append({
            "class_id": i, "support": support, "predicted_count": predicted, "correct": correct,
            "precision": ratio(correct, predicted) or 0.0,
            "recall": ratio(correct, support) or 0.0,
            "f1": ratio(2 * correct, support + predicted) or 0.0,
        })
    return {f"macro_{metric}": mean(r[metric] for r in classes)
            for metric in ("precision", "recall", "f1")}, classes


def distribution(values):
    if not values:
        return {"n": 0, "mean": None, "median": None, "p95": None}
    return {"n": len(values), "mean": mean(values), "median": median(values),
            "p95": quantiles(values, n=100, method="inclusive")[94] if len(values) > 1 else values[0]}


def align(rows, records):
    expected = {r["photo_id"]: (int(r["class_id"]), r["scientific_name"], r["group"],
                               r["local_path"]) for r in rows}
    indexed = {}
    if len(expected) != len(rows):
        raise ValueError("Duplicate selection photo IDs")
    for record in records:
        photo_id = record["photo_id"]
        actual = (record["true_class_id"], record["scientific_name"], record["group"],
                  record["local_path"])
        if photo_id in indexed or expected.get(photo_id) != actual:
            raise ValueError(f"Duplicate, unexpected or inconsistent attempt: {photo_id}")
        indexed[photo_id] = record
    if indexed.keys() != expected.keys():
        raise ValueError("Attempt population differs from the selected validation inventory")
    return indexed


def paired_counts(full, crop):
    if full.keys() != crop.keys():
        raise ValueError("Paired populations differ")
    outcomes = dict.fromkeys(PAIRED_OUTCOMES, 0)
    subsets = []
    for photo_id, original in full.items():
        cropped = crop[photo_id]
        if any(original[field] != cropped[field] for field in
               ("true_class_id", "scientific_name", "group", "local_path")):
            raise ValueError(f"Inconsistent paired labels: {photo_id}")
        full_available, crop_available = (r["status"] == "success" for r in (original, cropped))
        if crop_available:
            subsets.append(original)
        if not full_available and not crop_available:
            outcome = "both_unavailable"
        elif not full_available:
            outcome = "full_unavailable"
        elif not crop_available:
            outcome = "crop_unavailable"
        else:
            outcome = {
                (True, True): "both_correct", (True, False): "full_only_correct",
                (False, True): "crop_only_correct", (False, False): "both_incorrect",
            }[original["top1_correct"], cropped["top1_correct"]]
        outcomes[outcome] += 1
    full_count, crop_count, restricted = counts(list(full.values())), counts(list(crop.values())), counts(subsets)
    return {
        **outcomes, "attempted": len(full), "crop_successful_subset": len(subsets),
        "full_successful_on_crop_subset": restricted["classified"],
        "full_top1_all": full_count["end_to_end_top1"], "crop_top1_all": crop_count["end_to_end_top1"],
        "full_top3_all": full_count["end_to_end_top3"], "crop_top3_all": crop_count["end_to_end_top3"],
        "full_top1_on_crop_subset": restricted["end_to_end_top1"],
        "full_top3_on_crop_subset": restricted["end_to_end_top3"],
        "crop_top1_on_crop_subset": crop_count["conditional_top1"],
        "crop_top3_on_crop_subset": crop_count["conditional_top3"],
        "crop_minus_full_top1_all": (
            crop_count["end_to_end_top1"] - full_count["end_to_end_top1"] if full else None
        ),
        "crop_minus_full_top1_on_crop_subset": (
            crop_count["conditional_top1"] - restricted["end_to_end_top1"] if subsets else None
        ),
        "full_correct_on_no_detection": sum(
            cropped["status"] == "no_detection" and full[photo_id]["top1_correct"]
            for photo_id, cropped in crop.items()
        ),
        "no_detection": sum(r["status"] == "no_detection" for r in crop.values()),
    }


def configuration_report(directory, species, experiment, batch):
    successful = [r for r in batch if r["status"] == "success"]
    headers = ["sample_id", "local_path", "true_class_id", "pred_class_id", "confidence"]
    probability_fields = [f"prob_{index}" for index in range(len(species))]
    table(directory / "predictions.csv", (
        {"sample_id": r["photo_id"], **{key: r[key] for key in headers[1:]},
         **dict(zip(probability_fields, r["probabilities"]))} for r in successful
    ), headers + probability_fields)

    matrix = [[0] * len(species) for _ in species]
    for r in successful:
        matrix[r["true_class_id"]][r["pred_class_id"]] += 1
    if successful:
        conditional, per_class = confusion_metrics(matrix)
        existing = evaluate_predictions(directory / "predictions.csv")
        if matrix != existing.confusion_matrix:
            raise ValueError("Prediction export does not reproduce the attempt confusion matrix")
        conditional["top3_accuracy"] = ratio(sum(r["top3_correct"] for r in successful), len(successful))
        # The CSV consumer reconstructs ties with class ID. Exact runtime Top-3
        # is preserved in attempts and reported here.
        conditional["csv_top3_accuracy"] = existing.metrics["top3_accuracy"]
    else:
        conditional = dict.fromkeys(("top1_accuracy", "top3_accuracy", "macro_precision",
                                     "macro_recall", "macro_f1"))
        conditional.update(total=0, correct=0)
        _, per_class = failure_aware(matrix, [0] * len(species))
    misses = Counter(r["true_class_id"] for r in batch if r["status"] != "success")
    missing = [misses[i] for i in range(len(species))]
    end_to_end, all_classes = failure_aware(matrix, missing)
    write_per_class_csv(directory / "per_class.csv", label_per_class(per_class, species))
    write_per_class_csv(directory / "end_to_end_per_class.csv", label_per_class(all_classes, species))
    write_confusion_csv(directory / "confusion_matrix.csv", matrix, species)
    save_confusion_png(directory / "confusion_matrix.png", matrix, species,
                       title=f"Validation • {experiment.id} • classified photos")
    labels = [f"{i:02d}:{name}" for i, name in enumerate(species)]
    with (directory / "failure_aware_confusion.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true\\predicted", *labels, "no_usable_prediction"])
        writer.writerows([label, *row, miss] for label, row, miss in zip(labels, matrix, missing))
    result = {
        **counts(batch), "conditional": conditional, "end_to_end": end_to_end,
        "status_counts": dict(Counter(r["status"] for r in batch)),
        "top_confusions": top_confusions(matrix, species),
    }
    if experiment.threshold is not None:
        detections = [d for r in batch for d in r["detections"]]
        result.update(
            detection=coverage(batch),
            detection_count_distribution=dict(Counter(
                r["detection_count"] for r in batch if r["detection_count"] is not None)),
            detector_confidence=distribution([d["confidence"] for d in detections]),
            relative_box_area=distribution([d["relative_area"] for d in detections
                                            if d["relative_area"] is not None]),
            multiple_detection_recognition=counts([r for r in batch if (r["detection_count"] or 0) > 1]),
        )
    dump(directory / "summary.json", result)
    return result


def reports(output, rows, species, experiments, records, *, warmup_passes):
    from .cv_validation_figures import plots

    if set(records) != {experiment.id for experiment in experiments}:
        raise ValueError("Attempt configurations differ from the effective experiment")
    indexed = {key: align(rows, batch) for key, batch in records.items()}
    full = next((indexed[e.id] for e in experiments if e.threshold is None), None)
    partitions = {"per_class": defaultdict(list), "wildlife_group": defaultdict(list)}
    for row in rows:
        partitions["per_class"][row["scientific_name"]].append(row["photo_id"])
        partitions["wildlife_group"][row["group"]].append(row["photo_id"])
    summary, comparisons, timings, paired, failures = {}, [], [], [], []
    grouped = {name: [] for name in partitions}

    for experiment in experiments:
        name = experiment.id
        batch = records[name]
        metrics = configuration_report(output / name, species, experiment, batch)
        summary[name] = metrics
        identity = {"configuration": name, "threshold": experiment.threshold, "padding": experiment.padding}
        comparisons.append({
            **identity, **counts(batch), **detection_stats(experiment, batch),
            "conditional_macro_f1": metrics["conditional"]["macro_f1"],
            "end_to_end_macro_f1": metrics["end_to_end"]["macro_f1"],
        })
        pair = full is not None and experiment.threshold is not None
        if pair:
            paired.append({**identity, **paired_counts(full, indexed[name])})
        for partition, categories in partitions.items():
            for category, ids in categories.items():
                subgroup = {photo: indexed[name][photo] for photo in ids}
                subset = list(subgroup.values())
                stats = {**identity, "label": category, **counts(subset),
                         **detection_stats(experiment, subset)}
                if pair:
                    stats.update(paired_counts({photo: full[photo] for photo in ids}, subgroup))
                grouped[partition].append(stats)
        failures.extend({"configuration": name, "photo_id": r["photo_id"], "local_path": r["local_path"],
                         "scientific_name": r["scientific_name"], "status": r["status"],
                         "error_stage": r["error_stage"], "error": r["error"]}
                        for r in batch if not r["top1_correct"])
        for column in TIMING_COLUMNS:
            values = [r[column] for r in batch if r[column] is not None]
            timings.append({**identity, "component": column, "warmup_passes": warmup_passes,
                            **distribution(values)})
    dump(output / "summary.json", summary)
    table(output / "experiment_comparison.csv", comparisons)
    for name, values in grouped.items():
        fields = list(dict.fromkeys(key for row in values for key in row))
        table(output / f"{name}_comparison.csv", values, fields)
    table(output / "paired_comparison.csv", paired, list(paired[0]) if paired else
          ["configuration", "threshold", "padding", *PAIRED_OUTCOMES])
    table(output / "latency_summary.csv", timings)
    table(output / "failures.csv", failures,
          ["configuration", "photo_id", "local_path", "scientific_name", "status", "error_stage", "error"])
    plots(output, comparisons, grouped, paired, timings, records)


def examples(output, root, rows, experiments, records, limit):
    from .cv_validation_figures import write_examples

    if limit:
        write_examples(output, root, rows, experiments, records, limit)
