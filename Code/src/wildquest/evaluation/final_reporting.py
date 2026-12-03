"""Metrics, error analysis, report files, and General-vs-DMV comparison for final evaluation.

Built on the existing evaluation framework: every predictions.csv is validated and scored by
``read_predictions`` / ``evaluate_predictions`` / ``confusion_metrics``; this module only adds
what a final report needs on top (failure accounting, weighted F1, cross-entropy, latency,
optional threshold reporting, error analysis, examples, and split comparison).
"""

from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Iterable, Sequence

from .final_runner import (CLASS_COUNT, HELD_OUT_SPLITS, SPLIT_LABELS, FinalEvaluationError,
                           as_jsonable)
from .metrics import confusion_metrics, evaluate_predictions
from .predictions import load_species, read_predictions
from .reporting import save_confusion_png, write_confusion_csv, write_csv

TOP_CONFUSIONS = 15
STRONG_WEAK_COUNT = 5
LOW_SUPPORT = 20  # per-class differences below this support are flagged as unreliable

DENOMINATORS = {
    "top1_accuracy": "correct / evaluated (successfully predicted images)",
    "top3_accuracy": "images whose true class is in the 3 highest probabilities / evaluated",
    "accuracy_over_attempted": "correct / attempted (failed images count as incorrect)",
    "macro_f1": "unweighted mean of per-class F1 over all 25 classes (zero-support classes "
                "contribute 0, as in the existing evaluation framework)",
    "weighted_f1": "per-class F1 weighted by per-class support / evaluated",
    "precision": "correct predictions of class c / all predictions of class c (0 if none)",
    "recall": "correct predictions of class c / true images of class c (0 if none)",
    "cross_entropy": "mean of -log p(true class) over evaluated images",
    "coverage": "auto-accepted (confidence >= threshold) / evaluated",
}


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------

def _float_or_none(text):
    text = (text or "").strip()
    if not text:
        return None
    value = float(text)
    return value if math.isfinite(value) else None


def load_records(predictions_path, expected_split: str | None = None) -> list[dict]:
    """Validate a predictions.csv with the evaluation contract and return one dict per image.

    Beyond the contract, final reports require a unique ``sample_id`` and a single ``split``.
    """
    path = Path(predictions_path)
    validated = list(read_predictions(path, CLASS_COUNT))
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = {"sample_id", "split"} - set(reader.fieldnames or ())
        if missing:
            raise FinalEvaluationError(f"{path}: final evaluation needs columns {sorted(missing)}")
        extras = [row for row in reader if any((v or "").strip() for v in row.values())]
    if len(extras) != len(validated):
        raise FinalEvaluationError(f"{path}: could not align validated rows")

    records, seen = [], set()
    for (true_id, pred_id, confidence, probs), extra in zip(validated, extras):
        sample_id = (extra.get("sample_id") or "").strip()
        if not sample_id:
            raise FinalEvaluationError(f"{path}: every row needs a sample_id")
        if sample_id in seen:
            raise FinalEvaluationError(f"{path}: duplicate sample_id {sample_id}")
        seen.add(sample_id)
        split = (extra.get("split") or "").strip()
        if expected_split is not None and split != expected_split:
            raise FinalEvaluationError(
                f"{path}: sample {sample_id} has split {split!r}, expected {expected_split!r}. "
                "Splits are never mixed in one evaluation.")
        if probs is not None:
            probs = [float(p) for p in probs]
        if confidence is not None:
            confidence = float(confidence)
        elif probs is not None:
            confidence = probs[pred_id]
        top3 = extra.get("top3_correct")
        records.append({
            "sample_id": sample_id, "split": split, "local_path": extra.get("local_path", ""),
            "true": true_id, "pred": pred_id, "correct": true_id == pred_id,
            "confidence": confidence, "probs": probs,
            "cross_entropy": _float_or_none(extra.get("cross_entropy")),
            "latency_ms": _float_or_none(extra.get("latency_ms")),
            "image_width": _float_or_none(extra.get("image_width")),
            "image_height": _float_or_none(extra.get("image_height")),
            "mean_brightness": _float_or_none(extra.get("mean_brightness")),
            "top3_correct": None if top3 in (None, "") else top3 == "1",
            "photo_id": extra.get("photo_id", ""), "observer_id": extra.get("observer_id", ""),
            "license": extra.get("license", ""),
        })
    splits = {r["split"] for r in records}
    if len(splits) != 1:
        raise FinalEvaluationError(f"{path}: rows come from several splits {sorted(splits)}")
    return records


def load_failures(path, expected_split: str | None = None) -> list[dict]:
    path = Path(path) if path else None
    if path is None or not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if any(row.values())]
    for row in rows:
        if expected_split is not None and row.get("split") != expected_split:
            raise FinalEvaluationError(f"{path}: failure for {row.get('sample_id')} has another split")
    return rows


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------

def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile of an already sorted list."""
    rank = max(1, math.ceil(q / 100 * len(sorted_values)))
    return sorted_values[rank - 1]


def latency_summary(records: Iterable[dict]) -> dict | None:
    values = sorted(r["latency_ms"] for r in records if r["latency_ms"] is not None)
    if not values:
        return None
    return {"images": len(values), "mean_ms": math.fsum(values) / len(values),
            "median_ms": median(values), "p90_ms": _percentile(values, 90),
            "p95_ms": _percentile(values, 95), "max_ms": values[-1]}


def confidence_summary(records: Sequence[dict]) -> dict | None:
    with_conf = [r for r in records if r["confidence"] is not None]
    if not with_conf:
        return None
    out = {}
    for label, group in (("all", with_conf), ("correct", [r for r in with_conf if r["correct"]]),
                         ("incorrect", [r for r in with_conf if not r["correct"]])):
        values = sorted(r["confidence"] for r in group)
        out[label] = {"count": len(values),
                      "mean": math.fsum(values) / len(values) if values else None,
                      "median": median(values) if values else None}
    return out


def threshold_report(records: Sequence[dict], threshold: float, attempted: int) -> dict:
    """Report (never choose) a supplied confidence threshold's accept/review split."""
    if not 0 <= threshold <= 1:
        raise FinalEvaluationError("review threshold must be in [0, 1]")
    usable = [r for r in records if r["confidence"] is not None]
    if not usable:
        raise FinalEvaluationError("threshold reporting needs confidence or probability columns")
    accepted = [r for r in usable if r["confidence"] >= threshold]
    uncertain = [r for r in usable if r["confidence"] < threshold]
    ratio = lambda a, b: a / b if b else None  # noqa: E731
    accepted_correct = sum(r["correct"] for r in accepted)
    total_correct = sum(r["correct"] for r in usable)
    return {
        "threshold": threshold,
        "evaluated": len(usable),
        "accepted": len(accepted),
        "accepted_share": ratio(len(accepted), len(usable)),
        "accepted_share_of_attempted": ratio(len(accepted), attempted),
        "uncertain": len(uncertain),
        "uncertain_share": ratio(len(uncertain), len(usable)),
        "coverage": ratio(len(accepted), len(usable)),
        "accepted_accuracy": ratio(accepted_correct, len(accepted)),
        "uncertain_accuracy": ratio(total_correct - accepted_correct, len(uncertain)),
        "overall_accuracy_before_filtering": ratio(total_correct, len(usable)),
        "high_confidence_incorrect": len(accepted) - accepted_correct,
    }


def _per_class_rows(per_class: list[dict], confusion: list[list[int]], species,
                    records: Sequence[dict]) -> list[dict]:
    rows = []
    for row in per_class:
        c = row["class_id"]
        mistaken_as = max(((j, n) for j, n in enumerate(confusion[c]) if j != c and n),
                          key=lambda item: (item[1], -item[0]), default=(None, 0))
        fp_source = max(((i, confusion[i][c]) for i in range(len(confusion))
                         if i != c and confusion[i][c]),
                        key=lambda item: (item[1], -item[0]), default=(None, 0))
        confidences = [r["confidence"] for r in records
                       if r["true"] == c and r["confidence"] is not None]
        rows.append({
            **row, "scientific_name": species[c],
            "false_positives": row["predicted_count"] - row["correct"],
            "false_negatives": row["support"] - row["correct"],
            "most_confused_as": "" if mistaken_as[0] is None else species[mistaken_as[0]],
            "most_confused_as_count": mistaken_as[1],
            "most_common_false_positive_source": "" if fp_source[0] is None else species[fp_source[0]],
            "false_positive_source_count": fp_source[1],
            "mean_confidence_true_class": (math.fsum(confidences) / len(confidences)
                                           if confidences else None),
        })
    return rows


def confusion_pairs(confusion: list[list[int]], species, limit=TOP_CONFUSIONS) -> list[dict]:
    pairs = [(i, j, n) for i, row in enumerate(confusion) for j, n in enumerate(row) if i != j and n]
    pairs.sort(key=lambda p: (-p[2], p[0], p[1]))
    return [{"true_class_id": i, "true_species": species[i], "pred_class_id": j,
             "predicted_species": species[j], "count": n,
             "share_of_true_class": n / sum(confusion[i])} for i, j, n in pairs[:limit]]


def macro_f1_from_pairs(pairs: Sequence[tuple[int, int]]) -> tuple[float, float]:
    """(accuracy, macro F1) via the shared confusion_metrics implementation."""
    matrix = [[0] * CLASS_COUNT for _ in range(CLASS_COUNT)]
    for t, p in pairs:
        matrix[t][p] += 1
    metrics, _ = confusion_metrics(matrix)
    return metrics["top1_accuracy"], metrics["macro_f1"]


def bootstrap_intervals(records: Sequence[dict], resamples: int, seed: int) -> dict | None:
    """Percentile bootstrap 95% intervals for accuracy and macro F1 (images resampled)."""
    if resamples < 1 or not records:
        return None
    rng = random.Random(seed)
    pairs = [(r["true"], r["pred"]) for r in records]
    accs, f1s = [], []
    for _ in range(resamples):
        acc, f1 = macro_f1_from_pairs([pairs[rng.randrange(len(pairs))] for _ in pairs])
        accs.append(acc)
        f1s.append(f1)
    accs.sort()
    f1s.sort()
    lo, hi = 2.5, 97.5
    return {"resamples": resamples, "seed": seed, "level": 0.95,
            "top1_accuracy": [_percentile(accs, lo), _percentile(accs, hi)],
            "macro_f1": [_percentile(f1s, lo), _percentile(f1s, hi)]}


def condition_analysis(records: Sequence[dict]) -> list[dict]:
    """Accuracy by image-condition proxies: resolution, brightness, and confidence.

    These are proxies computed from the image or manifest, not annotated conditions.
    """
    def short_side(r):
        if r["image_width"] is None or r["image_height"] is None:
            return None
        side = min(r["image_width"], r["image_height"])
        return ("< 500 px" if side < 500 else "500-699 px" if side < 700
                else "700-899 px" if side < 900 else ">= 900 px")

    def brightness(r):
        b = r["mean_brightness"]
        return None if b is None else "dark (< 70)" if b < 70 else "bright (> 185)" if b > 185 else "normal"

    def confidence_bin(r):
        c = r["confidence"]
        if c is None:
            return None
        low = min(int(c * 10), 9) / 10
        return f"{low:.1f}-{low + 0.1:.1f}"

    rows = []
    for factor, key in (("short_side_resolution", short_side), ("mean_brightness", brightness),
                        ("confidence", confidence_bin)):
        groups = {}
        for r in records:
            bucket = key(r)
            if bucket is not None:
                groups.setdefault(bucket, []).append(r["correct"])
        for bucket in sorted(groups):
            values = groups[bucket]
            rows.append({"factor": factor, "bucket": bucket, "images": len(values),
                         "accuracy": sum(values) / len(values)})
    return rows


def attribution(record: dict) -> str:
    parts = [f"iNaturalist photo {record['photo_id']}" if record.get("photo_id") else "Photo",
             f"observer {record['observer_id']}" if record.get("observer_id") else None,
             record.get("license") or "license unknown"]
    return ", ".join(p for p in parts if p)


def select_examples(records: Sequence[dict], kind: str, count: int, species) -> list[dict]:
    """Deterministic examples for report figures; never random, never hand-picked.

    correct:   classes in ID order, each contributing its most confident correct image
               (ties by sample_id), cycling until ``count`` images are chosen.
    incorrect: highest-confidence errors first (the most consequential), at most one per
               (true, predicted) pair until every pair is used, then the rest.
    """
    if kind == "correct":
        by_class = {}
        for r in sorted((r for r in records if r["correct"]),
                        key=lambda r: (-(r["confidence"] or 0), r["sample_id"])):
            by_class.setdefault(r["true"], []).append(r)
        chosen, depth = [], 0
        while len(chosen) < count and any(len(v) > depth for v in by_class.values()):
            for class_id in sorted(by_class):
                if depth < len(by_class[class_id]) and len(chosen) < count:
                    chosen.append(by_class[class_id][depth])
            depth += 1
    elif kind == "incorrect":
        errors = sorted((r for r in records if not r["correct"]),
                        key=lambda r: (-(r["confidence"] or 0), r["sample_id"]))
        seen, first, rest = set(), [], []
        for r in errors:
            (first if (r["true"], r["pred"]) not in seen else rest).append(r)
            seen.add((r["true"], r["pred"]))
        chosen = (first + rest)[:count]
    else:
        raise ValueError("kind must be 'correct' or 'incorrect'")
    return [{"sample_id": r["sample_id"], "local_path": r["local_path"],
             "true_species": species[r["true"]], "predicted_species": species[r["pred"]],
             "confidence": r["confidence"], "attribution": attribution(r)} for r in chosen]


def compute_split_report(predictions_path, *, split: str, failures: Sequence[dict] = (),
                         mode: str = "classifier", review_threshold: float | None = None,
                         high_confidence: float = 0.9, bootstrap_resamples: int = 0,
                         seed: int = 42, pipeline_records: Sequence[dict] | None = None) -> dict:
    """All metrics and analyses for one split. Nothing is written to disk."""
    species = load_species()
    records = load_records(predictions_path, expected_split=split)
    result = evaluate_predictions(predictions_path)
    metrics = dict(result.metrics)
    evaluated, attempted = len(records), len(records) + len(failures)
    if pipeline_records is not None:
        attempted = len(pipeline_records)
        if attempted != evaluated + len(failures):
            raise FinalEvaluationError("Pipeline outcomes do not match predictions + failures")

    metrics["weighted_f1"] = math.fsum(r["f1"] * r["support"] for r in result.per_class) / evaluated
    metrics["accuracy_over_attempted"] = metrics["correct"] / attempted
    if all(r["cross_entropy"] is not None for r in records):
        metrics["cross_entropy"] = math.fsum(r["cross_entropy"] for r in records) / evaluated
        metrics["cross_entropy_source"] = "logits"
    elif all(r["probs"] is not None for r in records):
        metrics["cross_entropy"] = math.fsum(-math.log(max(r["probs"][r["true"]], 1e-12))
                                             for r in records) / evaluated
        metrics["cross_entropy_source"] = "probabilities (clamped at 1e-12)"
    if mode == "pipeline":
        metrics["top3_accuracy"] = sum(bool(r["top3_correct"]) for r in records) / evaluated

    per_class = _per_class_rows(result.per_class, result.confusion_matrix, species, records)
    ranked = sorted((r for r in per_class if r["support"]),
                    key=lambda r: (-r["f1"], -r["support"], r["class_id"]))
    high_conf_errors = sorted((r for r in records if not r["correct"] and r["confidence"] is not None
                               and r["confidence"] >= high_confidence),
                              key=lambda r: (-r["confidence"], r["sample_id"]))
    summary = {
        "split": split, "split_label": SPLIT_LABELS[split], "held_out": split in HELD_OUT_SPLITS,
        "mode": mode,
        "counts": {"attempted": attempted, "evaluated": evaluated, "failed": len(failures),
                   "failed_by_stage": dict(Counter(f.get("error_stage", "") for f in failures))},
        "denominators": DENOMINATORS,
        "metrics": metrics,
        "bootstrap_95ci": bootstrap_intervals(records, bootstrap_resamples, seed),
        "confidence": confidence_summary(records),
        # Pipeline latency covers every attempted image, including no-detection ones.
        "latency_ms": latency_summary(records if pipeline_records is None else [
            {"latency_ms": _float_or_none(str(r["latency_ms"]))} for r in pipeline_records]),
        "threshold_report": (None if review_threshold is None
                             else threshold_report(records, review_threshold, attempted)),
        "top_confusions": confusion_pairs(result.confusion_matrix, species),
        "strongest_classes": [_brief(r) for r in ranked[:STRONG_WEAK_COUNT]],
        "weakest_classes": [_brief(r) for r in ranked[::-1][:STRONG_WEAK_COUNT]],
        "high_confidence_cutoff": high_confidence,
        "high_confidence_errors": len(high_conf_errors),
        "pipeline": None if pipeline_records is None else pipeline_summary(pipeline_records, species),
    }
    return {"summary": as_jsonable(summary), "per_class": per_class, "records": records,
            "confusion": result.confusion_matrix, "species": species,
            "high_confidence_errors": high_conf_errors,
            "conditions": condition_analysis(records)}


def _brief(row):
    return {k: row[k] for k in ("class_id", "scientific_name", "support", "precision",
                                "recall", "f1")}


def pipeline_summary(pipeline_records: Sequence[dict], species) -> dict:
    """End-to-end metrics where every attempted image is the denominator."""
    n = len(pipeline_records)
    outcomes = Counter(r["outcome"] for r in pipeline_records)
    detected = sum(int(r["detections"]) > 0 for r in pipeline_records)
    classified = outcomes["recognized"] + outcomes["misidentified"]
    per_class = []
    for c, name in enumerate(species):
        members = [r for r in pipeline_records if int(r["true_class_id"]) == c]
        if members:
            per_class.append({"class_id": c, "scientific_name": name, "attempted": len(members),
                              "end_to_end_recall": sum(r["outcome"] == "recognized"
                                                       for r in members) / len(members),
                              "detection_coverage": sum(int(r["detections"]) > 0
                                                        for r in members) / len(members)})
    return {
        "attempted": n,
        "outcomes": {k: outcomes.get(k, 0) for k in
                     ("recognized", "misidentified", "no_detection", "input_error",
                      "detector_error", "crop_or_classifier_error")},
        "detection_coverage": detected / n,
        "multi_animal_images": sum(int(r["detections"]) > 1 for r in pipeline_records),
        "end_to_end_recognition_accuracy": outcomes["recognized"] / n,
        "end_to_end_top3_accuracy": sum(r.get("top3_correct") in (1, "1")
                                        for r in pipeline_records) / n,
        "classification_accuracy_given_detection": (outcomes["recognized"] / classified
                                                    if classified else None),
        "primary_detection_policy": "highest detector confidence, then larger box, then "
                                    "earlier detection; ground truth is never used",
        "per_class": per_class,
    }


# --------------------------------------------------------------------------------------
# Writing one split's reports
# --------------------------------------------------------------------------------------

PER_CLASS_FIELDS = ["class_id", "scientific_name", "support", "predicted_count", "correct",
                    "precision", "recall", "f1", "false_positives", "false_negatives",
                    "most_confused_as", "most_confused_as_count",
                    "most_common_false_positive_source", "false_positive_source_count",
                    "mean_confidence_true_class"]
EXAMPLE_FIELDS = ["sample_id", "local_path", "true_species", "predicted_species", "confidence",
                  "attribution"]


def _mistake_rows(records, species):
    rows = []
    for r in records:
        if r["correct"]:
            continue
        rows.append({"sample_id": r["sample_id"], "local_path": r["local_path"],
                     "true_id": r["true"], "true_species": species[r["true"]],
                     "predicted_id": r["pred"], "predicted_species": species[r["pred"]],
                     "predicted_confidence": r["confidence"],
                     "true_class_probability": None if r["probs"] is None else r["probs"][r["true"]],
                     "cross_entropy": r["cross_entropy"], "attribution": attribution(r)})
    return sorted(rows, key=lambda row: (-(row["predicted_confidence"] or 0), row["sample_id"]))


def write_split_reports(run_dir, report: dict, *, figures: bool = True, examples_per_figure: int = 8,
                        image_root: Path | None = None, training_history=None) -> list[str]:
    """Write every report file for one split into ``run_dir``; return the file names."""
    run_dir = Path(run_dir)
    summary, species = report["summary"], report["species"]
    records, confusion = report["records"], report["confusion"]
    written = []

    def add(name):
        written.append(name)
        return run_dir / name

    write_csv(add("per_class.csv"), PER_CLASS_FIELDS, report["per_class"])
    write_confusion_csv(add("confusion_matrix.csv"), confusion, species)
    write_csv(add("top_confusions.csv"), ["true_class_id", "true_species", "pred_class_id",
                                          "predicted_species", "count", "share_of_true_class"],
              summary["top_confusions"])
    mistakes = _mistake_rows(records, species)
    write_csv(add("mistakes.csv"), list(mistakes[0]) if mistakes else
              ["sample_id", "local_path", "true_id", "true_species", "predicted_id",
               "predicted_species", "predicted_confidence", "true_class_probability",
               "cross_entropy", "attribution"], mistakes)
    cutoff = summary["high_confidence_cutoff"]
    write_csv(add("high_confidence_errors.csv"),
              list(mistakes[0]) if mistakes else ["sample_id"],
              [m for m in mistakes if (m["predicted_confidence"] or 0) >= cutoff])
    write_csv(add("condition_analysis.csv"), ["factor", "bucket", "images", "accuracy"],
              report["conditions"])
    examples = {kind: select_examples(records, kind, examples_per_figure, species)
                for kind in ("correct", "incorrect")}
    for kind, rows in examples.items():
        write_csv(add(f"examples_{kind}.csv"), EXAMPLE_FIELDS, rows)
    if summary["pipeline"]:
        write_csv(add("pipeline_per_class.csv"), ["class_id", "scientific_name", "attempted",
                                                  "end_to_end_recall", "detection_coverage"],
                  summary["pipeline"]["per_class"])

    add("summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                   encoding="utf-8")
    add("report.md").write_text(format_split_markdown(summary, report["per_class"]),
                                encoding="utf-8")

    title = f"WildQuest {summary['split_label']} confusion matrix ({summary['mode']})"
    save_confusion_png(add("confusion_matrix.png"), confusion, species, title=title)
    if figures:
        from . import final_plots
        written += final_plots.split_figures(run_dir, report, examples, image_root=image_root,
                                             training_history=training_history)
    return written


def _pct(value):
    return "n/a" if value is None else f"{value:.1%}"


def _num(value, digits=4):
    return "n/a" if value is None else f"{value:.{digits}f}"


def format_split_markdown(summary: dict, per_class: Sequence[dict]) -> str:
    m, c = summary["metrics"], summary["counts"]
    ci = summary.get("bootstrap_95ci")
    lines = [
        f"# WildQuest final evaluation: {summary['split_label']} ({summary['mode']})", "",
        ("**Held-out split.** Do not tune, retrain, or choose thresholds with these results."
         if summary["held_out"] else
         "Development split (not a held-out result)."), "",
        "## Sample counts", "",
        "| Attempted | Evaluated | Failed |", "|---:|---:|---:|",
        f"| {c['attempted']:,} | {c['evaluated']:,} | {c['failed']:,} |", "",
        "## Overall metrics", "",
        "| Metric | Value | Denominator |", "|---|---:|---|",
        f"| Top-1 accuracy | {_pct(m['top1_accuracy'])} | evaluated images |",
        f"| Top-3 accuracy | {_pct(m.get('top3_accuracy'))} | evaluated images |",
        f"| Accuracy over attempted | {_pct(m['accuracy_over_attempted'])} | attempted images (failures = wrong) |",
        f"| Macro F1 | {_num(m['macro_f1'])} | 25 classes, unweighted |",
        f"| Weighted F1 | {_num(m['weighted_f1'])} | weighted by support |",
        f"| Macro precision / recall | {_num(m['macro_precision'])} / {_num(m['macro_recall'])} | 25 classes |",
        f"| Cross-entropy | {_num(m.get('cross_entropy'))} | evaluated images |",
    ]
    if ci:
        lines += ["", f"Bootstrap 95% intervals ({ci['resamples']} resamples, seed {ci['seed']}): "
                  f"accuracy {_pct(ci['top1_accuracy'][0])}–{_pct(ci['top1_accuracy'][1])}, "
                  f"macro F1 {_num(ci['macro_f1'][0])}–{_num(ci['macro_f1'][1])}."]
    t = summary.get("threshold_report")
    if t:
        lines += ["", f"## Confidence threshold {t['threshold']:.2f} (supplied, not tuned here)", "",
                  "| Auto-accepted | Uncertain (NEEDS_REVIEW) | Accuracy of accepted | "
                  "Overall accuracy | High-confidence errors |", "|---:|---:|---:|---:|---:|",
                  f"| {t['accepted']:,} ({_pct(t['accepted_share'])}) | {t['uncertain']:,} "
                  f"({_pct(t['uncertain_share'])}) | {_pct(t['accepted_accuracy'])} | "
                  f"{_pct(t['overall_accuracy_before_filtering'])} | {t['high_confidence_incorrect']:,} |"]
    lat = summary.get("latency_ms")
    if lat:
        lines += ["", f"Latency (ms/image): mean {lat['mean_ms']:.2f}, median {lat['median_ms']:.2f}, "
                  f"p95 {lat['p95_ms']:.2f}, max {lat['max_ms']:.2f}."]
    p = summary.get("pipeline")
    if p:
        o = p["outcomes"]
        lines += ["", "## End-to-end CV pipeline", "",
                  f"- Detection coverage: {_pct(p['detection_coverage'])}",
                  f"- End-to-end recognition accuracy: {_pct(p['end_to_end_recognition_accuracy'])}",
                  f"- Classification accuracy given a detection: "
                  f"{_pct(p['classification_accuracy_given_detection'])}",
                  "- Outcomes: " + ", ".join(f"{k} {v}" for k, v in o.items()),
                  f"- Primary detection: {p['primary_detection_policy']}"]
    for title, key in (("Strongest species (F1)", "strongest_classes"),
                       ("Weakest species (F1)", "weakest_classes")):
        lines += ["", f"## {title}", "", "| Species | F1 | Precision | Recall | Support |",
                  "|---|---:|---:|---:|---:|"]
        lines += [f"| *{r['scientific_name']}* | {r['f1']:.3f} | {r['precision']:.3f} | "
                  f"{r['recall']:.3f} | {r['support']} |" for r in summary[key]]
    lines += ["", "## Most common confusions (true → predicted)", ""]
    if summary["top_confusions"]:
        lines += ["| True | Predicted | Count | Share of true class |", "|---|---|---:|---:|"]
        lines += [f"| *{r['true_species']}* | *{r['predicted_species']}* | {r['count']} | "
                  f"{_pct(r['share_of_true_class'])} |" for r in summary["top_confusions"][:10]]
    else:
        lines.append("No misclassifications.")
    lines += ["", f"High-confidence errors (confidence ≥ {summary['high_confidence_cutoff']:.2f}): "
              f"{summary['high_confidence_errors']}", "",
              "Metric definitions: see Code/docs/final_evaluation.md. Per-class details: "
              "per_class.csv."]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
# General test vs DMV test comparison
# --------------------------------------------------------------------------------------

def load_run(run_dir) -> dict:
    run_dir = Path(run_dir)
    try:
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        with (run_dir / "per_class.csv").open(newline="", encoding="utf-8") as stream:
            per_class = list(csv.DictReader(stream))
    except (OSError, json.JSONDecodeError) as exc:
        raise FinalEvaluationError(f"{run_dir} is not a final evaluation result: {exc}") from exc
    metadata_path = run_dir / "evaluation_metadata.json"
    metadata = (json.loads(metadata_path.read_text(encoding="utf-8"))
                if metadata_path.is_file() else None)
    predictions = run_dir / "predictions.csv"
    return {"dir": run_dir.resolve(), "summary": summary, "per_class": per_class,
            "metadata": metadata, "predictions": predictions if predictions.is_file() else None}


def _meta(run, *keys):
    value = run["metadata"]
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def compare_runs(general_dir, dmv_dir, *, allow_different_models: bool = False,
                 bootstrap_resamples: int = 0, seed: int = 42) -> dict:
    """Side-by-side comparison. Deltas are second minus first (DMV − General).

    The two splits are never pooled into one headline number.
    """
    a, b = load_run(general_dir), load_run(dmv_dir)
    if a["dir"] == b["dir"]:
        raise FinalEvaluationError("Compare two different evaluation directories")
    sa, sb = a["summary"], b["summary"]
    if sa["split"] == sb["split"] and sa["split"] in HELD_OUT_SPLITS:
        raise FinalEvaluationError(f"Both results are the {sa['split']} split; compare General with DMV")
    if sa["mode"] != sb["mode"]:
        raise FinalEvaluationError("Cannot compare classifier results with pipeline results")
    problems = []
    for keys, what in ((("classifier", "checkpoint_sha256"), "checkpoint"),
                       (("dataset", "manifest_sha256"), "manifest")):
        va, vb = _meta(a, *keys), _meta(b, *keys)
        if va and vb and va != vb:
            problems.append(f"{what} SHA-256 differs")
    if problems and not allow_different_models:
        raise FinalEvaluationError("Results come from different models or data: " + "; ".join(problems))

    metric_names = ["top1_accuracy", "top3_accuracy", "accuracy_over_attempted", "macro_f1",
                    "weighted_f1", "macro_precision", "macro_recall", "cross_entropy"]
    overall = []
    for name in metric_names:
        va, vb = sa["metrics"].get(name), sb["metrics"].get(name)
        overall.append({"metric": name, "first": va, "second": vb,
                        "difference": None if va is None or vb is None else vb - va})
    for name in ("attempted", "evaluated", "failed"):
        overall.append({"metric": f"{name}_images", "first": sa["counts"][name],
                        "second": sb["counts"][name],
                        "difference": sb["counts"][name] - sa["counts"][name]})

    pb = {row["class_id"]: row for row in b["per_class"]}
    per_class = []
    for ra in a["per_class"]:
        rb = pb[ra["class_id"]]
        row = {"class_id": int(ra["class_id"]), "scientific_name": ra["scientific_name"]}
        for key in ("support", "precision", "recall", "f1"):
            cast = int if key == "support" else float
            row[f"{key}_first"], row[f"{key}_second"] = cast(ra[key]), cast(rb[key])
        row["f1_difference"] = row["f1_second"] - row["f1_first"]
        row["recall_difference"] = row["recall_second"] - row["recall_first"]
        row["support_difference"] = row["support_second"] - row["support_first"]
        row["low_support"] = min(row["support_first"], row["support_second"]) < LOW_SUPPORT
        per_class.append(row)

    def pair_key(r):
        return (r["true_species"], r["predicted_species"])

    ca = {pair_key(r): r for r in sa["top_confusions"]}
    cb = {pair_key(r): r for r in sb["top_confusions"]}
    confusions = []
    for key in sorted(set(ca) | set(cb), key=lambda k: (-(cb.get(k, {}).get("count", 0)
                                                          + ca.get(k, {}).get("count", 0)), k)):
        confusions.append({
            "true_species": key[0], "predicted_species": key[1],
            "count_first": ca.get(key, {}).get("count", 0),
            "share_first": ca.get(key, {}).get("share_of_true_class"),
            "count_second": cb.get(key, {}).get("count", 0),
            "share_second": cb.get(key, {}).get("share_of_true_class"),
            "in_top_list": "both" if key in ca and key in cb else
                           ("first only" if key in ca else "second only"),
        })

    difference_ci = None
    if bootstrap_resamples and a["predictions"] and b["predictions"]:
        difference_ci = bootstrap_difference(a["predictions"], b["predictions"],
                                             bootstrap_resamples, seed)
    label_a, label_b = sa["split_label"], sb["split_label"]
    if label_a == label_b:  # e.g. two development fixtures: add the run IDs
        label_a = f"{label_a} ({_meta(a, 'run_id') or a['dir'].parent.name})"
        label_b = f"{label_b} ({_meta(b, 'run_id') or b['dir'].parent.name})"
    comparison = {
        "first": {"dir": str(a["dir"]), "split": sa["split"], "label": label_a},
        "second": {"dir": str(b["dir"]), "split": sb["split"], "label": label_b},
        "difference_convention": "second minus first",
        "pooled_headline": None,
        "pooled_headline_note": "Splits are reported separately and never pooled.",
        "development_fixture": not (sa["held_out"] and sb["held_out"]),
        "warnings": problems,
        "overall": overall,
        "difference_bootstrap_95ci": difference_ci,
        "per_class": per_class,
        "confusions": confusions,
    }
    comparison["observations"] = observations(comparison)
    return as_jsonable(comparison)


def bootstrap_difference(first_csv, second_csv, resamples: int, seed: int) -> dict:
    """95% percentile intervals for (second − first) accuracy and macro F1, resampling each
    split's images independently."""
    rng = random.Random(seed)
    pa = [(r["true"], r["pred"]) for r in load_records(first_csv)]
    pb = [(r["true"], r["pred"]) for r in load_records(second_csv)]
    d_acc, d_f1 = [], []
    for _ in range(resamples):
        acc_a, f1_a = macro_f1_from_pairs([pa[rng.randrange(len(pa))] for _ in pa])
        acc_b, f1_b = macro_f1_from_pairs([pb[rng.randrange(len(pb))] for _ in pb])
        d_acc.append(acc_b - acc_a)
        d_f1.append(f1_b - f1_a)
    d_acc.sort()
    d_f1.sort()
    return {"resamples": resamples, "seed": seed, "level": 0.95,
            "top1_accuracy_difference": [_percentile(d_acc, 2.5), _percentile(d_acc, 97.5)],
            "macro_f1_difference": [_percentile(d_f1, 2.5), _percentile(d_f1, 97.5)]}


def observations(comparison: dict) -> list[str]:
    """Factual statements for the regional-generalization discussion (no interpretation)."""
    first, second = comparison["first"]["label"], comparison["second"]["label"]
    overall = {row["metric"]: row for row in comparison["overall"]}
    notes = []
    for name, label in (("top1_accuracy", "Top-1 accuracy"), ("macro_f1", "Macro F1")):
        row = overall[name]
        if row["difference"] is not None:
            unit = (f"{row['difference'] * 100:+.1f} percentage points" if name == "top1_accuracy"
                    else f"{row['difference']:+.3f}")
            notes.append(f"{label}: {first} {row['first']:.4f}, {second} {row['second']:.4f} "
                         f"({unit}).")
    ci = comparison.get("difference_bootstrap_95ci")
    if ci:
        lo, hi = ci["top1_accuracy_difference"]
        crosses = lo <= 0 <= hi
        notes.append(f"Bootstrap 95% interval for the accuracy difference: [{lo * 100:+.1f}, "
                     f"{hi * 100:+.1f}] points; it {'includes' if crosses else 'excludes'} zero.")
    reliable = [r for r in comparison["per_class"] if not r["low_support"]]
    drops = sorted(reliable, key=lambda r: r["f1_difference"])[:3]
    gains = sorted(reliable, key=lambda r: -r["f1_difference"])[:3]
    if drops and drops[0]["f1_difference"] < 0:
        notes.append("Largest per-species F1 decreases: " + ", ".join(
            f"{r['scientific_name']} ({r['f1_difference']:+.3f})" for r in drops
            if r["f1_difference"] < 0) + ".")
    if gains and gains[0]["f1_difference"] > 0:
        notes.append("Largest per-species F1 increases: " + ", ".join(
            f"{r['scientific_name']} ({r['f1_difference']:+.3f})" for r in gains
            if r["f1_difference"] > 0) + ".")
    low = [r["scientific_name"] for r in comparison["per_class"] if r["low_support"]]
    if low:
        notes.append(f"{len(low)} species have fewer than {LOW_SUPPORT} images in a split; "
                     "their differences are unreliable.")
    new_pairs = [c for c in comparison["confusions"] if c["in_top_list"] == "second only"][:3]
    if new_pairs:
        notes.append(f"Confusions frequent only in {second}: " + ", ".join(
            f"{c['true_species']} → {c['predicted_species']} ({c['count_second']})"
            for c in new_pairs) + ".")
    return notes


COMPARISON_PER_CLASS_FIELDS = [
    "class_id", "scientific_name", "support_first", "support_second", "support_difference",
    "precision_first", "precision_second", "recall_first", "recall_second", "recall_difference",
    "f1_first", "f1_second", "f1_difference", "low_support"]


def write_comparison(comparison: dict, output_dir, *, figures: bool = True) -> list[str]:
    output_dir = Path(output_dir)
    try:
        output_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise FinalEvaluationError(f"{output_dir} already exists; comparisons are never overwritten") from None
    (output_dir / "comparison_summary.json").write_text(
        json.dumps(comparison, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_csv(output_dir / "comparison_overall.csv", ["metric", "first", "second", "difference"],
              comparison["overall"])
    write_csv(output_dir / "comparison_per_class.csv", COMPARISON_PER_CLASS_FIELDS,
              comparison["per_class"])
    write_csv(output_dir / "comparison_confusions.csv",
              ["true_species", "predicted_species", "count_first", "share_first", "count_second",
               "share_second", "in_top_list"], comparison["confusions"])
    (output_dir / "comparison.md").write_text(format_comparison_markdown(comparison),
                                              encoding="utf-8")
    written = ["comparison_summary.json", "comparison_overall.csv", "comparison_per_class.csv",
               "comparison_confusions.csv", "comparison.md"]
    if figures:
        from . import final_plots
        written += final_plots.comparison_figures(output_dir, comparison)
    return written


def format_comparison_markdown(comparison: dict) -> str:
    first, second = comparison["first"]["label"], comparison["second"]["label"]
    lines = [f"# {first} vs {second}", ""]
    if comparison["development_fixture"]:
        lines += ["> Development comparison (not both held-out splits). Not a final result.", ""]
    lines += ["Differences are " + f"{second} − {first}. The splits are reported separately; "
              "no pooled headline accuracy is computed.", "",
              f"| Metric | {first} | {second} | Difference |", "|---|---:|---:|---:|"]
    for row in comparison["overall"]:
        fmt = (lambda v: "n/a" if v is None else (f"{v:,}" if isinstance(v, int) else f"{v:.4f}"))
        diff = row["difference"]
        diff_text = "n/a" if diff is None else (f"{diff:+,}" if isinstance(diff, int) else f"{diff:+.4f}")
        lines.append(f"| {row['metric']} | {fmt(row['first'])} | {fmt(row['second'])} | {diff_text} |")
    lines += ["", "## Observations (facts for the regional-generalization discussion)", ""]
    lines += [f"- {note}" for note in comparison["observations"]]
    lines += ["", "## Per-species F1", "",
              f"| Species | Support ({first}) | Support ({second}) | F1 ({first}) | F1 ({second}) | Δ F1 |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in sorted(comparison["per_class"], key=lambda r: r["f1_difference"]):
        flag = " ⚠" if r["low_support"] else ""
        lines.append(f"| *{r['scientific_name']}*{flag} | {r['support_first']} | {r['support_second']} | "
                     f"{r['f1_first']:.3f} | {r['f1_second']:.3f} | {r['f1_difference']:+.3f} |")
    lines += ["", f"⚠ = fewer than {LOW_SUPPORT} images in a split.", ""]
    return "\n".join(lines)
