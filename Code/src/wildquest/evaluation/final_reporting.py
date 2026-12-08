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
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import median
from typing import Iterable, Sequence

from .final_runner import (CLASS_COUNT, ERROR_STAGES, FAILURE_FIELDS, FORMAL_COUNTS,
                           HELD_OUT_SPLITS, NLL_FLOOR, PIPELINE_FIELDS, PIPELINE_OUTCOMES, PRIMARY_POLICY,
                           SPLIT_LABELS, V2_MODES,
                           FinalEvaluationConfig, FinalEvaluationError, Sample, as_jsonable,
                           canonical_population, json_sha256, load_class_mapping, sha256_file,
                           validate_protocol)
from .metrics import confusion_metrics, evaluate_predictions
from .predictions import MAPPING_PATH, load_species, read_predictions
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
    "conditional_top1_accuracy": "Top-1 hits / successful predictions",
    "conditional_top3_accuracy": "Top-3 hits / successful predictions with complete Top-3 availability",
    "conditional_macro_f1": "unweighted mean of successful-prediction class F1 over all 25 species",
    "all_attempt_top1_recognition_accuracy": "Top-1 hits / all attempted images",
    "all_attempt_top3_recognition_accuracy": "Top-3 hits / all attempted images when ranks are available",
    "all_attempt_macro_f1": "unweighted mean over 25 species; unavailable predictions add false negatives",
    "conditional_per_class": "successful true-class support and species predictions",
    "all_attempt_per_class": "true-class support includes unavailable predictions; precision uses species predictions",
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
    validated = list(read_predictions(path, CLASS_COUNT, allow_empty=True))
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = {"sample_id", "split"} - set(reader.fieldnames or ())
        if missing:
            raise FinalEvaluationError(f"{path}: final evaluation needs columns {sorted(missing)}")
        extras = list(reader)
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
        if split not in SPLIT_LABELS or extra.get("status", "ok") != "ok":
            raise FinalEvaluationError(f"{path}: invalid split or successful prediction status for {sample_id}")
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
        ranked_export = extra.get("top3_class_ids")
        ranked_scores = extra.get("top3_probabilities")
        if top3 not in (None, "", "0", "1"):
            raise FinalEvaluationError(f"{path}: invalid Top-3 status for {sample_id}")
        if ranked_export or ranked_scores:
            try:
                ranks = [int(i) for i in (ranked_export or "").split()]
                if (len(ranks) != 3 or len(set(ranks)) != 3 or ranks[0] != pred_id
                        or any(i not in range(CLASS_COUNT) for i in ranks)
                        or top3 != str(int(true_id in ranks))):
                    raise ValueError
                if ranked_scores:
                    scores = [float(p) for p in ranked_scores.split()]
                    if (len(scores) != 3 or not 0 <= scores[2] <= scores[1] <= scores[0] <= 1
                            or sum(scores) > 1.00001 or scores[0] != confidence):
                        raise ValueError
            except ValueError as exc:
                raise FinalEvaluationError(f"{path}: invalid Top-3 export for {sample_id}") from exc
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
            "has_top3_export": bool(ranked_export and ranked_scores),
            "photo_id": extra.get("photo_id", ""), "observer_id": extra.get("observer_id", ""),
            "license": extra.get("license", ""),
            "observation_uuid": extra.get("observation_uuid", ""),
            "photo_url": extra.get("photo_url", ""), "source_snapshot": extra.get("source_snapshot", ""),
        })
    splits = {r["split"] for r in records}
    if len(splits) > 1:
        raise FinalEvaluationError(f"{path}: rows come from several splits {sorted(splits)}")
    return records


def load_failures(path, expected_split: str | None = None, *, successful_ids=()) -> list[dict]:
    if path is None:
        return []
    path = Path(path)
    if not path.is_file():
        raise FinalEvaluationError(f"Failure CSV does not exist: {path}")
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        if not set(FAILURE_FIELDS).issubset(header) or len(set(header)) != len(header):
            raise FinalEvaluationError(f"{path}: invalid or missing failure CSV columns")
        rows = list(reader)
    return validate_failures(rows, expected_split, successful_ids=successful_ids, source=str(path))


def validate_failures(rows, expected_split, *, successful_ids=(), source="failure records"):
    seen, successful = set(), set(successful_ids)
    class_ids = {str(i) for i in range(CLASS_COUNT)}
    validated = []
    for row in rows:
        if not set(FAILURE_FIELDS).issubset(row) or None in row or any(
                row[field] is None for field in FAILURE_FIELDS):
            raise FinalEvaluationError(f"{source}: incomplete failure record")
        sample_id = str(row["sample_id"]).strip()
        if not sample_id or sample_id in seen:
            raise FinalEvaluationError(f"{source}: empty or duplicate failure sample_id {sample_id!r}")
        if sample_id in successful:
            raise FinalEvaluationError(f"{source}: failure ID {sample_id} overlaps successful predictions")
        if row["split"] not in SPLIT_LABELS or (expected_split and row["split"] != expected_split):
            raise FinalEvaluationError(f"{source}: failure {sample_id} has an unexpected split")
        class_id = str(row["true_class_id"])
        if class_id not in class_ids:
            raise FinalEvaluationError(f"{source}: invalid failure class ID {class_id!r} for {sample_id}")
        stage, status = row["error_stage"], row["status"]
        valid_error = status == "failed" and stage in ERROR_STAGES and str(row["error_type"]).strip()
        valid_no_detection = status == stage == "no_detection" and not str(row["error_type"]).strip()
        if not (valid_error or valid_no_detection) or not str(row["error_message"]).strip():
            raise FinalEvaluationError(f"{source}: invalid failure status or stage details for {sample_id}")
        seen.add(sample_id)
        validated.append({**row, "sample_id": sample_id, "true_class_id": int(class_id)})
    if len({row["split"] for row in validated}) > 1:
        raise FinalEvaluationError(f"{source}: mixed failure splits")
    return validated


def reconcile_inventory(inventory, records, failures, split):
    """Match every selected ID, path, split, and ground-truth class exactly once."""
    expected = {s.sample_id: (s.split, s.true_class_id, s.local_path) for s in inventory}
    if len(expected) != len(inventory) or any(not sid or value[0] != split
                                             for sid, value in expected.items()):
        raise FinalEvaluationError("Invalid or duplicate selected sample in the inventory")
    actual = {r["sample_id"]: (r["split"], r["true"], r["local_path"]) for r in records}
    actual.update({r["sample_id"]: (r["split"], int(r["true_class_id"]), r["local_path"])
                   for r in failures})
    missing, extra = sorted(expected.keys() - actual.keys()), sorted(actual.keys() - expected.keys())
    mismatch = sorted(k for k in actual.keys() & expected.keys() if actual[k] != expected[k])
    if missing or extra or mismatch or len(actual) != len(records) + len(failures):
        raise FinalEvaluationError(f"Selected samples do not reconcile with outcomes. "
                                   f"Missing {missing[:5]}, unexpected {extra[:5]}, mismatched {mismatch[:5]}")


def reconcile_pipeline(rows, records, failures, split):
    indexed = {r["sample_id"]: r for r in records}
    for row in rows:
        if row["status"] == "ok":
            record = indexed.get(row["sample_id"])
            if (record is None
                    or (row["split"], row["local_path"], int(row["true_class_id"]),
                        int(row["pred_class_id"]), float(row["confidence"]),
                        row["top3_correct"] in ("1", 1), row["outcome"])
                    != (record["split"], record["local_path"], record["true"], record["pred"],
                        record["confidence"], record["top3_correct"],
                        "recognized" if record["correct"] else "misidentified")):
                raise FinalEvaluationError(f"Pipeline prediction mismatch for {row['sample_id']}")
        elif row["outcome"] not in PIPELINE_OUTCOMES[2:]:
            raise FinalEvaluationError(f"Invalid unavailable pipeline outcome for {row['sample_id']}")
    pipeline_failures = validate_failures(
        [{k: r[k] for k in FAILURE_FIELDS} for r in rows if r["status"] != "ok"], split)
    if (Counter(r["sample_id"] for r in rows) != Counter(r["sample_id"] for r in [*records, *failures])
            or pipeline_failures != failures):
        raise FinalEvaluationError("Pipeline outcomes and recorded failures do not reconcile")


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
        confidences = [r["probs"][c] for r in records if r["true"] == c and r["probs"] is not None]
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


def macro_f1_from_pairs(pairs: Sequence[tuple[int, int | None]]) -> tuple[float, float]:
    """(accuracy, macro F1) via the shared confusion_metrics implementation."""
    matrix = [[0] * CLASS_COUNT for _ in range(CLASS_COUNT)]
    unavailable = [0] * CLASS_COUNT
    for t, p in pairs:
        if p is None:
            unavailable[t] += 1
        else:
            matrix[t][p] += 1
    metrics, _ = confusion_metrics(matrix, unavailable=unavailable)
    return metrics["top1_accuracy"], metrics["macro_f1"]


def bootstrap_intervals(records: Sequence[dict], resamples: int, seed: int, *,
                        denominator="conditional_successful_predictions") -> dict | None:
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
    return {"resamples": resamples, "seed": seed, "level": 0.95, "unit": "image",
            "denominator": denominator,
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
    if record.get("split") == "synthetic":
        return "Synthetic fixture metadata"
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
             "confidence": r["confidence"], "attribution": attribution(r),
             **{k: r.get(k, "") for k in ("photo_id", "observer_id", "license", "photo_url",
                                          "observation_uuid", "source_snapshot")}} for r in chosen]


def compute_split_report(predictions_path, *, split: str, failures: Sequence[dict] = (),
                         mode: str = "classifier", review_threshold: float | None = None,
                         high_confidence: float = 0.9, bootstrap_resamples: int = 0,
                         seed: int = 42, pipeline_records: Sequence[dict] | None = None,
                         origin: str | None = None, inventory=None) -> dict:
    """All metrics and analyses for one split. Nothing is written to disk."""
    species = load_species()
    records = load_records(predictions_path, expected_split=split)
    failures = validate_failures(failures, split, successful_ids=(r["sample_id"] for r in records))
    if inventory is not None:
        reconcile_inventory(inventory, records, failures, split)
    origin = origin or ("synthetic" if split == "synthetic" else "imported")
    evaluated, attempted = len(records), len(records) + len(failures)
    if not attempted:
        raise FinalEvaluationError("No attempted samples: prediction and failure files are both empty")
    if pipeline_records is not None:
        reconcile_pipeline(pipeline_records, records, failures, split)

    missing = Counter(f["true_class_id"] for f in failures)
    unavailable = [missing[i] for i in range(CLASS_COUNT)]
    if evaluated:
        result = evaluate_predictions(predictions_path)
        metrics, per_class, confusion = dict(result.metrics), result.per_class, result.confusion_matrix
        metrics["weighted_f1"] = math.fsum(r["f1"] * r["support"] for r in per_class) / evaluated
    else:
        confusion = [[0] * CLASS_COUNT for _ in range(CLASS_COUNT)]
        metrics = dict.fromkeys(("top1_accuracy", "top3_accuracy", "macro_f1", "macro_precision",
                                 "macro_recall", "weighted_f1"))
        metrics.update(correct=0, total=0)
        per_class = [{"class_id": i, "support": 0, "predicted_count": 0, "correct": 0,
                      "precision": None, "recall": None, "f1": None} for i in range(CLASS_COUNT)]
    if evaluated and all(r["cross_entropy"] is not None for r in records):
        metrics["cross_entropy"] = math.fsum(r["cross_entropy"] for r in records) / evaluated
        metrics["cross_entropy_source"] = {
            "synthetic": "synthetic fixture probabilities",
            "dataset": "measured classifier logits",
            "imported": "supplied CSV values (unverified provenance)",
        }[origin]
    elif evaluated and all(r["probs"] is not None for r in records):
        metrics["cross_entropy"] = math.fsum(-math.log(max(r["probs"][r["true"]], NLL_FLOOR))
                                             for r in records) / evaluated
        metrics["cross_entropy_source"] = f"probabilities (clamped at {NLL_FLOOR:g})"
    if evaluated and mode == "pipeline" and all(r["top3_correct"] is not None for r in records):
        metrics["top3_accuracy"] = sum(bool(r["top3_correct"]) for r in records) / evaluated
    if evaluated and mode in V2_MODES:
        if not all(r["has_top3_export"] and r["probs"] is not None for r in records):
            raise FinalEvaluationError("V2 requires complete probabilities and the production Top-3 ranking")
        metrics["top3_accuracy"] = sum(r["top3_correct"] for r in records) / evaluated
    top3 = metrics.get("top3_accuracy")
    all_metrics, all_per_class = confusion_metrics(confusion, unavailable=unavailable)
    # With zero successful predictions, Top-3 is zero when the export supports ranked output.
    with Path(predictions_path).open(newline="", encoding="utf-8-sig") as stream:
        header = next(csv.reader(stream), [])
    ranked_export = "prob_0" in header or "top3_correct" in header
    all_top3 = (0.0 if not evaluated and ranked_export else None) if top3 is None else (
        round(top3 * evaluated) / attempted)
    metrics.update(
        accuracy_over_attempted=all_metrics["top1_accuracy"],
        conditional_top1_accuracy=metrics["top1_accuracy"], conditional_top3_accuracy=top3,
        conditional_macro_f1=metrics["macro_f1"],
        all_attempt_top1_recognition_accuracy=all_metrics["top1_accuracy"],
        all_attempt_top3_recognition_accuracy=all_top3, all_attempt_macro_f1=all_metrics["macro_f1"])

    per_class = _per_class_rows(per_class, confusion, species, records)
    all_per_class = _per_class_rows(all_per_class, confusion, species, records)
    stages_by_class = defaultdict(Counter)
    for failure in failures:
        stages_by_class[failure["true_class_id"]][failure["error_stage"]] += 1
    for row in all_per_class:
        row["unavailable_predictions"] = missing[row["class_id"]]
    ranked = sorted((r for r in per_class if r["support"]),
                    key=lambda r: (-r["f1"], -r["support"], r["class_id"]))
    high_conf_errors = sorted((r for r in records if not r["correct"] and r["confidence"] is not None
                               and r["confidence"] >= high_confidence),
                              key=lambda r: (-r["confidence"], r["sample_id"]))
    no_detection = sum(f["status"] == "no_detection" for f in failures)
    run_status = ("completed" if evaluated else "completed_without_predictions"
                  if no_detection == attempted else "failed")
    attempts = records + [{"true": f["true_class_id"], "pred": None} for f in failures]
    latency_input = records if pipeline_records is None else [
        {"latency_ms": _float_or_none(str(r["latency_ms"]))} for r in pipeline_records]
    latency = latency_summary(latency_input)
    if latency:
        latency["source"] = (
            "Synthetic fixture timings" if origin == "synthetic" else
            "Imported timings with unverified measurement scope" if origin == "imported" else
            "End-to-end pipeline latency (image decoding, detection and classification)" if pipeline_records is not None else
            "Batched amortized classifier latency (transfer and forward pass, excludes image decoding)")
        latency["population"] = "all attempted images" if pipeline_records is not None else (
            "successful predictions with recorded timing")
    summary = {
        "split": split, "split_label": SPLIT_LABELS[split], "held_out": split in HELD_OUT_SPLITS,
        "mode": mode, "origin": origin, "status": run_status,
        "probability_export": ("limited Top-3 species probabilities" if pipeline_records is not None
                               else "full class probabilities" if "prob_0" in header
                               else "supplied prediction fields"),
        "counts": {"attempted": attempted, "evaluated": evaluated, "failed": len(failures),
                   "no_detection": no_detection, "error_samples": len(failures) - no_detection,
                   "failed_by_stage": dict(Counter(f["error_stage"] for f in failures)),
                   "failed_by_class": {str(k): missing[k] for k in sorted(missing)},
                   "failed_by_class_and_stage": {str(k): dict(stages_by_class[k])
                                                 for k in sorted(stages_by_class)}},
        "denominators": DENOMINATORS,
        "metrics": metrics,
        "bootstrap_95ci": bootstrap_intervals(records, bootstrap_resamples, seed),
        "all_attempt_bootstrap_95ci": bootstrap_intervals(
            attempts, bootstrap_resamples, seed, denominator="all_attempted_images"),
        "confidence": confidence_summary(records),
        # Pipeline latency covers every attempted image, including no-detection ones.
        "latency_ms": latency,
        "standalone_request_latency_ms": None,
        "threshold_report": (None if review_threshold is None or not evaluated
                             else threshold_report(records, review_threshold, attempted)),
        "top_confusions": confusion_pairs(confusion, species),
        "strongest_classes": [_brief(r) for r in ranked[:STRONG_WEAK_COUNT]],
        "weakest_classes": [_brief(r) for r in ranked[::-1][:STRONG_WEAK_COUNT]],
        "high_confidence_cutoff": high_confidence,
        "high_confidence_errors": len(high_conf_errors),
        "pipeline": None if pipeline_records is None else pipeline_summary(pipeline_records, species),
    }
    return {"summary": as_jsonable(summary), "per_class": per_class, "records": records,
            "confusion": confusion, "all_attempt_per_class": all_per_class,
            "unavailable": unavailable, "species": species, "latency_records": latency_input,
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
        "classification_success_coverage": classified / n,
        "classification_success_given_detection": classified / detected if detected else None,
        "conditional_classification_accuracy": outcomes["recognized"] / classified if classified else None,
        "primary_detection_policy": PRIMARY_POLICY,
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
                  "attribution", "photo_id", "observer_id", "license", "photo_url",
                  "observation_uuid", "source_snapshot"]
MISTAKE_FIELDS = ["sample_id", "local_path", "true_id", "true_species", "predicted_id",
                  "predicted_species", "predicted_confidence", "true_class_probability",
                  "cross_entropy", "attribution", "photo_url"]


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
                     "cross_entropy": r["cross_entropy"], "attribution": attribution(r),
                     "photo_url": r["photo_url"]})
    return sorted(rows, key=lambda row: (-(row["predicted_confidence"] or 0), row["sample_id"]))


def write_split_reports(run_dir, report: dict, *, figures: bool = True, examples_per_figure: int = 8,
                        example_image=None, training_history=None) -> list[str]:
    """Write every report file for one split into ``run_dir``; return the file names."""
    run_dir = Path(run_dir)
    summary, species = report["summary"], report["species"]
    records, confusion = report["records"], report["confusion"]
    written = []

    def add(name):
        written.append(name)
        return run_dir / name

    write_csv(add("per_class.csv"), PER_CLASS_FIELDS, report["per_class"])
    write_csv(add("all_attempt_per_class.csv"), [*PER_CLASS_FIELDS, "unavailable_predictions"],
              report["all_attempt_per_class"])
    write_confusion_csv(add("confusion_matrix.csv"), confusion, species)
    labels = [f"{i:02d}:{name}" for i, name in enumerate(species)]
    with add("all_attempt_confusion_matrix.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true\\predicted", *labels, "unavailable_prediction"])
        writer.writerows([label, *row, missing] for label, row, missing in
                         zip(labels, confusion, report["unavailable"]))
    write_csv(add("top_confusions.csv"), ["true_class_id", "true_species", "pred_class_id",
                                          "predicted_species", "count", "share_of_true_class"],
              summary["top_confusions"])
    mistakes = _mistake_rows(records, species)
    write_csv(add("mistakes.csv"), MISTAKE_FIELDS, mistakes)
    cutoff = summary["high_confidence_cutoff"]
    write_csv(add("high_confidence_errors.csv"), MISTAKE_FIELDS,
              [m for m in mistakes if m["predicted_confidence"] is not None
               and m["predicted_confidence"] >= cutoff])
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
    add("report.md").write_text(format_split_markdown(summary),
                                encoding="utf-8")

    title = f"WildQuest {summary['split_label']} confusion matrix ({summary['mode']}, successful predictions)"
    if figures and records:
        save_confusion_png(add("confusion_matrix.png"), confusion, species, title=title)
    if figures and (records or summary["latency_ms"] or training_history):
        from . import final_plots
        written += final_plots.split_figures(run_dir, report, examples, example_image=example_image,
                                             training_history=training_history)
    return written


def _pct(value):
    return "n/a" if value is None else f"{value:.1%}"


def _num(value, digits=4):
    return "n/a" if value is None else f"{value:.{digits}f}"


def format_split_markdown(summary: dict) -> str:
    m, c = summary["metrics"], summary["counts"]
    origin = summary["origin"]
    lines = [
        f"# WildQuest final evaluation: {summary['split_label']} ({summary['mode']})", "",
        {"synthetic": "Development-only synthetic fixture with generated predictions and timing.",
         "imported": "Imported CSV scoring. Original population coverage and inference provenance are unverified.",
         "dataset": "Dataset-backed held-out inference." if summary["held_out"] else
                    "Dataset-backed validation inference."}[origin], "",
        f"Run status · **{summary['status']}**", "",
        "## Sample counts", "",
        "| Attempted | Evaluated | Failed |", "|---:|---:|---:|",
        f"| {c['attempted']:,} | {c['evaluated']:,} | {c['failed']:,} |", "",
        "## Overall metrics", "",
        "| Metric | Value | Denominator |", "|---|---:|---|",
        f"| Conditional Top-1 | {_pct(m['conditional_top1_accuracy'])} | successful predictions |",
        f"| Conditional Top-3 | {_pct(m['conditional_top3_accuracy'])} | successful predictions |",
        f"| Conditional macro F1 | {_num(m['conditional_macro_f1'])} | 25 classes, successful predictions |",
        f"| All-attempt Top-1 recognition | {_pct(m['all_attempt_top1_recognition_accuracy'])} | attempted images |",
        f"| All-attempt Top-3 recognition | {_pct(m['all_attempt_top3_recognition_accuracy'])} | attempted images |",
        f"| All-attempt macro F1 | {_num(m['all_attempt_macro_f1'])} | 25 classes, all attempted images |",
        f"| Conditional weighted F1 | {_num(m['weighted_f1'])} | weighted by successfully predicted support |",
        f"| Conditional macro precision / recall | {_num(m['macro_precision'])} / {_num(m['macro_recall'])} | 25 classes |",
        f"| Cross-entropy | {_num(m.get('cross_entropy'))} | successful predictions ({m.get('cross_entropy_source', 'unavailable')}) |",
    ]
    for key, label in (("bootstrap_95ci", "Conditional"),
                       ("all_attempt_bootstrap_95ci", "All-attempt")):
        if ci := summary.get(key):
            lines += ["", f"{label} bootstrap 95% intervals ({ci['resamples']} image resamples, "
                      f"seed {ci['seed']}) · Top-1 {_pct(ci['top1_accuracy'][0])}–{_pct(ci['top1_accuracy'][1])}, "
                      f"macro F1 {_num(ci['macro_f1'][0])}–{_num(ci['macro_f1'][1])}."]
    if v2 := summary.get("v2"):
        lines += ["", "## Production V2 outcomes", "", "| Metric | Value | Denominator |",
                  "|---|---:|---|"]
        for key in ("abstention_aware_top1", "abstention_aware_top3", "abstention_aware_macro_f1",
                    "abstention_aware_weighted_f1", "all_attempt_weighted_f1", "accepted_accuracy",
                    "acceptance_coverage", "localization_coverage", "detection_coverage",
                    "expected_calibration_error", "negative_log_likelihood", "runtime_failure_rate",
                    "partial_failure_rate", "unavailable_rate"):
            lines.append(f"| {key.replace('_', ' ').capitalize()} | {_num(m[key])} | "
                         f"{summary['denominators'][key]} |")
        lines += ["", f"Runtime failure images {m['runtime_failure_images']:,}. Partial failure images "
                  f"{m['partial_failure_images']:,}. Per-stage counts are in runtime_errors_by_stage.csv."]
        if ci := v2["observation_bootstrap_95ci"]:
            lines += ["", f"All-attempt 95% intervals from {ci['resamples']:,} observation-cluster draws "
                      f"with seed {ci['seed']} and {ci['clusters_first']:,} clusters. "
                      f"Top-1 {_pct(ci['top1_accuracy'][0])}–{_pct(ci['top1_accuracy'][1])}. "
                      f"Macro F1 {_num(ci['macro_f1'][0])}–{_num(ci['macro_f1'][1])}."]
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
        lines += ["", f"{lat['source']} in ms for {lat['population']} · "
                  f"mean {lat['mean_ms']:.2f}, median {lat['median_ms']:.2f}, "
                  f"p95 {lat['p95_ms']:.2f}, max {lat['max_ms']:.2f}."]
    p = summary.get("pipeline")
    if p:
        o = p["outcomes"]
        lines += ["", "## End-to-end CV pipeline", "",
                  f"- Image-level detection coverage over attempts · {_pct(p['detection_coverage'])}",
                  f"- Classification success coverage over attempts · {_pct(p['classification_success_coverage'])}",
                  f"- End-to-end recognition accuracy: {_pct(p['end_to_end_recognition_accuracy'])}",
                  f"- Conditional classification accuracy over successfully classified images · "
                  f"{_pct(p['conditional_classification_accuracy'])}",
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
        lines.append("No successful species predictions." if not c["evaluated"] else "No misclassifications.")
    lines += ["", f"High-confidence errors (confidence ≥ {summary['high_confidence_cutoff']:.2f}): "
              f"{summary['high_confidence_errors']}", "",
              "Metric definitions: see Code/docs/final_evaluation.md. Per-class details: "
              "per_class.csv."]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
# General test vs DMV test comparison
# --------------------------------------------------------------------------------------

REQUIRED_OUTPUTS = {
    "run_status.json", "summary.json", "evaluation_metadata.json", "predictions.csv",
    "failed_samples.csv", "selected_samples.csv", "per_class.csv", "all_attempt_per_class.csv",
    "confusion_matrix.csv", "all_attempt_confusion_matrix.csv", "report.md",
}


def _read_json(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise FinalEvaluationError(f"Expected a JSON object in {path}")
    return data


def _read_inventory(path):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        fields = set(Sample.__dataclass_fields__)
        if len(header) != len(set(header)) or set(header) not in (fields, fields - {"group"}):
            raise FinalEvaluationError(f"Invalid selected sample inventory: {path}")
        return [Sample(**{**row, "true_class_id": int(row["true_class_id"])}) for row in reader]


def load_run(run_dir) -> dict:
    run_dir = Path(run_dir).resolve()
    if any((run_dir / name).exists() for name in (
            "RUN_FAILED.txt", "RUN_INTERRUPTED.txt", "RUN_INCOMPLETE.txt", ".run_status.json.tmp")):
        raise FinalEvaluationError(f"Run is failed, interrupted or incomplete: {run_dir}")
    try:
        state = _read_json(run_dir / "run_status.json")
        if state.get("status") != "completed":
            raise FinalEvaluationError(f"Run is not completed: {run_dir} ({state.get('status')})")
        summary = _read_json(run_dir / "summary.json")
        metadata = _read_json(run_dir / "evaluation_metadata.json")
        outputs = state.get("outputs")
        if (not isinstance(outputs, list) or outputs != metadata.get("outputs")
                or not REQUIRED_OUTPUTS.issubset(outputs) or any(
                    not isinstance(name, str) or Path(name).name != name
                    or not (run_dir / name).is_file() for name in outputs)):
            raise FinalEvaluationError(f"Missing or invalid required run artifacts: {run_dir}")
        split = summary.get("split")
        if split not in SPLIT_LABELS or metadata.get("schema_version") != 2 or any(
                summary.get(k) is None or summary.get(k) != metadata.get(k)
                for k in ("split", "mode", "status", "origin", "counts", "held_out")):
            raise FinalEvaluationError(f"Summary and required metadata disagree: {run_dir}")
        if (summary["status"] != "completed" or summary["held_out"] != (split in HELD_OUT_SPLITS)
                or summary.get("split_label") != SPLIT_LABELS[split]
                or metadata.get("split_label") != SPLIT_LABELS[split]
                or summary["origin"] not in {"dataset", "synthetic", "imported"}):
            raise FinalEvaluationError(f"Invalid run status, origin or split: {run_dir}")
        if metadata.get("effective_config_sha256") != json_sha256({
                "config": metadata.get("evaluation_config"), "protocol": metadata.get("evaluation_protocol")}):
            raise FinalEvaluationError(f"Effective configuration hash mismatch: {run_dir}")
        predictions = run_dir / "predictions.csv"
        records = load_records(predictions, expected_split=split)
        failures = load_failures(run_dir / "failed_samples.csv", expected_split=split,
                                 successful_ids=(r["sample_id"] for r in records))
        inventory = _read_inventory(run_dir / "selected_samples.csv")
        config = (FinalEvaluationConfig.from_dict(metadata["evaluation_config"])
                  if summary["mode"] in V2_MODES else None)
        recomputed = compute_split_report(predictions, split=split, failures=failures,
                                          mode=summary["mode"], origin=summary["origin"],
                                          inventory=inventory, high_confidence=config.high_confidence if config else .9)
        attempts = None
        if config:
            from .final_v2_reporting import reconcile_evidence, v2_statistics

            hashes = metadata.get("artifact_sha256")
            if (not isinstance(hashes, dict) or set(hashes) != set(outputs) -
                    {"evaluation_metadata.json", "run_status.json"} or
                    any(sha256_file(run_dir / name) != digest for name, digest in hashes.items())):
                raise FinalEvaluationError(f"V2 output artifact hash mismatch: {run_dir}")
            attempts = reconcile_evidence(run_dir, inventory)
            metrics, _, _, _, _, _, groups, audit, intervals = v2_statistics(recomputed, attempts, config)
            recomputed["summary"]["metrics"].update(metrics)
            if any(summary["v2"].get(k) != v for k, v in (
                    ("wildlife_groups", groups), ("audit", audit), ("observation_bootstrap_95ci", intervals))):
                raise FinalEvaluationError(f"V2 summary differs from reconciled evidence: {run_dir}")
        counts = {**recomputed["summary"]["counts"], "selected": len(inventory)}
        if counts != summary["counts"] or not records:
            raise FinalEvaluationError(f"Run counts disagree with reconciled outcomes: {run_dir}")
        for key, value in recomputed["summary"]["metrics"].items():
            if summary["metrics"].get(key) != value:
                raise FinalEvaluationError(f"Metric {key} disagrees with reconciled outcomes: {run_dir}")
    except (OSError, KeyError, TypeError, csv.Error, json.JSONDecodeError) as exc:
        raise FinalEvaluationError(f"Missing or invalid run artifacts in {run_dir}: {exc}") from exc
    return {"dir": run_dir, "summary": summary, "per_class": recomputed["all_attempt_per_class"],
            "confusion": recomputed["confusion"], "metadata": metadata, "records": records,
            "inventory": inventory, "attempts": attempts}


def _formal_protocol(run):
    metadata, summary = run["metadata"], run["summary"]
    directory, split = run["dir"], summary["split"]
    if (metadata.get("formal_result") is not True or metadata.get("held_out_confirmed") is not True
            or metadata.get("image_access_authorized") is not True
            or metadata["origin"] != "dataset" or metadata.get("predictions_source") != "manifest"
            or metadata.get("population_provenance") != "verified_manifest_selection"):
        raise FinalEvaluationError(f"Formal comparison requires authorized dataset inference: {directory}")
    protocol = metadata.get("evaluation_protocol")
    validate_protocol(protocol)
    config = FinalEvaluationConfig.from_dict(metadata.get("evaluation_config"))
    expected, digest = canonical_population(split)
    v2 = protocol["mode"] in V2_MODES
    if not v2 and not any(sample.group for sample in run["inventory"]):
        expected = [replace(sample, group="") for sample in expected]
    if (len(run["inventory"]) != FORMAL_COUNTS[split] or set(run["inventory"]) != set(expected)):
        raise FinalEvaluationError(f"Incomplete or noncanonical formal sample population: {directory}")
    if (protocol["manifest_sha256"] != digest
            or protocol["class_mapping_sha256"] != sha256_file(MAPPING_PATH)
            or _meta(run, "dataset", "class_mapping") != load_class_mapping(MAPPING_PATH)):
        raise FinalEvaluationError(f"Formal result does not use the frozen manifest or mapping: {directory}")
    checks = (
        ("mode", summary["mode"], protocol["mode"]),
        ("architecture", _meta(run, "classifier", "architecture"), protocol["architecture"]),
        ("checkpoint hash", _meta(run, "classifier", "checkpoint_sha256"), protocol["checkpoint_sha256"]),
        ("manifest hash", _meta(run, "dataset", "manifest_sha256"), protocol["manifest_sha256"]),
        ("class mapping hash", _meta(run, "dataset", "class_mapping_sha256"), protocol["class_mapping_sha256"]),
        ("preprocessing", metadata.get("preprocessing"), protocol["preprocessing"]),
    )
    for name, actual, value in checks:
        if actual != value:
            raise FinalEvaluationError(f"Missing or inconsistent formal {name}: {directory}")
    expected_id = f"{config.run_id}-{split}" if v2 else config.run_id
    confidence = {"review_threshold": config.review_threshold, "high_confidence_cutoff": config.high_confidence}
    if ("review_threshold" not in metadata or config.frozen_protocol != protocol
            or config.final_model_selected is not True or config.mode != protocol["mode"]
            or config.checkpoint_sha256 != protocol["checkpoint_sha256"]
            or expected_id != metadata.get("run_id") or not config.run_id
            or any(metadata.get(k) != value for k, value in confidence.items())
            or not v2 and confidence != protocol["confidence_policy"]):
        raise FinalEvaluationError(f"Missing or inconsistent formal frozen configuration: {directory}")
    runtime = protocol["runtime"]
    if (runtime["device"] != config.device or runtime["seed"] != config.seed
            or protocol["bootstrap"]["resamples"] != config.bootstrap_resamples
            or protocol["bootstrap"]["seed"] != config.seed
            or not v2 and set(protocol["bootstrap"]) != {"resamples", "seed"}
            or (protocol["mode"] == "classifier" and
                (runtime["batch_size"], runtime["num_workers"]) != (config.batch_size, config.num_workers))
            or (protocol["mode"] == "pipeline" and
                (protocol["detector"]["detector_device"], protocol["detector"]["detector_threshold"])
                != (config.pipeline.detector_device, config.pipeline.detector_threshold))):
        raise FinalEvaluationError(f"Formal runtime or detector settings disagree with frozen configuration: {directory}")
    if "integrity_report.json" not in metadata["outputs"]:
        raise FinalEvaluationError(f"Missing formal image integrity report: {directory}")
    integrity = _read_json(directory / "integrity_report.json")
    if (integrity.get("status") != "verified" or integrity.get("failures") != []
            or integrity.get("split") != split or integrity.get("selected") != len(expected)
            or integrity.get("verified") != len(expected) or any(
                integrity.get(key) != protocol[key] for key in
                ("manifest_sha256", "class_mapping_sha256", "checkpoint_sha256"))):
        raise FinalEvaluationError(f"Missing or inconsistent formal integrity verification: {directory}")
    if v2:
        classifier = _meta(run, "classifier", "training_metadata")
        if (not classifier or any(classifier.get(k) != v for k, v in protocol["classifier"].items()
                                  if k != "candidate")
                or metadata.get("detector") != protocol["detector"] or run["attempts"] is None
                or protocol["metrics"]["high_confidence_cutoff"] != config.high_confidence
                or (runtime["batch_size"], runtime["num_workers"]) != (1, 0)):
            raise FinalEvaluationError(f"Invalid V2 formal provenance: {directory}")
    elif protocol["mode"] == "pipeline":
        detector = metadata.get("detector")
        if not isinstance(detector, dict) or {k: v for k, v in detector.items() if k != "model_bundle"} != protocol["detector"]:
            raise FinalEvaluationError(f"Missing or inconsistent formal detector identity or settings: {directory}")
        if ("pipeline_outcomes.csv" not in metadata["outputs"]
                or any(not r["has_top3_export"] or r["probs"] is not None for r in run["records"])):
            raise FinalEvaluationError(f"Missing or invalid limited-probability pipeline export: {directory}")
        with (directory / "pipeline_outcomes.csv").open(newline="", encoding="utf-8") as stream:
            outcomes = csv.DictReader(stream, strict=True)
            if not set(PIPELINE_FIELDS).issubset(outcomes.fieldnames or ()):
                raise FinalEvaluationError(f"Invalid pipeline outcomes export: {directory}")
            rows = list(outcomes)
        failures = load_failures(directory / "failed_samples.csv", expected_split=split)
        reconcile_pipeline(rows, run["records"], failures, split)
        if pipeline_summary(rows, load_species()) != summary.get("pipeline"):
            raise FinalEvaluationError(f"Pipeline outcomes and reported metrics disagree: {directory}")
    elif metadata.get("detector") is not None or any(
            r["probs"] is None or r["confidence"] != r["probs"][r["pred"]] for r in run["records"]):
        raise FinalEvaluationError(f"Invalid formal full-probability classifier export: {directory}")
    return protocol


def _meta(run, *keys):
    value = run["metadata"]
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def compare_runs(general_dir, dmv_dir, *, allow_different_models: bool = False,
                 bootstrap_resamples: int = 0, seed: int = 42, paired: bool = False) -> dict:
    """Compare independently reconciled runs. Deltas are second minus first."""
    a, b = load_run(general_dir), load_run(dmv_dir)
    if a["dir"] == b["dir"]:
        raise FinalEvaluationError("Compare two different evaluation directories")
    sa, sb = a["summary"], b["summary"]
    splits = (sa["split"], sb["split"])
    formal = bool(set(splits) & set(HELD_OUT_SPLITS))
    v2 = sa["mode"] in V2_MODES and sb["mode"] in V2_MODES
    if (sa["mode"] in V2_MODES or sb["mode"] in V2_MODES) and not v2:
        raise FinalEvaluationError("V2 comparison requires two V2 runs")
    if v2 and not paired and sa["mode"] != sb["mode"]:
        raise FinalEvaluationError("Different V2 modes require a matched standalone versus adaptive comparison")
    if paired:
        if not v2 or (sa["mode"], sb["mode"]) != tuple(V2_MODES) or splits[0] != splits[1]:
            raise FinalEvaluationError("Paired comparison requires standalone then adaptive on the same split")
        if {s.sample_id: s for s in a["inventory"]} != {s.sample_id: s for s in b["inventory"]}:
            raise FinalEvaluationError("Paired comparison requires identical labeled sample inventories")
    problems = []
    if formal or v2 and not paired:
        if formal and not paired and splits != HELD_OUT_SPLITS:
            raise FinalEvaluationError("Formal comparison requires General test first and DMV test second")
        protocols = (_formal_protocol(a), _formal_protocol(b)) if formal else (
            _meta(a, "evaluation_protocol"), _meta(b, "evaluation_protocol"))
        diff = _protocol_differences(*protocols, paired=paired)
        if diff:
            kind = "formal " if formal else ""
            raise FinalEvaluationError(f"Incompatible {kind}evaluation protocols: {', '.join(diff)}")
        # Formal intervals use the matching frozen reporting settings.
        if formal:
            bootstrap_resamples = protocols[0]["bootstrap"]["resamples"]
            seed = protocols[0]["bootstrap"]["seed"]
    elif not paired:
        if sa["mode"] != sb["mode"]:
            raise FinalEvaluationError("Cannot compare classifier results with pipeline results")
        pa, pb = (run["metadata"].get("evaluation_protocol") for run in (a, b))
        if pa != pb:
            problems.append("Evaluation provenance or scientific settings differ")
    if paired and not formal:
        differences = _protocol_differences(_meta(a, "evaluation_protocol"), _meta(b, "evaluation_protocol"),
                                            paired=True)
        if differences == ["source_sha256"] and allow_different_models:
            problems.append("Development evaluation source snapshots differ")
        elif differences:
            raise FinalEvaluationError("Paired V2 run protocols do not match shared scientific settings")
    if problems and not allow_different_models:
        raise FinalEvaluationError("Development results have different protocols. "
                                   "Use --allow-different-models for an experimental comparison.")
    metric_names = ["conditional_top1_accuracy", "conditional_top3_accuracy", "conditional_macro_f1",
                    "all_attempt_top1_recognition_accuracy", "all_attempt_top3_recognition_accuracy",
                    "all_attempt_macro_f1", "weighted_f1", "macro_precision", "macro_recall", "cross_entropy"]
    if v2:
        from .final_v2_reporting import V2_DENOMINATORS

        metric_names += list(V2_DENOMINATORS)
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

    species = load_species()

    def top_pairs(run):
        return {(r["true_class_id"], r["pred_class_id"])
                for r in confusion_pairs(run["confusion"], species)}

    ca, cb = top_pairs(a), top_pairs(b)
    ma, mb = a["confusion"], b["confusion"]
    confusions = []
    for i, j in sorted(ca | cb, key=lambda k: (-(ma[k[0]][k[1]] + mb[k[0]][k[1]]), k)):
        key = i, j
        confusions.append({
            "true_species": species[i], "predicted_species": species[j],
            "count_first": ma[i][j], "share_first": ma[i][j] / sum(ma[i]) if sum(ma[i]) else None,
            "count_second": mb[i][j], "share_second": mb[i][j] / sum(mb[i]) if sum(mb[i]) else None,
            "in_top_list": "both" if key in ca and key in cb else
                           ("first only" if key in ca else "second only"),
        })

    if v2:
        from .final_v2_reporting import cluster_intervals, observation_key

        shared = {observation_key(r) for r in a["attempts"]} & {observation_key(r) for r in b["attempts"]}
        if shared and not paired:
            difference_ci = None
            problems.append("Between-split intervals omitted because the splits share observation IDs")
        else:
            difference_ci = cluster_intervals(a["attempts"], bootstrap_resamples, seed, second=b["attempts"],
                                              paired=paired)
    else:
        difference_ci = (bootstrap_difference(a["records"], b["records"], bootstrap_resamples, seed)
                         if bootstrap_resamples else None)
    label_a, label_b = sa["split_label"], sb["split_label"]
    if paired:
        label_a, label_b = f"{label_a} standalone", f"{label_b} adaptive"
    elif label_a == label_b:  # e.g. two development fixtures: add the run IDs
        label_a = f"{label_a} ({_meta(a, 'run_id') or a['dir'].parent.name})"
        label_b = f"{label_b} ({_meta(b, 'run_id') or b['dir'].parent.name})"
    comparison = {
        "first": {"dir": str(a["dir"]), "split": sa["split"], "label": label_a},
        "second": {"dir": str(b["dir"]), "split": sb["split"], "label": label_b},
        "difference_convention": "second minus first",
        "pooled_headline": None,
        "pooled_headline_note": "Splits are reported separately and never pooled.",
        "development_fixture": not formal,
        "comparison_type": (("formal_matched_modes" if formal else "development_matched_modes") if paired else
                            "formal_general_vs_dmv" if formal else
                            "experimental_cross_protocol" if problems else "development_only"),
        "per_class_denominator": "all_attempted_images",
        "confusion_denominator": "successfully_predicted_images",
        "warnings": problems,
        "overall": overall,
        "difference_bootstrap_95ci": difference_ci,
        "per_class": per_class,
        "confusions": confusions,
    }
    if v2:
        comparison["wildlife_groups"] = _compare_groups(sa, sb)
        comparison["runtime_failure_stages"] = {
            "first": sa["v2"]["audit"]["error_stages"], "second": sb["v2"]["audit"]["error_stages"]}
    if paired:
        from .final_v2_reporting import recognition_pair

        first = {r["sample_id"]: recognition_pair(r) for r in a["attempts"]}
        second = {r["sample_id"]: recognition_pair(r) for r in b["attempts"]}
        transitions = Counter()
        for key, (true, pred) in first.items():
            _, adaptive = second[key]
            transitions[true == pred, true == adaptive] += 1
        comparison["paired_top1"] = {
            "correct_to_correct": transitions[True, True], "correct_to_miss": transitions[True, False],
            "miss_to_correct": transitions[False, True], "miss_to_miss": transitions[False, False],
        }
        comparison["observations"] = [
            f"Adaptive classified {transitions[False, True]} standalone misses correctly and missed "
            f"{transitions[True, False]} photos that standalone classified correctly."
        ]
    else:
        comparison["observations"] = observations(comparison)
    return as_jsonable(comparison)


def _protocol_differences(a, b, *, paired):
    if a is None or b is None or not paired:
        return [k for k in sorted((a or {}).keys() | (b or {}).keys()) if (a or {}).get(k) != (b or {}).get(k)]
    differing_by_design = {"mode", "production_config_sha256", "confidence_policy", "detector", "runtime"}
    differences = [k for k in sorted(a.keys() | b.keys()) if k not in differing_by_design and a.get(k) != b.get(k)]
    runtime_a, runtime_b = a["runtime"], b["runtime"]
    differences.extend(f"runtime.{k}" for k in sorted(runtime_a.keys() | runtime_b.keys())
                       if k != "onnxruntime_providers" and runtime_a.get(k) != runtime_b.get(k))
    return differences


def _compare_groups(first, second):
    groups_a, groups_b = ({r["group"]: r for r in s["v2"]["wildlife_groups"]} for s in (first, second))
    rows = []
    for group in sorted(groups_a.keys() | groups_b.keys()):
        a, b = groups_a.get(group, {}), groups_b.get(group, {})
        for key in sorted((a.keys() | b.keys()) - {"group"}):
            x, y = a.get(key), b.get(key)
            rows.append({"group": group, "metric": key, "first": x, "second": y,
                         "difference": None if x is None or y is None else y - x})
    return rows


def bootstrap_difference(first_records, second_records, resamples: int, seed: int) -> dict:
    """95% percentile intervals for (second − first) accuracy and macro F1, resampling each
    split's images independently."""
    rng = random.Random(seed)
    pa = [(r["true"], r["pred"]) for r in first_records]
    pb = [(r["true"], r["pred"]) for r in second_records]
    d_acc, d_f1 = [], []
    for _ in range(resamples):
        acc_a, f1_a = macro_f1_from_pairs([pa[rng.randrange(len(pa))] for _ in pa])
        acc_b, f1_b = macro_f1_from_pairs([pb[rng.randrange(len(pb))] for _ in pb])
        d_acc.append(acc_b - acc_a)
        d_f1.append(f1_b - f1_a)
    d_acc.sort()
    d_f1.sort()
    return {"resamples": resamples, "seed": seed, "level": 0.95, "unit": "image",
            "denominator": "conditional_successful_predictions",
            "top1_accuracy_difference": [_percentile(d_acc, 2.5), _percentile(d_acc, 97.5)],
            "macro_f1_difference": [_percentile(d_f1, 2.5), _percentile(d_f1, 97.5)]}


def observations(comparison: dict) -> list[str]:
    """Factual statements for the regional-generalization discussion (no interpretation)."""
    first, second = comparison["first"]["label"], comparison["second"]["label"]
    overall = {row["metric"]: row for row in comparison["overall"]}
    notes = []
    for name, label in (("conditional_top1_accuracy", "Conditional Top-1 accuracy"),
                        ("conditional_macro_f1", "Conditional macro F1"),
                        ("all_attempt_top1_recognition_accuracy", "All-attempt Top-1 recognition"),
                        ("all_attempt_macro_f1", "All-attempt macro F1")):
        row = overall[name]
        if row["difference"] is not None:
            unit = (f"{row['difference'] * 100:+.1f} percentage points" if "top1" in name
                    else f"{row['difference']:+.3f}")
            notes.append(f"{label}: {first} {row['first']:.4f}, {second} {row['second']:.4f} "
                         f"({unit}).")
    ci = comparison.get("difference_bootstrap_95ci")
    if ci and ci["denominator"] == "conditional_successful_predictions":
        lo, hi = ci["top1_accuracy_difference"]
        crosses = lo <= 0 <= hi
        notes.append(f"Bootstrap 95% interval for the conditional Top-1 difference: [{lo * 100:+.1f}, "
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
        notes.append(f"Confusions appearing in the Top-15 only for {second}: " + ", ".join(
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
    if "wildlife_groups" in comparison:
        name = "comparison_wildlife_groups.csv"
        write_csv(output_dir / name, ("group", "metric", "first", "second", "difference"),
                  comparison["wildlife_groups"])
        written.append(name)
    if "runtime_failure_stages" in comparison:
        name = "comparison_runtime_errors.csv"
        stage_counts = comparison["runtime_failure_stages"]
        first, second = ({r["stage"]: r for r in stage_counts[k]} for k in ("first", "second"))
        rows = []
        for stage in sorted(first.keys() | second.keys()):
            a, b = first.get(stage, {}), second.get(stage, {})
            rows.append({"stage": stage, **{f"{key}_first": a.get(key, 0) for key in ("images", "events")},
                         **{f"{key}_second": b.get(key, 0) for key in ("images", "events")}})
        write_csv(output_dir / name, ("stage", "images_first", "images_second", "events_first", "events_second"),
                  rows)
        written.append(name)
    if figures:
        from . import final_plots
        written += final_plots.comparison_figures(output_dir, comparison)
    return written


def format_comparison_markdown(comparison: dict) -> str:
    first, second = comparison["first"]["label"], comparison["second"]["label"]
    lines = [f"# {first} vs {second}", ""]
    if comparison["development_fixture"]:
        label = ("Experimental cross-model or cross-protocol comparison" if comparison["warnings"]
                 else "Development-only comparison")
        lines += [f"> {label}.", ""]
    lines += [f"Differences are {second} − {first}.", "",
              f"| Metric | {first} | {second} | Difference |", "|---|---:|---:|---:|"]
    for row in comparison["overall"]:
        fmt = (lambda v: "n/a" if v is None else (f"{v:,}" if isinstance(v, int) else f"{v:.4f}"))
        diff = row["difference"]
        diff_text = "n/a" if diff is None else (f"{diff:+,}" if isinstance(diff, int) else f"{diff:+.4f}")
        lines.append(f"| {row['metric']} | {fmt(row['first'])} | {fmt(row['second'])} | {diff_text} |")
    lines += ["", "## Observations", ""]
    lines += [f"- {note}" for note in comparison["observations"]]
    lines += [f"- {note}" for note in comparison["warnings"]]
    interval = comparison["difference_bootstrap_95ci"]
    if interval and interval["unit"] == "observation":
        lo_acc, hi_acc = interval["top1_accuracy_difference"]
        lo_f1, hi_f1 = interval["macro_f1_difference"]
        method = "paired" if interval["paired"] else "independent between splits"
        lines += ["", f"The {method} observation-cluster 95% interval for the raw all-attempt Top-1 "
                  f"difference is [{lo_acc * 100:+.2f}, {hi_acc * 100:+.2f}] percentage points. "
                  f"The macro F1 difference interval is [{lo_f1:+.4f}, {hi_f1:+.4f}]."]
    lines += ["", "## All-attempt per-species F1", "",
              f"| Species | Support ({first}) | Support ({second}) | F1 ({first}) | F1 ({second}) | Δ F1 |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in sorted(comparison["per_class"], key=lambda r: r["f1_difference"]):
        flag = " ⚠" if r["low_support"] else ""
        lines.append(f"| *{r['scientific_name']}*{flag} | {r['support_first']} | {r['support_second']} | "
                     f"{r['f1_first']:.3f} | {r['f1_second']:.3f} | {r['f1_difference']:+.3f} |")
    lines += ["", f"⚠ = fewer than {LOW_SUPPORT} images in a split.", ""]
    return "\n".join(lines)
