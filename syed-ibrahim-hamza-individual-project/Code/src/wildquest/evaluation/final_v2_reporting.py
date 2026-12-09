"""V2 reporting extensions for production evidence, calibration and clustered uncertainty."""

import csv
import json
import math
import random
from bisect import bisect_right
from collections import Counter, defaultdict

from .final_runner import CLASS_COUNT, FinalEvaluationError
from .final_reporting import (
    PER_CLASS_FIELDS, _per_class_rows, _percentile, latency_summary, macro_f1_from_pairs,
)
from .final_v2 import CALIBRATION_BINS, prediction_outcome
from .live_v2 import select_image_evidence
from .metrics import confusion_metrics
from .reporting import write_csv

V2_DENOMINATORS = {
    "abstention_aware_top1": "accepted Top-1 hits / all attempted images",
    "abstention_aware_top3": "accepted Top-3 hits / all attempted images",
    "all_attempt_weighted_f1": "raw class F1 weighted by all-attempt class support",
    "abstention_aware_macro_f1": "mean over 25 species with abstentions and unavailable outcomes counted as false negatives",
    "abstention_aware_weighted_f1": "gated class F1 weighted by all-attempt class support",
    "acceptance_coverage": "selected evidence with no review reasons / all attempted images",
    "accepted_accuracy": "accepted Top-1 hits / accepted selected predictions",
    "accepted_top3_accuracy": "accepted Top-3 hits / accepted selected predictions",
    "localization_coverage": "images with at least one usable localized evidence record / all attempts (adaptive)",
    "detection_coverage": "images with at least one qualifying detector output / all attempts (adaptive)",
    "expected_calibration_error": "top-label gap weighted by bin frequency among available selected predictions",
    "negative_log_likelihood": "mean negative log true-class probability among available selected predictions",
    "runtime_failure_rate": "images with any stage error / all attempted images",
    "partial_failure_rate": "images with stage errors and at least one returned evidence record / all attempts",
    "unavailable_rate": "images with no selected evidence / all attempted images",
}


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def reconcile_evidence(run_dir, samples):
    """Join the lossless evidence to the inventory and require exact CSV projections."""
    path = run_dir / "evidence.jsonl"
    with path.open(encoding="utf-8") as stream:
        attempts = [json.loads(line) for line in stream]
    if len(attempts) != len(samples) or len({s.sample_id for s in samples}) != len(samples):
        raise FinalEvaluationError("Evidence must account for every unique selected sample")
    expected_predictions, expected_failures = [], []
    for sample, attempt in zip(samples, attempts, strict=True):
        selected = select_image_evidence(attempt)
        if (any(attempt[key] != getattr(sample, key) for key in
                ("sample_id", "photo_id", "split", "local_path", "true_class_id", "group", "observation_uuid"))
                or attempt["true_scientific_name"] != sample.scientific_name
                or not math.isfinite(attempt["latency_ms"]) or attempt["latency_ms"] < 0
                or attempt["selected_evidence"] != selected
                or attempt["accepted"] is not bool(selected and not selected["review_reasons"])
                or attempt["prediction_source"] != (selected["source"] if selected else None)):
            raise FinalEvaluationError(f"Evidence differs from inventory or selection: {sample.sample_id}")
        rows, failures = prediction_outcome(sample, attempt)
        expected_predictions.extend(rows)
        expected_failures.extend(failures)
    for filename, expected in (("predictions.csv", expected_predictions),
                               ("failed_samples.csv", expected_failures)):
        with (run_dir / filename).open(newline="", encoding="utf-8") as stream:
            actual = list(csv.DictReader(stream, strict=True))
        if actual != [{k: str(v) for k, v in row.items()} for row in expected]:
            raise FinalEvaluationError(f"{filename} does not reconcile with the V2 evidence export")
    return attempts


def calibration(records):
    """Fixed left-closed bins, with 1 included in the last bin."""
    bins = [[] for _ in range(CALIBRATION_BINS)]
    edges = [i / CALIBRATION_BINS for i in range(CALIBRATION_BINS + 1)]
    for record in records:
        index = min(bisect_right(edges, record["confidence"]) - 1, CALIBRATION_BINS - 1)
        bins[index].append(record)
    rows = []
    for index, group in enumerate(bins):
        rows.append({"lower": edges[index], "upper": edges[index + 1], "count": len(group),
                     "mean_confidence": ratio(math.fsum(r["confidence"] for r in group), len(group)),
                     "observed_accuracy": ratio(sum(r["correct"] for r in group), len(group))})
    ece = ratio(math.fsum(r["count"] * abs(r["observed_accuracy"] - r["mean_confidence"])
                          for r in rows if r["count"]), len(records))
    return rows, ece


def observation_key(attempt):
    return ("observation", attempt["observation_uuid"]) if attempt["observation_uuid"] else (
        "photo", attempt["sample_id"])


def recognition_pair(attempt):
    selected = attempt["selected_evidence"]
    return attempt["true_class_id"], selected["classification"]["primary"]["class_id"] if selected else None


def _cluster_pairs(attempts):
    clusters = defaultdict(list)
    for attempt in attempts:
        clusters[observation_key(attempt)].append(recognition_pair(attempt))
    return dict(sorted(clusters.items()))


def cluster_intervals(first, resamples, seed, *, second=None, paired=False):
    """Resample whole observations, with common draws for paired samples."""
    if not resamples:
        return None
    a = _cluster_pairs(first)
    b = _cluster_pairs(second) if second is not None else {}
    if paired and a.keys() != b.keys():
        raise FinalEvaluationError("Paired bootstrap requires matched observations")
    if not paired and a.keys() & b.keys():
        raise FinalEvaluationError("Independent cluster bootstrap requires disjoint observations")
    rng = random.Random(seed)
    accuracy, f1 = [], []
    aa, bb = list(a), list(b)
    for _ in range(resamples):
        draw = rng.choices(aa, k=len(aa))
        first_scores = macro_f1_from_pairs([pair for key in draw for pair in a[key]])
        if b:
            draw_b = draw if paired else rng.choices(bb, k=len(bb))
            other_scores = macro_f1_from_pairs([pair for key in draw_b for pair in b[key]])
            first_scores = [y - x for x, y in zip(first_scores, other_scores, strict=True)]
        accuracy.append(first_scores[0])
        f1.append(first_scores[1])
    accuracy.sort()
    f1.sort()
    suffix = "_difference" if second is not None else ""
    return {
        "resamples": resamples, "seed": seed, "level": 0.95, "unit": "observation",
        "denominator": "all_attempted_images", "paired": paired,
        "clusters_first": len(aa), "clusters_second": len(bb) if b else None,
        f"top1_accuracy{suffix}": [_percentile(accuracy, p) for p in (2.5, 97.5)],
        f"macro_f1{suffix}": [_percentile(f1, p) for p in (2.5, 97.5)],
    }


def _is_correct(attempt, k):
    selected = attempt["selected_evidence"]
    return bool(selected and any(p["class_id"] == attempt["true_class_id"]
                                 for p in selected["classification"]["top3"][:k]))


def operating_metrics(attempts, adaptive):
    accepted = [a for a in attempts if a["accepted"]]
    available = sum(a["selected_evidence"] is not None for a in attempts)
    partial = sum(bool(a["errors"] and (a["localized"] or a["whole_image"])) for a in attempts)
    errors = sum(bool(a["errors"]) for a in attempts)
    total = len(attempts)
    return {
        "available_predictions": available, "accepted_predictions": len(accepted),
        "abstained_predictions": available - len(accepted), "unavailable_predictions": total - available,
        "abstention_aware_top1": ratio(sum(_is_correct(a, 1) for a in accepted), total),
        "abstention_aware_top3": ratio(sum(_is_correct(a, 3) for a in accepted), total),
        "acceptance_coverage": ratio(len(accepted), total),
        "accepted_accuracy": ratio(sum(_is_correct(a, 1) for a in accepted), len(accepted)),
        "accepted_top3_accuracy": ratio(sum(_is_correct(a, 3) for a in accepted), len(accepted)),
        "localization_coverage": ratio(sum(bool(a["localized"]) for a in attempts), total) if adaptive else None,
        "detection_coverage": ratio(sum(bool(a["accepted_detections"]) for a in attempts), total) if adaptive else None,
        "runtime_failure_images": errors, "partial_failure_images": partial,
        "runtime_failure_rate": ratio(errors, total), "partial_failure_rate": ratio(partial, total),
        "unavailable_rate": ratio(total - available, total),
    }


def _gated_confusion(attempts, raw_confusion):
    matrix = [row.copy() for row in raw_confusion]
    missing = [0] * CLASS_COUNT
    abstained = [0] * CLASS_COUNT
    for attempt in attempts:
        true, pred = recognition_pair(attempt)
        if pred is None:
            missing[true] += 1
        elif not attempt["accepted"]:
            matrix[true][pred] -= 1
            abstained[true] += 1
    return matrix, missing, abstained


def v2_statistics(report, attempts, config):
    """Pure derived statistics, shared by report generation and comparison validation."""
    summary = report["summary"]
    adaptive = summary["mode"] == "v2_adaptive"
    if not adaptive and any(a["detector_calls"] or a["accepted_detections"] is not None or
                            a["detections"] or a["localized"] for a in attempts):
        raise FinalEvaluationError("Standalone V2 outcomes contain detector activity")
    metrics = operating_metrics(attempts, adaptive)
    bins, ece = calibration(report["records"])
    matrix, missing, abstained = _gated_confusion(attempts, report["confusion"])
    classification, classes = confusion_metrics(matrix, unavailable=[a + b for a, b in zip(missing, abstained)])
    total = len(attempts)
    metrics.update(expected_calibration_error=ece, negative_log_likelihood=summary["metrics"].get("cross_entropy"),
                   abstention_aware_macro_f1=classification["macro_f1"],
                   abstention_aware_weighted_f1=math.fsum(r["f1"] * r["support"] for r in classes) / total,
                   all_attempt_weighted_f1=math.fsum(r["f1"] * r["support"] for r in report["all_attempt_per_class"]) / total)
    grouped = defaultdict(list)
    taxonomy = defaultdict(set)
    for attempt in attempts:
        name = attempt["group"] or "unspecified"
        grouped[name].append(attempt)
        taxonomy[attempt["true_class_id"]].add(name)
    if any(len(names) != 1 for names in taxonomy.values()):
        raise FinalEvaluationError("A species has inconsistent wildlife groups")
    groups = []
    for group, items in sorted(grouped.items()):
        class_ids = sorted({a["true_class_id"] for a in items})
        groups.append({"group": group, "images": len(items), "species": len(class_ids),
                       "raw_top1": ratio(sum(_is_correct(a, 1) for a in items), len(items)),
                       "raw_top3": ratio(sum(_is_correct(a, 3) for a in items), len(items)),
                       "raw_macro_f1": math.fsum(report["all_attempt_per_class"][i]["f1"] for i in class_ids) / len(class_ids),
                       "abstention_aware_macro_f1": math.fsum(classes[i]["f1"] for i in class_ids) / len(class_ids),
                       **operating_metrics(items, adaptive)})
    stages = defaultdict(list)
    for attempt in attempts:
        for error in attempt["errors"]:
            stages[error["stage"]].append(attempt["sample_id"])
    stages = [{"stage": stage, "events": len(ids), "images": len(set(ids)),
               "image_rate": len(set(ids)) / total} for stage, ids in sorted(stages.items())]
    keys = Counter(map(observation_key, attempts))
    audit = {"error_stages": stages, "response_statuses": dict(Counter(a["status"] for a in attempts)),
             "selected_sources": dict(Counter(a["prediction_source"] or "unavailable" for a in attempts)),
             "selected_review_reasons": dict(Counter(reason for a in attempts if a["selected_evidence"]
                                                     for reason in a["selected_evidence"]["review_reasons"])),
             "detector_calls": sum(a["detector_calls"] for a in attempts),
             "classifier_calls": sum(a["classifier_calls"] for a in attempts),
             "observation_clusters": len(keys), "repeated_observation_clusters": sum(n > 1 for n in keys.values()),
             "missing_observation_ids": sum(not a["observation_uuid"] for a in attempts)}
    intervals = cluster_intervals(attempts, config.bootstrap_resamples, config.seed)
    return metrics, bins, matrix, missing, abstained, classes, groups, audit, intervals


def add_v2_report(run_dir, report, samples, config, *, figures=True):
    attempts = reconcile_evidence(run_dir, samples)
    metrics, bins, matrix, missing, abstained, classes, groups, audit, intervals = v2_statistics(
        report, attempts, config)
    summary = report["summary"]
    latencies = [{"latency_ms": a["latency_ms"]} for a in attempts]
    report["latency_records"] = latencies
    summary["latency_ms"] = {**latency_summary(latencies), "population": "all attempted images",
                             "source": "Decode through synchronized inference, including first request",
                             "first_request_ms": attempts[0]["latency_ms"]}
    if summary["mode"] == "v2_standalone":
        summary["standalone_request_latency_ms"] = summary["latency_ms"]
    summary["metrics"].update(metrics)
    summary["denominators"] = {**summary["denominators"], **V2_DENOMINATORS}
    summary["v2"] = {"audit": audit, "observation_bootstrap_95ci": intervals,
                     "wildlife_groups": groups, "calibration_bin_count": CALIBRATION_BINS}
    write_csv(run_dir / "reliability_bins.csv", bins[0], bins)
    write_csv(run_dir / "wildlife_groups.csv", groups[0], groups)
    write_csv(run_dir / "runtime_errors_by_stage.csv", ("stage", "events", "images", "image_rate"),
              audit["error_stages"])
    species = report["species"]
    rows = _per_class_rows(classes, matrix, species, [])
    for row, absent, rejected in zip(rows, missing, abstained, strict=True):
        row.update(unavailable_predictions=absent, abstained_predictions=rejected)
    write_csv(run_dir / "abstention_aware_per_class.csv",
              [*PER_CLASS_FIELDS, "unavailable_predictions", "abstained_predictions"], rows)
    labels = [f"{i:02d}:{name}" for i, name in enumerate(species)]
    with (run_dir / "abstention_aware_confusion_matrix.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true\\predicted", *labels, "unavailable_prediction", "abstained_prediction"])
        writer.writerows([label, *row, absent, rejected] for label, row, absent, rejected in
                         zip(labels, matrix, missing, abstained, strict=True))
    if figures:
        from . import final_plots

        final_plots.reliability_chart(run_dir / "reliability.png", bins, metrics["expected_calibration_error"],
                                      summary["split_label"])
        final_plots.per_class_chart(run_dir / "all_attempt_per_class.png", report["all_attempt_per_class"],
                                     f"{summary['split_label']}, all attempted images")
        final_plots.v2_failure_chart(run_dir / "runtime_failures.png", audit["error_stages"], summary["split_label"])
        final_plots.v2_confusion_chart(run_dir / "abstention_aware_confusion_matrix.png", matrix,
                                      species, [missing, abstained], summary["split_label"],
                                      ["Unavailable", "Abstained"])
        final_plots.v2_confusion_chart(run_dir / "all_attempt_confusion_matrix.png", report["confusion"],
                                      species, [missing], summary["split_label"], ["Unavailable"])
