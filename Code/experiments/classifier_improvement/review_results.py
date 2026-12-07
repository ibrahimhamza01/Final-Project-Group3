#!/usr/bin/env python3
"""Score fixed WildQuest review results and freeze development-selected policies."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from review import BASELINES, CODE, RAW_POLICY, RECEIVED, ROOT, TRACE_DIR, compare_attempt, read_population, write_json
from experiments.classifier_improvement.evaluate import compute_ece
from experiments.classifier_improvement.model.dataset import load_frozen_splits
from wildquest.evaluation.improvement import partition
from wildquest.evaluation.live_v2 import select_image_evidence
from wildquest.inference.adaptive import temperature_probs

PROTOCOL = json.loads((Path(__file__).parent / "results/review_protocol.json").read_text())
SOURCE_NAMES = ("full_image", "crop", "fusion")
PARTS = ("development", "comparison", "all")
ADAPTIVE = ("original", *RECEIVED)
MODELS = (*BASELINES, *RECEIVED)


def probability_matrix(vectors):
    return np.array([p if p is not None else [np.nan] * 25 for p in vectors], dtype=float)


def calibration(probabilities, temperature):
    valid = np.isfinite(probabilities[:, 0])
    calibrated = probabilities.copy()
    scores = probabilities[valid]
    powers = (scores / scores.max(axis=1, keepdims=True)) ** (1 / temperature)
    calibrated[valid] = powers / powers.sum(axis=1, keepdims=True)
    return calibrated


def reliability(probs, labels):
    valid = np.isfinite(probs[:, 0])
    scores, truth = probs[valid], labels[valid]
    if not len(truth):
        return {"count": 0, "ece": None, "nll": None, "high_confidence_errors_090": 0, "bins": []}
    ece, bins = compute_ece(scores, truth)
    return {
        "count": len(truth), "ece": ece, "bins": bins,
        "nll": float(-np.log(np.maximum(scores[np.arange(len(truth)), truth], 1e-300)).mean()),
        "high_confidence_errors_090": int(((scores.max(axis=1) >= .9) & (scores.argmax(axis=1) != truth)).sum()),
    }


def fit(probs, labels):
    valid = np.isfinite(probs[:, 0])
    if not valid.any():
        raise ValueError("No development examples for source temperature fitting")
    scores, truth = probs[valid], labels[valid]
    choices = [(reliability(calibration(scores, temp), truth)["nll"], temp)
               for temp in np.round(np.arange(.50, 2.51, .05), 2).tolist()]
    return min(choices)[1]


def rank(scores):
    return np.argsort(-np.nan_to_num(scores, nan=-1), axis=1, kind="stable")[:, :3]


def recognition(probs, labels, groups, species):
    available = np.isfinite(probs[:, 0])
    rankings = rank(probs)
    prediction = np.where(available, rankings[:, 0], 25)
    top1 = prediction == labels
    top3 = available & (rankings == labels[:, None]).any(axis=1)
    confusion = np.zeros((25, 26), dtype=int)
    np.add.at(confusion, (labels, prediction), 1)
    diagonal = np.diag(confusion).astype(float)
    support = confusion.sum(axis=1)
    predicted = confusion[:, :25].sum(axis=0)
    precision = np.divide(diagonal, predicted, out=np.zeros(25), where=predicted > 0)
    recall = np.divide(diagonal, support, out=np.zeros(25), where=support > 0)
    f1 = np.divide(2 * diagonal, predicted + support, out=np.zeros(25), where=(predicted + support) > 0)

    def counts(mask):
        n = int(mask.sum())
        correct = int((top1 & mask).sum())
        missing = int((~available & mask).sum())
        return {"count": n, "top1": correct / n if n else None,
                "top3": int((top3 & mask).sum()) / n if n else None, "correct": correct,
                "incorrect": n - missing - correct, "missing": missing}

    return counts(np.ones(len(labels), dtype=bool)) | {
        "macro_f1": float(f1.mean()) if len(labels) else None,
        "weighted_f1": float(np.dot(f1, support) / len(labels)) if len(labels) else None,
        "confusion_matrix_missing_column_25": confusion.tolist(),
        "wildlife_groups": {group: counts(groups == group) for group in sorted(set(groups))},
        "per_class": {name: counts(labels == i) | {"precision": precision[i],
                      "recall": recall[i], "f1": f1[i]} for i, name in enumerate(species)},
    }


def raw_evidence(attempts, mode):
    entries = []
    for attempt in attempts:
        response = attempt["response"]
        evidence = response["whole_image"] if mode == "full_image" else select_image_evidence(response)
        entries.append(evidence)
    return entries


def vectors(evidence):
    return probability_matrix([e["classification"]["probabilities"] if e else None for e in evidence])


def sources(evidence):
    return np.array([e["source"] if e else "unavailable" for e in evidence])


def crop_diagnostic(attempts, *, raw=False):
    """Choose the highest detector confidence, independently of species labels."""
    selected = []
    for a in attempts:
        localized = a["response"]["localized"]
        if not localized:
            selected.append(None)
            continue
        evidence = min(localized, key=lambda e: (-e["detection"]["confidence"], e["detection_index"]))
        if raw:
            indices = [x["index"] for x in a["trace"]["detections"]]
            source = a["trace"]["classifications"][1 + indices.index(evidence["detection_index"])]
            selected.append({"classification": source, "source": "crop"} if source else None)
        else:
            selected.append(evidence)
    return selected


def apply_temperatures(probs, source, temperatures):
    scores = probs.copy()
    for name, temp in temperatures.items():
        idx = source == name
        if idx.any():
            scores[idx] = [temperature_probs(row.tolist(), temp) for row in probs[idx]]
    return scores


def confidence_margin(scores):
    ordered = np.take_along_axis(scores, rank(scores), axis=1)
    return ordered[:, 0], ordered[:, 0] - ordered[:, 1]


def operating_point(scores, labels, accepted):
    predicted = rank(scores)
    n = int(accepted.sum())
    correct = int(((predicted[:, 0] == labels) & accepted).sum())
    return {"accepted": n, "accepted_accuracy": correct / n if n else None, "coverage": n / len(labels),
            "abstention": 1 - n / len(labels), "accepted_errors": n - correct,
            "accepted_top3": int(((predicted == labels[:, None]).any(axis=1) & accepted).sum()) / n if n else None,
            "all_attempts_gated_top1": correct / len(labels)}


def apply_gate(scores, source, policy, eligible):
    confidence, margin = confidence_margin(scores)
    thresholds = np.array([policy.get("confidence_by_source", {}).get(
        name, policy.get("confidence_threshold", 0)) for name in source])
    return eligible & (confidence >= thresholds) & (margin >= policy.get("minimum_margin", 0))


def fit_gates(scores, labels, eligible):
    config = PROTOCOL["development_policy"]
    confidence, margin = confidence_margin(scores)
    correct = rank(scores)[:, 0] == labels
    options = []
    for minimum in config["margin_grid"]:
        idx = np.flatnonzero(eligible & (margin >= minimum))
        idx = idx[np.argsort(-confidence[idx], kind="stable")]
        ranks = np.flatnonzero(np.r_[confidence[idx[:-1]] != confidence[idx[1:]], True]) if len(idx) else []
        cumulative = np.cumsum(correct[idx])
        for i in ranks:
            n = int(i + 1)
            options.append((n / len(labels), float(cumulative[i] / n), minimum, float(confidence[idx[i]])))
    near = min(options, key=lambda p: (abs(p[0] - config["matched_coverage"]), -p[1], p[2], p[3]))
    eligible = [p for p in options if p[1] >= config["target_accepted_accuracy"]]
    target = min(eligible, key=lambda p: (-p[0], -p[1], p[2], p[3])) if eligible else None

    def gate(point):
        return {"confidence_threshold": point[3], "minimum_margin": point[2]} if point else {
            "confidence_threshold": 1.0, "minimum_margin": 1.0}

    return {"matched_coverage": gate(near), "target_95_accuracy": gate(target)}


def curve(scores, labels, eligible, minimum_margin):
    conf, margin = confidence_margin(scores)
    idx = np.flatnonzero(eligible & (margin >= minimum_margin))
    idx = idx[np.argsort(-conf[idx], kind="stable")]
    good = np.cumsum(rank(scores)[idx, 0] == labels[idx])
    if len(idx) == 0:
        return []
    edges = np.flatnonzero(np.r_[conf[idx[:-1]] != conf[idx[1:]], True])
    return [{"coverage": (i + 1) / len(labels), "accepted_accuracy": float(good[i] / (i + 1)),
             "confidence_threshold": conf[idx[i]]} for i in edges]


def paired(probs, baseline, labels, observations, species):
    available = np.isfinite(probs[:, 0])
    base_available = np.isfinite(baseline[:, 0])
    result = {}
    _, obs = np.unique(observations, return_inverse=True)
    counts = np.bincount(obs)
    for k in (1, 3):
        revised = available & (rank(probs)[:, :k] == labels[:, None]).any(axis=1)
        prior = base_available & (rank(baseline)[:, :k] == labels[:, None]).any(axis=1)
        gains, regressions = revised & ~prior, prior & ~revised
        changes = revised.astype(int) - prior.astype(int)
        totals = np.bincount(obs, weights=changes)
        rng = np.random.default_rng(32)
        intervals = []
        for _ in range(20):
            sample = rng.integers(len(counts), size=(100, len(counts)))
            intervals.extend(totals[sample].sum(axis=1) / counts[sample].sum(axis=1))
        result[f"top{k}"] = {
            "improved": int(gains.sum()), "regressed": int(regressions.sum()), "delta": float(changes.mean()),
            "observation_bootstrap_95_ci": np.quantile(intervals, [.025, .975]).tolist(),
            "by_class": {name: {"improved": int((gains & (labels == i)).sum()),
                                "regressed": int((regressions & (labels == i)).sum())}
                         for i, name in enumerate(species)},
        }
    return result


def candidate_data(attempts, mode):
    evidence = raw_evidence(attempts, mode)
    selected = vectors(evidence)
    src = sources(evidence)
    runtime = np.array([bool(a["response"]["errors"]) for a in attempts])
    sized = np.array([bool(e and "small_crop" not in e["review_reasons"]) for e in evidence])
    data = {"selected": selected, "source": src, "failure": runtime, "eligible": sized,
            "full_image": vectors(raw_evidence(attempts, "full_image"))}
    if mode == "adaptive":
        detections = np.array([a["response"]["accepted_detections"] if
                               a["response"]["accepted_detections"] is not None else -1 for a in attempts])
        data.update(detections=detections, localized=vectors(crop_diagnostic(attempts)),
                    crop=vectors(crop_diagnostic(attempts, raw=True)),
                    fusion=np.where((src == "fusion")[:, None], selected, np.nan))
    return data


def policy_for(data, dev, labels, adaptive):
    keys = SOURCE_NAMES if adaptive else ("full_image",)
    temperatures = {}
    for key in keys:
        eligible = dev & (data["detections"] == 1) if key == "crop" else dev
        temperatures[key] = fit(data[key][eligible], labels[eligible])
    calibrated = apply_temperatures(data["selected"], data["source"], temperatures)
    gates = fit_gates(calibrated[dev], labels[dev], data["eligible"][dev])
    geometry = RAW_POLICY if adaptive else {}
    return {name: geometry | {"temperature_by_source": temperatures} | gate for name, gate in gates.items()}


def score(data, policy, idx, labels, groups, species, *, detailed=True):
    actual, wildlife = labels[idx], groups[idx]
    raw = data["selected"][idx]
    source = data["source"][idx]
    eligible = data["eligible"][idx]
    results = {"recognition": recognition(raw, actual, wildlife, species),
               "runtime_failures": int(data["failure"][idx].sum())}
    scores = None
    results["policies"] = {}
    for name, rules in policy.items():
        scores = apply_temperatures(raw, source, rules["temperature_by_source"])
        accepted = apply_gate(scores, source, rules, eligible)
        results["policies"][name] = operating_point(scores, actual, accepted)
        if detailed:
            results["policies"][name]["gated_recognition"] = recognition(
                np.where(accepted[:, None], scores, np.nan), actual, wildlife, species)
    if "detections" in data:
        local = data["localized"][idx]
        valid = np.isfinite(local[:, 0])
        det = data["detections"][idx]
        results["localization_coverage"] = float(valid.mean())
        results["conditional_localized"] = recognition(local[valid], actual[valid], wildlife[valid], species)
        results["all_attempts_localized"] = recognition(local, actual, wildlife, species)
        results["by_detection_count"] = {}
        for label, mask in (("zero", det == 0), ("single", det == 1), ("multi", det > 1), ("error", det < 0)):
            results["by_detection_count"][label] = recognition(raw[mask], actual[mask], wildlife[mask], species)
            if mask.any():
                for name, rules in policy.items():
                    scaled = apply_temperatures(raw[mask], source[mask], rules["temperature_by_source"])
                    accepted = apply_gate(scaled, source[mask], rules, eligible[mask])
                    results["by_detection_count"][label][name] = operating_point(scaled, actual[mask], accepted)
    if detailed:
        results["source_recognition"] = {}
        source_keys = SOURCE_NAMES if "detections" in data else ("full_image",)
        for key in source_keys:
            values = data[key][idx]
            valid = np.isfinite(values[:, 0])
            results["source_recognition"][key] = recognition(values[valid], actual[valid], wildlife[valid], species)
            if key == "crop":
                single = valid & (data["detections"][idx] == 1)
                multi = valid & (data["detections"][idx] > 1)
                for label, mask in (("raw_single_crop", single), ("raw_multi_primary_crop", multi)):
                    results["source_recognition"][label] = recognition(values[mask], actual[mask],
                                                                         wildlife[mask], species)
        chosen = policy["target_95_accuracy"]
        temps = chosen["temperature_by_source"]
        scores = apply_temperatures(raw, source, temps)
        results["calibration"] = {"selected": {"raw": reliability(raw, actual),
                                               "calibrated": reliability(scores, actual)}}
        for key, temp in temps.items():
            original = data[key][idx]
            results["calibration"][key] = {"raw": reliability(original, actual),
                                          "calibrated": reliability(calibration(original, temp), actual)}
            if key == "crop":
                single = data["detections"][idx] == 1
                results["calibration"]["crop_single"] = {
                    "raw": reliability(original[single], actual[single]),
                    "calibrated": reliability(calibration(original[single], temp), actual[single]),
                }
        results["accuracy_coverage_curve"] = curve(scores, actual, eligible, chosen["minimum_margin"])
    return results


def historical_policy():
    previous = json.loads((CODE / "configs/inference_v2_efficientnet.json").read_text())["policy"]
    return {"published_v2": previous}


def select_mode(summary, benchmarks, base, adaptive):
    rules = PROTOCOL["model_selection"]
    baseline = summary[base]
    base_time = benchmarks[base]["latency"]["p95"]
    checks = {}
    for name in RECEIVED:
        scorecard, benchmark = summary[name], benchmarks[name]
        s, b = scorecard["recognition"], baseline["recognition"]
        conditions = {
            "top1_gain": s["top1"] - b["top1"] >= rules["minimum_top1_gain_pp"] / 100,
            "top3": s["top3"] >= b["top3"], "macro_f1": s["macro_f1"] >= b["macro_f1"],
            "no_errors": scorecard["runtime_failures"] == 0 and not any(a["errors"] for a in benchmark["attempts"]),
            "gpu_p95": benchmark["latency"]["p95"] <= rules["maximum_gpu_p95_ratio_to_incumbent"] * base_time,
            "gpu_process_memory": benchmark["gpu_process_mib_sampled_max"] is not None and
                                  benchmark["gpu_process_mib_sampled_max"] <= rules["maximum_gpu_process_memory_mib"],
            "classifier_memory": benchmark["torch_peak_allocated_bytes"] <=
                                 rules["maximum_classifier_torch_peak_mib"] * 1024**2,
        }
        if adaptive:
            at_coverage = "matched_coverage"
            conditions.update(
                matched_coverage_accuracy=scorecard["policies"][at_coverage]["accepted_accuracy"] >=
                baseline["policies"][at_coverage]["accepted_accuracy"],
                localization=scorecard["localization_coverage"] == baseline["localization_coverage"],
            )
        checks[name] = conditions
    eligible = [name for name, conditions in checks.items() if all(conditions.values())]
    if not eligible:
        return {"selection": base, "checks": checks}
    best_accuracy = max(summary[name]["recognition"]["top1"] for name in eligible)
    close = [name for name in eligible if best_accuracy - summary[name]["recognition"]["top1"] < .01]
    selected = min(close, key=lambda n: (benchmarks[n]["latency"]["p95"],
                                          benchmarks[n]["classifier"]["checkpoint_bytes"]))
    return {"selection": selected, "checks": checks}


def compare_reproduction(output_root, run, rows, attempts):
    author = ROOT / f"outputs/classifier_experiments/{run}"
    batch = output_root / "batch32" / run
    with (author / "predictions.csv").open() as stream:
        reported = list(csv.DictReader(stream))
    with (batch / "predictions.csv").open() as stream:
        actual = list(csv.DictReader(stream))
    expected = [(r["photo_id"], r["class_id"], partition(r)) for r in rows]
    for table in (reported, actual):
        if [(r["photo_id"], r["true_class_id"], r["partition"]) for r in table] != expected:
            raise ValueError(f"Standalone reproduction inventory differs for {run}")
    select_columns = [f"prob_{i}" for i in range(25)]
    author_probs, batch_probs = (np.array([[float(r[k]) for k in select_columns] for r in table])
                                 for table in (reported, actual))
    with np.load(batch / "vectors.npz") as exported:
        logits = exported["logits"].astype(float)
    exponent = np.exp(logits - logits.max(axis=1, keepdims=True))
    batch_raw = exponent / exponent.sum(axis=1, keepdims=True)
    single_raw = vectors(raw_evidence(attempts, "full_image"))
    metrics_author, metrics_batch = (json.loads((directory / "metrics.json").read_text()) for directory in (author, batch))
    result = {"matches_photo_id_label_partition": len(rows),
              "same_temperature": metrics_author["fitted_temperature_dev"] == metrics_batch["fitted_temperature_dev"],
              "authors_metrics": {}, "batch32_metrics": {}, "author_vs_batch32": {},
              "batch32_vs_single_image": {}}
    for part in ("development", "comparison", "all_validation"):
        idx = np.array([part == "all_validation" or partition(r) == part for r in rows])
        for metrics, key in ((metrics_author, "authors_metrics"), (metrics_batch, "batch32_metrics")):
            result[key][part] = {k: metrics[part][k] for k in ("top1", "top3", "macro_f1", "weighted_f1", "calibrated_ece")}
        for a, b, key in ((author_probs, batch_probs, "author_vs_batch32"),
                          (batch_raw, single_raw, "batch32_vs_single_image")):
            result[key][part] = {
                "top1_mismatches": int((rank(a[idx])[:, 0] != rank(b[idx])[:, 0]).sum()),
                "ranked_top3_mismatches": int((rank(a[idx]) != rank(b[idx])).any(axis=1).sum()),
                "max_elementwise_probability_delta": float(np.max(np.abs(a[idx] - b[idx]))),
                "mean_absolute_probability_delta": float(np.mean(np.abs(a[idx] - b[idx]))),
            }
    return result


def baseline_agreement(rows, actual):
    from review_policy_replay import replay
    from review import detector_cache
    from wildquest.inference.adaptive import AdaptivePolicy
    _, _, dataset = load_frozen_splits(ROOT, val_partition=None)
    cached = detector_cache(rows, dataset)
    policy = AdaptivePolicy(**historical_policy()["published_v2"])
    findings = []
    with (TRACE_DIR / "live_responses.jsonl").open() as stream:
        for row, original, reproduced in zip(rows, stream, actual, strict=True):
            historical = json.loads(original)
            adjusted = replay(reproduced, dataset["species"], policy, cached[row["photo_id"]])
            findings.append(compare_attempt(historical, adjusted))
    return {"count": len(findings),
            **{key: sum(d[key] for d in findings) for key, flag in findings[0].items()
               if isinstance(flag, bool)},
            "selected_max_probability_delta": max(d["selected_max_probability_delta"] for d in findings)}


def plots(output, reports, mode):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot([0, 1], [0, 1], "--", color="0.5")
    for model, by_partition in reports.items():
        comparison = by_partition["comparison"]
        bins = comparison["calibration"]["selected"]["calibrated"]["bins"]
        axes[0].plot([b["conf"] for b in bins if b["count"]],
                     [b["acc"] for b in bins if b["count"]], marker="o", label=model)
        points = comparison["accuracy_coverage_curve"]
        axes[1].plot([p["coverage"] for p in points], [p["accepted_accuracy"] for p in points], label=model)
    axes[0].set(xlabel="Average confidence", ylabel="Observed Top-1 accuracy", title="Calibrated reliability")
    axes[1].set(xlabel="Coverage", ylabel="Accepted Top-1 accuracy", title="Accuracy versus coverage")
    axes[1].axvline(.7932, color="0.5", linestyle="--")
    axes[1].axhline(.95, color="0.5", linestyle="--")
    axes[1].legend(fontsize=7)
    fig.suptitle(f"{mode} on comparison validation")
    fig.tight_layout()
    fig.savefig(output / f"{mode}_reliability_coverage.png", dpi=170)
    plt.close(fig)


def source_reliability_figures(run, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    output.mkdir(exist_ok=False)
    for mode, keys in (("full_image", ("selected",)),
                       ("adaptive", ("selected", "full_image", "crop_single", "fusion"))):
        reports = json.loads((run / "comparison" / f"{mode}_metrics.json").read_text())
        for model, parts in reports.items():
            fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 4), squeeze=False)
            for key, ax in zip(keys, axes[0], strict=True):
                ax.plot([0, 1], [0, 1], "--", color="0.6")
                for name, values in parts["comparison"]["calibration"][key].items():
                    bins = [b for b in values["bins"] if b["count"]]
                    ax.plot([b["conf"] for b in bins], [b["acc"] for b in bins], marker="o",
                            label=f"{name} (ECE {values['ece']:.3f})")
                ax.set(xlabel="Mean bin confidence", ylabel="Observed Top-1 accuracy",
                       title=key.replace("_", " "), xlim=(0, 1), ylim=(0, 1))
                ax.legend(fontsize=8)
            fig.suptitle(f"{model} · {mode} · comparison validation")
            fig.tight_layout()
            fig.savefig(output / f"{mode}_{model}_reliability.png", dpi=170)
            plt.close(fig)


def export_paired_predictions(run, rows):
    """Export the photo-level join used for paired improvements and regressions."""
    fields = ("mode", "model", "incumbent", "photo_id", "partition", "true_class_id",
              "output_source", "incumbent_source", "pred_class_id", "incumbent_pred_class_id",
              "ranked_top3", "incumbent_ranked_top3", "top1_delta", "top3_delta",
              "max_probability_delta", "runtime_failure")
    labels = np.array([int(row["class_id"]) for row in rows])
    attempts = {name: read_population(run / "population" / name / "responses.jsonl", rows) for name in MODELS}
    with (run / "comparison/paired_predictions.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        for mode, models, incumbent in (("full_image", MODELS, "c1"), ("adaptive", ADAPTIVE, "original")):
            baseline = candidate_data(attempts[incumbent], mode)
            for name in models:
                if name == incumbent:
                    continue
                candidate = candidate_data(attempts[name], mode)
                base_top3 = rank(baseline["selected"])
                new_top3 = rank(candidate["selected"])
                for i, row in enumerate(rows):
                    prior = base_top3[i].tolist() if np.isfinite(baseline["selected"][i, 0]) else []
                    revised = new_top3[i].tolist() if np.isfinite(candidate["selected"][i, 0]) else []
                    truth = labels[i]
                    delta = (float(np.max(np.abs(baseline["selected"][i] - candidate["selected"][i])))
                             if prior and revised else None)
                    writer.writerow({
                        "mode": mode, "model": name, "incumbent": incumbent, "photo_id": row["photo_id"],
                        "partition": partition(row), "true_class_id": truth, "output_source": candidate["source"][i],
                        "incumbent_source": baseline["source"][i], "ranked_top3": revised,
                        "incumbent_ranked_top3": prior, "max_probability_delta": delta,
                        "pred_class_id": revised[0] if revised else None, "incumbent_pred_class_id": prior[0] if prior else None,
                        "top1_delta": int(truth in revised[:1]) - int(truth in prior[:1]),
                        "top3_delta": int(truth in revised) - int(truth in prior),
                        "runtime_failure": bool(candidate["failure"][i]),
                    })


def verify_live_metrics(run, rows, dataset):
    """Score returned live responses without applying a second calibration."""
    attempts = read_population(run / "live/responses.jsonl", rows)
    part = np.array([partition(row) for row in rows])
    labels = np.array([int(row["class_id"]) for row in rows])
    groups = np.array([row["group"] for row in rows])
    species = dataset["species"]
    evidence = raw_evidence(attempts, "adaptive")
    scores = vectors(evidence)
    accepted = np.array([bool(e and not e["review_reasons"]) for e in evidence])
    all_responses = [a["response"] for a in attempts]
    localized = np.array([bool(r["localized"]) for r in all_responses])
    errors = np.array([bool(r["errors"]) for r in all_responses])
    for response in all_responses:
        for item in [response["whole_image"], *response["localized"]]:
            if item and (item["automatic_xp_eligible"] is not False or item["verification_status"] != "pending_review"):
                raise ValueError("Live inference violated the V2 verification contract")
    report = {}
    for name in PARTS:
        idx = np.ones(len(rows), dtype=bool) if name == "all" else part == name
        report[name] = {
            "recognition": recognition(scores[idx], labels[idx], groups[idx], species),
            "operating_point": operating_point(scores[idx], labels[idx], accepted[idx]),
            "runtime_failures": int(errors[idx].sum()), "localization_coverage": float(localized[idx].mean()),
        }
    write_json(run / "live" / "metrics.json", report)

    from review import detector_cache
    from review_policy_replay import replay
    from wildquest.inference.adaptive import AdaptivePolicy

    selected = json.loads((run / "development" / "frozen.json").read_text())["adaptive"]
    model = selected["selection"]
    params = selected["policies"][model]["target_95_accuracy"]
    policy = AdaptivePolicy(**params)
    cached_attempts = read_population(run / "population" / model / "responses.jsonl", rows)
    detections = detector_cache(rows, dataset)
    differences = []
    counters = {}
    for row, fresh, previous in zip(rows, attempts, cached_attempts, strict=True):
        expected = replay(previous, species, policy, detections[row["photo_id"]])
        comparison = compare_attempt(expected, fresh)
        comparison["raw_trace_exact"] = expected["trace"] == fresh["trace"]
        for key, value in comparison.items():
            if isinstance(value, bool):
                counters[key] = counters.get(key, 0) + int(value)
        if not (comparison["response_exact"] and comparison["raw_trace_exact"]):
            differences.append({"photo_id": row["photo_id"], **comparison})
    write_json(run / "live" / "persisted_agreement.json", {
        "photos": len(rows), "model": model, "policy": params, "counts": counters,
        "nonidentical": differences,
        "max_selected_probability_delta": max((d["selected_max_probability_delta"] for d in differences), default=0),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--phase", required=True, choices=("development", "comparison", "figures", "paired", "live"))
    args = parser.parse_args()
    output = args.run / args.phase
    if args.phase == "figures":
        source_reliability_figures(args.run, output)
        return
    _, rows, dataset = load_frozen_splits(ROOT, val_partition=None)
    if args.phase == "paired":
        export_paired_predictions(args.run, rows)
        return
    if args.phase == "live":
        verify_live_metrics(args.run, rows, dataset)
        return
    output.mkdir(exist_ok=False)
    species = dataset["species"]
    labels = np.array([int(r["class_id"]) for r in rows])
    groups = np.array([r["group"] for r in rows])
    obs = np.array([r["observation_uuid"] or r["photo_id"] for r in rows])
    partitions = np.array([partition(r) for r in rows])
    dev = partitions == "development"
    attempts = {name: read_population(args.run / "population" / name / "responses.jsonl", rows) for name in MODELS}
    results = {}
    development = args.phase == "development"
    frozen = None if development else json.loads((args.run / "development/frozen.json").read_text())
    for mode, models, baseline in (("full_image", MODELS, "c1"), ("adaptive", ADAPTIVE, "original")):
        matrices = {name: candidate_data(attempts[name], mode) for name in models}
        adaptive = mode == "adaptive"
        if development:
            policies = {name: policy_for(data, dev, labels, adaptive) for name, data in matrices.items()}
            dev_summary = {name: score(data, policies[name], dev, labels, groups, species, detailed=False)
                           for name, data in matrices.items()}
            benches = {name: json.loads((args.run / "gpu_bench" / mode / name / "benchmark.json").read_text())
                       for name in models}
            results[mode] = select_mode(dev_summary, benches, baseline, adaptive) | {"policies": policies}
            write_json(output / f"{mode}_metrics.json", dev_summary)
        else:
            reports = {}
            for name, data in matrices.items():
                policies = frozen[mode]["policies"][name]
                by_partition = {}
                for part in PARTS:
                    idx = (partitions == part) if part != "all" else np.ones(len(rows), dtype=bool)
                    by_partition[part] = score(data, policies, idx, labels, groups, species)
                    if adaptive and name == "original":
                        by_partition[part]["published_v2_policy"] = score(
                            data, historical_policy(), idx, labels, groups, species, detailed=False)["policies"]
                    by_partition[part]["paired_vs_incumbent"] = paired(
                        data["selected"][idx], matrices[baseline]["selected"][idx], labels[idx], obs[idx], species)
                reports[name] = by_partition
            write_json(output / f"{mode}_metrics.json", reports)
            plots(output, reports, mode)
    if development:
        write_json(output / "frozen.json", results)
    else:
        write_json(output / "adaptive_baseline_agreement.json", baseline_agreement(rows, attempts["original"]))
        write_json(output / "reproduction.json",
                   {run: compare_reproduction(args.run, run, rows, attempts[run]) for run in RECEIVED})


if __name__ == "__main__":
    main()
