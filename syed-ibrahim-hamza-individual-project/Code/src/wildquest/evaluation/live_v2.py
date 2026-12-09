"""Audit and score the selected V2 backend against the historical validation replay."""

import csv
import json
from collections import Counter
from math import isclose
from statistics import mean

from .cv_validation_reports import configuration_report, distribution, dump, paired_counts, ratio, table
from .improvement import FULL, HISTORICAL, PADDED, historical_records, partition, policy_record, summarize
from .pipeline_validation import Experiment, padded_box


def select_image_evidence(response):
    """Select one record for image-label scoring before reading any annotation."""
    if response["accepted_detections"] == 1 and response["localized"]:
        return response["localized"][0]
    return response["whole_image"]


def score_response(row, attempt):
    response = attempt["response"]
    selected = select_image_evidence(response)
    ranking = selected["classification"] if selected else None
    primary = ranking["primary"] if ranking else None
    label = int(row["class_id"])
    return {
        "photo_id": row["photo_id"], "true_class_id": label, "local_path": row["local_path"],
        "scientific_name": row["scientific_name"], "group": row["group"], "partition": partition(row),
        "status": "success" if primary else "unavailable",
        "response_status": response["status"], "localization_status": response["localization_status"],
        "detection_count": response["accepted_detections"], "localized_count": len(response["localized"]),
        "selected_scope": selected["scope"] if selected else None,
        "prediction_source": selected["source"] if selected else None,
        "review_reasons": selected["review_reasons"] if selected else [],
        "accepted": bool(selected and not selected["review_reasons"]),
        "pred_class_id": primary["class_id"] if primary else None,
        "pred_scientific_name": primary["scientific_name"] if primary else None,
        "confidence": primary["confidence"] if primary else None,
        "raw_confidence": selected["raw_confidence"] if selected else None,
        "top3": ranking["top3"] if ranking else None,
        "probabilities": ranking["probabilities"] if ranking else None,
        "top1_correct": bool(primary and primary["class_id"] == label),
        "top3_correct": bool(ranking and any(p["class_id"] == label for p in ranking["top3"])),
    }


def gate(record):
    if record["accepted"] or record["status"] != "success":
        return record
    return {**record, "status": "abstained", "top1_correct": False, "top3_correct": False,
            **dict.fromkeys(("pred_class_id", "pred_scientific_name", "confidence", "top3", "probabilities"))}


def operating_point(records):
    accepted = [r for r in records if r["accepted"]]
    review = [r for r in records if not r["accepted"] and r["status"] == "success"]
    localized = sum(r["localized_count"] > 0 for r in records)
    total = len(records)
    return {
        "attempted": total,
        "available": len(accepted) + len(review),
        "unavailable": total - len(accepted) - len(review),
        "accepted": len(accepted),
        "review": len(review),
        "accepted_accuracy": ratio(sum(r["top1_correct"] for r in accepted), len(accepted)),
        "accepted_top3": ratio(sum(r["top3_correct"] for r in accepted), len(accepted)),
        "acceptance_coverage": ratio(len(accepted), total),
        "review_rate": ratio(len(review), total),
        "detection_coverage": ratio(sum(bool(r["detection_count"]) for r in records), total),
        "localization_coverage": ratio(localized, total),
        "high_confidence_errors_raw": sum(
            r["raw_confidence"] is not None and r["raw_confidence"] >= 0.90
            and not r["top1_correct"] for r in records
        ),
        "high_confidence_errors_returned": sum(
            r["confidence"] is not None and r["confidence"] >= 0.90
            and not r["top1_correct"] for r in records
        ),
    }


def audit_response(attempt, policy, species):
    """Compare actual evidence and geometry to the traced per-call model outputs."""
    response, trace = attempt["response"], attempt["trace"]
    detections = trace["detections"]
    raw = trace["classifications"]
    findings = []

    def check(condition, name):
        if not condition:
            findings.append(name)

    def check_evidence(evidence, scores, ranked_ids, source, disagreement=None, box=None):
        classification = evidence["classification"]
        temp = policy.get("temperature_by_source", {}).get(source)
        confidence = max(scores)
        scaled = scores
        if temp is not None:
            powered = [score ** (1 / temp) for score in scores]
            scaled = [score / sum(powered) for score in powered]
        check(evidence["source"] == source, "wrong_evidence_source")
        check(evidence["disagreement"] == disagreement, "wrong_disagreement_flag")
        check(evidence["calibration_temperature"] == temp, "wrong_temperature")
        check(isclose(evidence["raw_confidence"], confidence, abs_tol=1e-12), "wrong_raw_confidence")
        check(len(classification["probabilities"]) == len(species)
              and all(isclose(a, b, abs_tol=1e-12)
                      for a, b in zip(classification["probabilities"], scaled)), "probability_mismatch")
        top3 = classification["top3"]
        check([p["class_id"] for p in top3] == ranked_ids
              and classification["primary"] == top3[0], "rank_mismatch")
        check(all(p["scientific_name"] == species[p["class_id"]]
                  and isclose(p["confidence"], scaled[p["class_id"]], abs_tol=1e-12) for p in top3),
              "class_mapping_or_score_mismatch")
        margin = scaled[ranked_ids[0]] - scaled[ranked_ids[1]]
        reasons = []
        # Audit the inclusive thresholds against the validated, emitted scores.
        # The independent calibration calculation can round differently at a cutoff.
        returned_margin = top3[0]["confidence"] - top3[1]["confidence"]
        threshold = policy.get("confidence_by_source", {}).get(source, policy.get("confidence_threshold"))
        if threshold is not None and top3[0]["confidence"] < threshold:
            reasons.append("low_confidence")
        minimum_margin = policy.get("minimum_margin")
        if minimum_margin is not None and returned_margin < minimum_margin:
            reasons.append("small_class_margin")
        if box and min(box[2]-box[0], box[3]-box[1]) < policy.get("minimum_crop_side", 16):
            reasons.append("small_crop")
        check(isclose(classification["top1_top2_margin"], margin, abs_tol=1e-12), "margin_mismatch")
        check(tuple(evidence["review_reasons"]) == tuple(reasons) and
              evidence["identification_status"] == ("abstained" if reasons else "suggested"),
              "review_mismatch")

    whole = response["whole_image"]
    for item in [*response["localized"], *([whole] if whole else [])]:
        check(item["automatic_xp_eligible"] is False and item["verification_status"] == "pending_review",
              "verification_state_mismatch")
    if whole:
        check(whole["scope"] == "whole_image" and all(whole[key] is None for key in
              ("detection", "detection_id", "detection_index", "crop_box")), "whole_image_has_localization")
    if response["errors"]:
        # Keep failures in metrics. The nominal one-to-one call audit applies to completed requests.
        return findings
    check(response["detector_calls"] == 1 and detections is not None, "wrong_detector_call_count")
    check(detections is not None and response["accepted_detections"] == len(detections)
          == len(response["localized"]), "wrong_detection_count")
    check(len(raw) == 1 + len(detections or ()) == response["classifier_calls"],
          "wrong_classifier_call_count")
    if findings:
        return findings
    check(response["localization_status"] == ("detected" if detections else "no_qualifying_detection"),
          "wrong_localization_status")
    if not detections:
        status = "no_detection"
    elif all(item["review_reasons"] for item in response["localized"]):
        status = "abstained"
    else:
        status = "ok"
    check(response["status"] == status, "wrong_response_status")
    check(whole is not None, "missing_whole_image")
    if whole is None:
        return findings
    full = raw[0]
    full_ids = [p["class_id"] for p in full["classification"]["top3"]]
    check_evidence(whole, full["probabilities"], full_ids, "full_image")
    seen_indices = set()
    for detection, evidence, crop in zip(detections, response["localized"], raw[1:], strict=True):
        index = detection["index"]
        box = padded_box(detection["box"], response["oriented_size"], policy["padding"])
        check(index not in seen_indices and evidence["scope"] == "localized"
              and evidence["detection_id"] == f"animal-{index}" and evidence["detection_index"] == index
              and evidence["detection"] == {k: v for k, v in detection.items() if k != "index"},
              "wrong_detection_association")
        seen_indices.add(index)
        check(tuple(evidence["crop_box"]) == box, "wrong_padding")
        crop_ids = [p["class_id"] for p in crop["classification"]["top3"]]
        if len(detections) == 1:
            fused = [(a + b) / 2 for a, b in zip(full["probabilities"], crop["probabilities"], strict=True)]
            ids = sorted(range(len(fused)), key=lambda i: (-fused[i], i))[:3]
            check_evidence(evidence, fused, ids, "fusion", disagreement=full_ids[0] != crop_ids[0], box=box)
        else:
            check_evidence(evidence, crop["probabilities"], crop_ids, "crop", box=box)
    return findings


def delta(a, b):
    if a is None or b is None:
        return None
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def compare_attempt(attempt, live, reference, historical_full, historical_crop):
    response, trace = attempt["response"], attempt["trace"]
    detected = trace["detections"]
    cached_detections = historical_crop["detections"]
    logged = [(d["index"], tuple(d["box"])) for d in detected] if detected is not None else None
    cached = [(d["index"], tuple(d["box"])) for d in cached_detections]
    same_boxes = logged == cached
    classes = trace["classifications"]
    full = classes[0] if classes else None
    crop = classes[1] if detected and len(detected) == 1 and len(classes) == 2 else None
    full_delta = delta(full["probabilities"] if full else None, historical_full["probabilities"])
    crop_delta = delta(crop["probabilities"], historical_crop["probabilities"]) if crop and same_boxes else None
    chosen = select_image_evidence(response)
    # For this replay, the selected raw vector comes from the full call or the unscaled fusion.
    if chosen and chosen["source"] == "fusion":
        chosen_probs = chosen["classification"]["probabilities"]
    elif chosen and chosen["source"] == "full_image" and full:
        chosen_probs = full["probabilities"]
    else:
        chosen_probs = None
    live_ranked = [p["class_id"] for p in live["top3"] or ()]
    historical_ranked = [p["class_id"] for p in reference["top3"] or ()]
    return {
        "photo_id": live["photo_id"], "partition": live["partition"], "group": live["group"],
        "true_class_id": live["true_class_id"], "same_frozen_boxes_in_order": same_boxes,
        "same_detection_count": live["detection_count"] == historical_crop["detection_count"],
        "same_oriented_size": tuple(response["oriented_size"] or ()) == tuple(historical_crop["oriented_size"] or ()),
        "max_detector_score_delta": delta([d["confidence"] for d in detected],
                                         [d["confidence"] for d in cached_detections])
                                    if same_boxes and detected else None,
        "live_detection_count": live["detection_count"], "replay_detection_count": historical_crop["detection_count"],
        "live_source": live["prediction_source"], "replay_source": reference["prediction_source"],
        "live_top1": live["pred_class_id"], "replay_top1": reference["pred_class_id"],
        "live_top3": live_ranked, "replay_top3": historical_ranked,
        "full_probability_delta": full_delta, "single_crop_probability_delta": crop_delta,
        "selected_raw_probability_delta": delta(chosen_probs, reference["probabilities"]),
        "live_top1_correct": live["top1_correct"], "replay_top1_correct": reference["top1_correct"],
        "live_top3_correct": live["top3_correct"], "replay_top3_correct": reference["top3_correct"],
    }


def write_reports(root, output, rows, species, attempts, config):
    original = historical_records(root, root / HISTORICAL, rows, species)
    records, comparison, audit, replay = [], [], [], {}
    for row, attempt in zip(rows, attempts, strict=True):
        photo = row["photo_id"]
        if photo != attempt["photo_id"]:
            raise ValueError(f"Unexpected live validation photo {attempt['photo_id']!r}")
        live = score_response(row, attempt)
        full, crop = original[FULL][photo], original[PADDED][photo]
        reference = policy_record(full, crop, species, "fusion_050")
        replay[photo] = reference
        records.append(live)
        comparison.append(compare_attempt(attempt, live, reference, full, crop))
        findings = audit_response(attempt, config["policy"], species)
        if findings:
            audit.append({"photo_id": photo, "findings": findings})
    gated = [gate(r) for r in records]
    reports = {}
    for name, batch in (("raw", records), ("abstention_aware", gated)):
        path = output / name
        path.mkdir(exist_ok=True)
        reports[name] = configuration_report(path, species, Experiment(name, None, 0), batch)
    partitions = {"aggregate": records, **{
        key: [r for r in records if r["partition"] == key] for key in ("development", "comparison")
    }}
    subsets = []
    for name, batch in partitions.items():
        scores = {"raw": summarize(batch), "gated": summarize([gate(r) for r in batch])}
        subsets.append({"partition": name, **operating_point(batch), **{
            f"{scenario}_{key}": summary[field] for scenario, summary in scores.items()
            for key, field in (("top1", "end_to_end_top1"), ("top3", "end_to_end_top3"), ("macro_f1", "macro_f1"))
        }})
    table(output / "partitions.csv", subsets)
    class_stats = {}
    for class_id, name in enumerate(species):
        items = [r for r in records if r["true_class_id"] == class_id]
        class_stats[name] = {"scientific_name": name, "group": items[0]["group"], **operating_point(items),
                             "raw_top1": ratio(sum(r["top1_correct"] for r in items), len(items)),
                             "raw_top3": ratio(sum(r["top3_correct"] for r in items), len(items)),
                             "gated_top1": ratio(sum(gate(r)["top1_correct"] for r in items), len(items)),
                             "gated_top3": ratio(sum(gate(r)["top3_correct"] for r in items), len(items))}
    for kind in reports:
        with (output / kind / "end_to_end_per_class.csv").open(newline="") as stream:
            for stat in csv.DictReader(stream):
                entry = class_stats[stat["scientific_name"]]
                entry.update({f"{kind}_{k}": float(stat[k]) for k in ("precision", "recall", "f1")})
    table(output / "species.csv", list(class_stats.values()))
    groups = []
    for group in sorted({r["group"] for r in records}):
        items = [r for r in records if r["group"] == group]
        classes = [r for r in class_stats.values() if r["group"] == group]
        groups.append({"group": group, **operating_point(items),
                       **{f"{rate}_{k}": ratio(sum(r[f"{k}_correct"] for r in batch), len(items))
                          for rate, batch in (("raw", items), ("gated", [gate(r) for r in items]))
                          for k in ("top1", "top3")},
                       **{f"{kind}_macro_f1": mean(r[f"{kind}_f1"] for r in classes) for kind in reports}})
    table(output / "wildlife_groups.csv", groups)
    sources = []
    for part in ("development", "comparison"):
        for source in ("full_image", "fusion", "crop"):
            part_records = [r for r in records if r["partition"] == part and r["prediction_source"] == source]
            if part_records:
                sources.append({"partition": part, "source": source, **operating_point(part_records)})
    table(output / "selected_sources.csv", sources, ["partition", "source", *operating_point([])])
    table(output / "paired.csv", comparison)
    for name, batch in (("recognition", records), ("abstention_aware", gated)):
        with (output / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            for record in batch:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
    comparisons = {
        "replay": summarize(list(replay.values())),
        "paired": paired_counts(replay, {r["photo_id"]: r for r in records}),
        "top1_id_differences": sum(r["live_top1"] != r["replay_top1"] for r in comparison),
        "top3_order_differences": sum(r["live_top3"] != r["replay_top3"] for r in comparison),
        "top3_membership_differences": sum(set(r["live_top3"]) != set(r["replay_top3"]) for r in comparison),
        "detection_count_differences": sum(not r["same_detection_count"] for r in comparison),
        "box_differences": sum(not r["same_frozen_boxes_in_order"] for r in comparison),
        "orientation_differences": sum(not r["same_oriented_size"] for r in comparison),
        "route_differences": sum(r["live_source"] != r["replay_source"] for r in comparison),
    }
    for key in ("max_detector_score_delta", "full_probability_delta", "single_crop_probability_delta",
                "selected_raw_probability_delta"):
        values = [r[key] for r in comparison if r[key] is not None]
        comparisons[key] = {"largest": max(values, default=None), "nonzero": sum(v != 0 for v in values)}
    summary = {
        "partitions": subsets, "historical_comparison": comparisons,
        "latency_ms_including_file_integrity": distribution([a["elapsed_ms"] for a in attempts]),
        "statuses": Counter(r["response_status"] for r in records),
        "localization_statuses": Counter(r["localization_status"] for r in records),
        "routes_by_accepted_box_count": Counter(
            "unavailable" if r["detection_count"] is None else
            "zero" if not r["detection_count"] else "single" if r["detection_count"] == 1 else "multiple"
            for r in records
        ),
        "detector_calls": sum(a["response"]["detector_calls"] for a in attempts),
        "classifier_calls": sum(a["response"]["classifier_calls"] for a in attempts),
        "runtime_errors": sum(bool(a["response"]["errors"]) for a in attempts),
        "runtime_errors_by_stage": Counter(error["stage"] for attempt in attempts
                                           for error in attempt["response"]["errors"]),
        "selected_review_reasons": Counter(reason for r in records for reason in r["review_reasons"]),
        "localized_suggestions": sum(len(a["response"]["localized"]) for a in attempts),
        "localized_abstentions": sum(bool(item["review_reasons"]) for a in attempts
                                     for item in a["response"]["localized"]),
        "photos_with_non_abstained_localization": sum(
            any(not item["review_reasons"] for item in a["response"]["localized"]) for a in attempts
        ),
        "policy_audit_mismatches": audit,
    }
    dump(output / "summary.json", summary)
    return summary
