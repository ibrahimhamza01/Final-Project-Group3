#!/usr/bin/env python3
"""Compare full validation evidence to the verified Stage 4 A10G exports."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Code/src"))

from wildquest.evaluation.final_reporting import load_run
from wildquest.evaluation.final_runner import FinalEvaluationError, checked_output_path, sha256_file, write_json
from wildquest.evaluation.live_v2 import select_image_evidence

REFERENCES = {
    "v2_standalone": ("standalone/full_image.jsonl",
                      "4303730e532c0035455b4d0585e76f3bcad7143d891fa8cd4f4d7ff0039fd54e",
                      (0.9300, 0.9704, 0.9299)),
    "v2_adaptive": ("adaptive/adaptive.jsonl",
                    "a6e4a7773b2839d231c2936e158198c9e10f505ef12520a57d56bdde3e258e33",
                    (0.9288, 0.9724, 0.9288, 0.9531, 0.9288, 0.8076)),
}
METRIC_NAMES = (
    "all_attempt_top1_recognition_accuracy", "all_attempt_top3_recognition_accuracy", "all_attempt_macro_f1",
    "accepted_accuracy", "acceptance_coverage", "localization_coverage",
)
RESPONSE_FIELDS = (
    "status", "localization_status", "oriented_size", "errors", "detector_calls", "classifier_calls",
    "accepted_detections",
)


def compare_validation(run_dir, mode, reference_root):
    run = load_run(run_dir)
    summary = run["summary"]
    if (summary["mode"], summary["split"], summary["origin"], summary["counts"]["attempted"]) != (
            mode, "val", "dataset", 2500):
        raise FinalEvaluationError("Expected a complete 2,500-image dataset-backed V2 validation run")
    reference, digest, expected = REFERENCES[mode]
    folder, filename = reference.split("/")
    path = reference_root / f"stage4-cuda-{folder}-20261208" / filename
    if sha256_file(path) != digest:
        raise FinalEvaluationError(f"Unexpected Stage 4 reference SHA-256: {path}")
    with path.open(encoding="utf-8") as stream:
        previous = {a["photo_id"]: a for a in map(json.loads, stream)}
    if len(previous) != 2500 or {a["photo_id"] for a in run["attempts"]} != previous.keys():
        raise FinalEvaluationError("Stage 4 and Stage 5A validation populations differ")

    mismatches = Counter()
    maximum_delta = 0.0
    compared_vectors = 0
    for attempt in run["attempts"]:
        old = previous[attempt["photo_id"]]
        if attempt["true_class_id"] != old["true_class_id"]:
            mismatches["true_label"] += 1
        selected = select_image_evidence(old)
        for key in RESPONSE_FIELDS:
            if attempt[key] != old[key]:
                mismatches[key] += 1
        expected_detections = [{"index": e["detection_index"], **e["detection"], "crop_box": e["crop_box"]}
                               for e in old["localized"]]
        if attempt["detections"] != expected_detections:
            mismatches["detection_geometry_or_scores"] += 1
        for key, first, second in (
                ("whole_image", [attempt["whole_image"]], [old["whole_image"]]),
                ("selected", [attempt["selected_evidence"]], [selected]),
                ("localized", attempt["localized"], old["localized"])):
            if len(first) != len(second):
                mismatches[f"{key}_count"] += 1
                continue
            for a, b in zip(first, second, strict=True):
                if a != b:
                    mismatches[f"{key}_evidence"] += 1
                if a and b:
                    scores_a = a["classification"]["probabilities"]
                    scores_b = b["classification"]["probabilities"]
                    delta = max(abs(x - y) for x, y in zip(scores_a, scores_b, strict=True))
                    compared_vectors += 1
                    maximum_delta = max(maximum_delta, delta)
    metrics = {key: summary["metrics"][key] for key in METRIC_NAMES[:len(expected)]}
    return {
        "mode": mode, "validation_images": len(previous), "reference_sha256": digest,
        "metrics": metrics, "approved_rounded_metrics": dict(zip(METRIC_NAMES, expected)),
        "metric_rounding_match": tuple(round(v, 4) for v in metrics.values()) == expected,
        "compared_probability_vectors_including_selected_copies": compared_vectors,
        "largest_absolute_probability_delta": maximum_delta, "evidence_mismatches": dict(mismatches),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--standalone", required=True, type=Path)
    parser.add_argument("--adaptive", required=True, type=Path)
    parser.add_argument("--reference-root", default=ROOT / "outputs/classifier_review", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        results = [compare_validation(directory, mode, args.reference_root)
                   for mode, directory in (("v2_standalone", args.standalone), ("v2_adaptive", args.adaptive))]
        output = checked_output_path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        write_json(output, results)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(results, indent=2))
    return int(any(r["evidence_mismatches"] or not r["metric_rounding_match"] for r in results))


if __name__ == "__main__":
    sys.exit(main())
