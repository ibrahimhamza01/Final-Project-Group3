#!/usr/bin/env python3
"""Score a checkpoint's full and cached padded views on frozen validation."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import torch

from predict_image_v2 import ROOT
from wildquest.classifier.dataset import LETTERBOX_PREPROCESSING
from wildquest.evaluation.cv_validation_reports import configuration_report, coverage, dump, paired_counts, table
from wildquest.evaluation.improvement import (
    FULL, HISTORICAL, PADDED, breakdown, historical_records, partition, policy_record,
    recognition_record, summarize, valid_cached_detections,
)
from wildquest.evaluation.pipeline_validation import (
    Experiment, error_text, oriented_image, primary_crop, sha256, validate_prediction, validation_selection,
    verified_image_bytes,
)
from wildquest.inference.classifier import EfficientNetClassifier


def evaluate(args, output):
    rows, species, manifest = validation_selection(ROOT / "Code/configs")
    history = historical_records(ROOT, ROOT / HISTORICAL, rows, species)
    device = args.device
    override = LETTERBOX_PREPROCESSING if args.letterbox else None
    checkpoint_hash = sha256(args.checkpoint)
    classifier = EfficientNetClassifier(args.checkpoint, device=device, preprocessing_override=override)
    start = perf_counter()
    views = {FULL: {}, PADDED: {}}
    if args.full_only:
        del views[PADDED]

    def pixels(row):
        image_id = row["photo_id"]
        try:
            source = oriented_image(verified_image_bytes(ROOT, row))
        except (OSError, ValueError) as exc:
            return image_id, None, None, error_text(exc)
        crop = None
        if not args.full_only:
            cached = valid_cached_detections(history[PADDED][image_id], source.size)
            _, primary, crop = primary_crop(source, cached, 0.15)
            current_crop = list(primary["crop_box"]) if primary else None
            historic_primary = history[PADDED][image_id]["primary"]
            if current_crop != (historic_primary["crop_box"] if historic_primary else None):
                raise ValueError(f"Cached primary crop mismatch: {image_id}")
        return image_id, source, crop, None

    with ThreadPoolExecutor(max_workers=2) as executor:
        for i in range(0, len(rows), args.batch_size):
            chunk = list(executor.map(pixels, rows[i:i + args.batch_size]))
            inputs = [(FULL, image_id, image) for image_id, image, _, _ in chunk if image is not None]
            inputs.extend((PADDED, image_id, crop) for image_id, _, crop, _ in chunk if crop is not None)
            predicted, model_error = {}, None
            try:
                results = classifier.predict_batch([image for _, _, image in inputs])
                for (view, image_id, _), result in zip(inputs, results, strict=True):
                    validate_prediction(result, species)
                    predicted[view, image_id] = result
            except (RuntimeError, TypeError, ValueError) as exc:
                model_error = error_text(exc)
            for view, records in views.items():
                for image_id, _, crop, input_error in chunk:
                    template = history[view][image_id]
                    result = predicted.get((view, image_id))
                    stage, error = None, None
                    if input_error:
                        status, stage, error = "input_failure", "input", input_error
                    elif view == PADDED and crop is None:
                        status = "no_detection"
                    elif result is None:
                        status, stage, error = "classifier_failure", "classifier", model_error
                    else:
                        status = "success"
                    record = recognition_record(template, result, status=status,
                                                source="full_image" if view == FULL else "crop")
                    records[image_id] = {**record, "error_stage": stage, "error": error}
    infrastructure_failures = sum(bool(r["error_stage"]) for records in views.values() for r in records.values())
    if PADDED in views:
        for name in ("crop_fallback", "fusion_050"):
            views[name] = {photo: policy_record(record, views[PADDED][photo], species, name)
                           for photo, record in views[FULL].items()}
    scores, groups, pairs = [], {}, {}
    for view, records in views.items():
        directory = output / view
        directory.mkdir()
        with (directory / "attempts.jsonl").open("x") as stream:
            for record in records.values():
                stream.write(json.dumps(record, allow_nan=False) + "\n")
        config = Experiment(view, None if view == FULL else 0.20, 0 if view == FULL else 0.15)
        configuration_report(directory, species, config, list(records.values()))
        for part in ("development", "comparison", "aggregate"):
            selection = [records[r["photo_id"]] for r in rows if part == "aggregate" or partition(r) == part]
            scores.append({"view": view, "partition": part, **summarize(selection),
                           "detection_coverage": coverage(selection)["coverage_all_attempted"] if view != FULL else None})
        groups[view] = breakdown(list(records.values()), "group")
        pairs[view] = paired_counts(views[FULL], records)
    table(output / "comparison.csv", scores)
    dump(output / "groups.json", groups)
    dump(output / "paired.json", pairs)
    if sha256(args.checkpoint) != checkpoint_hash or sha256(ROOT / "Code/configs/dataset_manifest.csv") != manifest:
        raise ValueError("Checkpoint or frozen manifest changed during scoring")
    dump(output / "metadata.json", {
        "status": "incomplete" if infrastructure_failures else "complete",
        "infrastructure_failures": infrastructure_failures, "checkpoint": str(args.checkpoint), "checkpoint_sha256": checkpoint_hash,
        "manifest_sha256": manifest, "historical_detection_run": HISTORICAL, "device": device,
        "batch_size_per_view": args.batch_size, "preprocessing": classifier.preprocessing,
        "elapsed_seconds": perf_counter() - start,
    })
    return int(bool(infrastructure_failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--full-only", action="store_true")
    parser.add_argument("--letterbox", action="store_true", help="Explicit experimental transform override")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    return evaluate(args, args.output)


if __name__ == "__main__":
    sys.exit(main())
