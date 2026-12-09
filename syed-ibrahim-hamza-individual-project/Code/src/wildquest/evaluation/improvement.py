"""Paired V2 comparisons using frozen labels and validated historical artifacts."""

import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import asdict

from wildquest.inference.adaptive import combine
from wildquest.inference.classifier import ClassificationResult, ProbabilityResult, SpeciesPrediction

from .cv_validation_reports import TIMING_COLUMNS, align, counts, failure_aware
from .pipeline_validation import sha256, validate_prediction

BASELINE = "outputs/baselines/efficientnet_b0_v1/best.pt"
MEGA = "outputs/detection/model-zoo-0.33.0.ciHmFu/MDV6-yolov10-e"
HISTORICAL = "outputs/cv_validation/full-val-gpu-v1"
FULL = "full_image"
LEGACY = "crop_t020_p000"
PADDED = "crop_t020_p015"
POLICIES = {
    "crop_fallback": (0, None),
    "full_first": (1, None),
    "fusion_025": (0.25, None),
    "fusion_050": (0.50, None),
    "fusion_075": (0.75, None),
    "margin_060_fusion_050": (0.50, 0.60),
}


def partition(row):
    observation = row["observation_uuid"] or row["photo_id"]
    digest = hashlib.sha256(f"wildquest-v2:42:{observation}".encode()).digest()
    return "development" if int.from_bytes(digest[:8], "big") % 2 == 0 else "comparison"


def from_record(record, species):
    if record["status"] != "success":
        if record["probabilities"] is not None:
            raise ValueError("Unavailable attempt contains probabilities")
        return None
    ranked = tuple(SpeciesPrediction(**item) for item in record["top3"])
    result = ProbabilityResult(ClassificationResult(ranked[0], ranked), tuple(record["probabilities"]))
    primary = validate_prediction(result, species).primary
    if (primary.class_id != record["pred_class_id"] or primary.confidence != record["confidence"]
            or primary.scientific_name != record["pred_scientific_name"]):
        raise ValueError("Stored prediction differs from operational ranking")
    return result


def historical_records(root, directory, rows, species):
    meta = json.loads((directory / "metadata.json").read_text())
    experiments = json.loads((directory / "experiment_config.json").read_text())["experiments"]
    ids = [r["photo_id"] for r in rows]
    if (meta["schema_version"] != 1 or meta["split"] != "val" or meta["status"] != "complete"
            or not meta["hashes_unchanged"] or meta["infrastructure_failures"]
            or meta["selection"]["photo_ids"] != ids or meta["experiments"] != experiments
            or "IMAGENET1K_V1" not in meta["preprocessing"] or "EXIF" not in meta["preprocessing"]):
        raise ValueError("Historical run is incompatible or incomplete")
    config = root / "Code/configs"
    mega = root / MEGA
    artifacts = {name: config / name for name in
                 ("dataset_manifest.csv", "dataset_manifest.sha256", "class_mapping.json")}
    artifacts.update(experiment_config=config / "cv_validation.json", checkpoint=root / BASELINE,
                     detector_manifest=mega / "manifest.toml", detector_onnx=mega / "1/model.onnx",
                     detector_labels=mega / "labels.txt")
    for key, path in artifacts.items():
        entry = meta["artifacts"][key]
        if path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
            raise ValueError(f"Historical artifact mismatch: {key}")
    if json.loads(artifacts["experiment_config"].read_text())["experiments"] != experiments:
        raise ValueError("Historical settings differ from the frozen configuration")
    with (directory / "selection.csv").open(newline="") as stream:
        if list(csv.DictReader(stream)) != rows:
            raise ValueError("Historical selection differs from frozen validation")
    records = {}
    for settings in experiments:
        key = settings["id"]
        with (directory / key / "attempts.jsonl").open() as stream:
            by_id = align(rows, map(json.loads, stream))
        provenance = ("configuration", "threshold", "padding", "run_id")
        expected = (key, settings["threshold"], settings["padding"], meta["run_id"])
        with (directory / key / "predictions.csv").open(newline="") as stream:
            reader = csv.DictReader(stream)
            fields = ["sample_id", "local_path", "true_class_id", "pred_class_id", "confidence"]
            fields += [f"prob_{i}" for i in range(len(species))]
            if reader.fieldnames != fields:
                raise ValueError(f"Unexpected prediction CSV schema: {key}")
            predictions = list(reader)
        used = 0
        for photo_id in ids:
            record = by_id[photo_id]
            if tuple(record[k] for k in provenance) != expected:
                raise ValueError(f"Incorrect attempt provenance: {photo_id}")
            result = from_record(record, species)
            label = record["true_class_id"]
            actual_top1 = bool(result and result.classification.primary.class_id == label)
            actual_top3 = bool(result and any(item.class_id == label for item in result.classification.top3))
            if (record["top1_correct"], record["top3_correct"]) != (actual_top1, actual_top3):
                raise ValueError(f"Historical correctness flags differ from ranked predictions: {photo_id}")
            if result is None:
                continue
            predicted = predictions[used]
            used += 1
            primary = result.classification.primary
            if (predicted["sample_id"] != photo_id or predicted["local_path"] != record["local_path"]
                    or int(predicted["true_class_id"]) != record["true_class_id"]
                    or int(predicted["pred_class_id"]) != primary.class_id
                    or float(predicted["confidence"]) != primary.confidence
                    or tuple(float(predicted[f"prob_{i}"]) for i in range(len(species))) != result.probabilities):
                raise ValueError(f"Probability CSV and attempts disagree: {key} {photo_id}")
        if used != len(predictions):
            raise ValueError(f"Unexpected successful prediction rows: {key}")
        records[key] = by_id
    return records


def valid_cached_detections(record, size):
    from wildquest.detection import Detection
    from wildquest.detection.crops import is_valid_pixel_box
    from .pipeline_validation import unit_number

    if tuple(record["oriented_size"]) != size:
        raise ValueError("Cached and decoded orientations differ")
    details = record["detections"]
    if len(details) != record["detection_count"]:
        raise ValueError("Cached detection count mismatch")
    detections, ids = [], set()
    for item in details:
        index, box, score = item["index"], tuple(item["box"]), item["confidence"]
        if (type(index) is not int or index < 0 or index in ids or not item["valid"]
                or not is_valid_pixel_box(box, size) or not unit_number(score)):
            raise ValueError("Invalid cached detection")
        detections.append((index, Detection("animal", score, box)))
        ids.add(index)
    return detections


def recognition_record(template, result, *, status="success", source=None):
    record = {**template, **dict.fromkeys(TIMING_COLUMNS), "status": status, "prediction_source": source,
              "pred_class_id": None, "pred_scientific_name": None, "confidence": None, "top3": None,
              "probabilities": None, "top1_correct": False, "top3_correct": False}
    if result:
        primary = result.classification.primary
        record.update(pred_class_id=primary.class_id, pred_scientific_name=primary.scientific_name,
                      confidence=primary.confidence, top3=[asdict(p) for p in result.classification.top3],
                      probabilities=result.probabilities, top1_correct=primary.class_id == record["true_class_id"],
                      top3_correct=any(p.class_id == record["true_class_id"] for p in result.classification.top3))
    return record


def policy_record(full, crop, species, name):
    image_result, crop_result = from_record(full, species), from_record(crop, species)
    alpha, min_margin = POLICIES[name]
    if name == "crop_fallback" and crop_result is None and crop["status"] != "no_detection":
        return crop
    # Production localizes multi-box photos per crop and retains a separate whole-image suggestion.
    # The image-level proxy scores the whole-image suggestion when there are multiple boxes.
    if name.startswith(("fusion_", "margin_")) and (crop["detection_count"] or 0) > 1:
        crop_result = None
    result, source = combine(image_result, crop_result, species, alpha, min_full_margin=min_margin)
    record = recognition_record(crop, result, status="success" if result else crop["status"], source=source)
    record["full_crop_disagreement"] = (
        image_result.classification.primary.class_id != crop_result.classification.primary.class_id
        if image_result and crop_result else None
    )
    return record


def summarize(records, classes=25):
    matrix = [[0] * classes for _ in range(classes)]
    missed = [0] * classes
    for r in records:
        label = r["true_class_id"]
        if r["status"] == "success":
            matrix[label][r["pred_class_id"]] += 1
        else:
            missed[label] += 1
    metrics, _ = failure_aware(matrix, missed)
    return {**counts(records), **metrics}


def breakdown(records, field):
    groups = defaultdict(list)
    for record in records:
        groups[record[field]].append(record)
    return {key: summarize(items) for key, items in sorted(groups.items())}
