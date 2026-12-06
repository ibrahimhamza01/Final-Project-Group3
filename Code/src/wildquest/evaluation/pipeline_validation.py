"""Validation-only selection, crop geometry, and per-image experiment execution."""

import csv
import hashlib
import io
import json
import os
import random
import re
import stat
from collections import defaultdict
from dataclasses import asdict, dataclass
from math import ceil, floor, fsum
from pathlib import Path
from time import perf_counter

from PIL import Image

from wildquest.detection import Detection, prepare_image
from wildquest.detection.crops import is_valid_pixel_box
from wildquest.inference.classifier import ProbabilityResult

from .predictions import PROBABILITY_SUM_TOLERANCE

VAL = Path("data/raw/images/val")
REQUIRED_FIELDS = {
    "split", "class_id", "scientific_name", "common_name", "group", "photo_id",
    "observation_uuid", "local_path", "extension", "file_sha256", "license",
    "observer_id", "photo_url", "source_snapshot",
}


@dataclass(frozen=True)
class Experiment:
    id: str
    threshold: float | None
    padding: float


def load_experiments(path, requested=()):
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or set(config) != {"experiments"}:
        raise ValueError("Configuration must contain only an experiments list")
    entries = config["experiments"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("Configure at least one experiment")
    experiments, settings = {}, set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"id", "threshold", "padding"}:
            raise ValueError("Each experiment needs id, threshold and padding")
        name, threshold, padding = entry["id"], entry["threshold"], entry["padding"]
        if (not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name)
                or name in {"audit", "examples", "figures"} or name in experiments):
            raise ValueError(f"Invalid, reserved or duplicate experiment ID: {name!r}")
        if threshold is not None and not unit_number(threshold):
            raise ValueError(f"{name}: threshold must be null or between 0 and 1")
        if not unit_number(padding) or (threshold is None and padding != 0):
            raise ValueError(f"{name}: padding must be between 0 and 1 and zero without a detector")
        if (threshold, padding) in settings:
            raise ValueError(f"{name}: duplicate experiment settings")
        settings.add((threshold, padding))
        experiments[name] = Experiment(name, threshold, padding)
    if len(set(requested)) != len(requested) or set(requested) - experiments.keys():
        raise ValueError(f"Unknown or duplicate experiment selection: {requested}")
    return [experiments[name] for name in requested] if requested else list(experiments.values())


def unit_number(value):
    return type(value) in (int, float) and 0 <= value <= 1


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validation_selection(config, count=None, seed=42):
    return supervised_selection(config, "val", count, seed)


def supervised_selection(config, split, count=None, seed=42):
    if split not in {"train", "val"}:
        raise ValueError("Only frozen training and validation splits are available")
    split_path = VAL.parent / split
    if count is not None and (type(count) is not int or count < 1):
        raise ValueError("Samples per class must be a positive integer")
    manifest = (config / "dataset_manifest.csv").read_bytes()
    digest = hashlib.sha256(manifest).hexdigest()
    checksum = (config / "dataset_manifest.sha256").read_text().split()
    if checksum != [digest, "dataset_manifest.csv"]:
        raise ValueError("Frozen dataset manifest checksum mismatch")
    mapping = json.loads((config / "class_mapping.json").read_text())
    ids = {str(i) for i in range(25)}
    if (not isinstance(mapping, dict) or set(mapping) != {"id_to_label", "label_to_id"}
            or not isinstance(mapping["id_to_label"], dict)
            or set(mapping["id_to_label"]) != ids):
        raise ValueError("Expected frozen class IDs 0–24 and their reverse mapping")
    species = tuple(mapping["id_to_label"][str(i)] for i in range(25))
    reverse = mapping["label_to_id"]
    if (any(not isinstance(name, str) or not name.strip() for name in species)
            or len(set(species)) != 25 or not isinstance(reverse, dict)
            or any(type(i) is not int for i in reverse.values())
            or reverse != {name: i for i, name in enumerate(species)}):
        raise ValueError("Invalid frozen scientific-name mapping")

    reader = csv.DictReader(io.StringIO(manifest.decode("utf-8"), newline=""))
    if not REQUIRED_FIELDS.issubset(reader.fieldnames or ()):
        raise ValueError("Manifest is missing validation metadata columns")
    classes, photos = defaultdict(list), set()
    taxonomy = {}
    for row in reader:
        if row["split"] != split:
            continue
        photo, extension = row["photo_id"], row["extension"]
        if row["class_id"] not in ids:
            raise ValueError(f"Invalid class ID for validation photo {photo}")
        class_id = int(row["class_id"])
        if (row["scientific_name"] != species[class_id] or not row["group"]
                or not row["common_name"]):
            raise ValueError(f"Manifest/class mapping mismatch for validation photo {photo}")
        labels = row["common_name"], row["group"]
        if taxonomy.setdefault(class_id, labels) != labels:
            raise ValueError(f"Inconsistent common name or wildlife group for class {class_id}")
        expected = split_path / f"{class_id:02d}" / f"{photo}.{extension}"
        if (not re.fullmatch(r"[0-9]+", photo or "") or extension not in {"jpeg", "jpg", "png"}
                or row["local_path"] != expected.as_posix()):
            raise ValueError(f"Unsafe or unexpected validation image path: {row['local_path']}")
        if photo in photos:
            raise ValueError(f"Duplicate validation photo ID: {photo}")
        if not re.fullmatch(r"[a-f0-9]{64}", row["file_sha256"] or ""):
            raise ValueError(f"Invalid image checksum for validation photo {photo}")
        photos.add(photo)
        classes[class_id].append(row)
    if not classes:
        raise ValueError("No frozen validation rows")

    rng, seen, selection = random.Random(seed), set(), []
    for class_id, rows in sorted(classes.items()):
        rows.sort(key=lambda row: row["photo_id"])
        if count is None:
            selection.extend(rows)
            continue
        if len(rows) < count:
            raise ValueError(f"Class {class_id} has fewer than {count} validation photos")
        rng.shuffle(rows)
        distinct, repeated = [], []
        for row in rows:
            observation = row["observation_uuid"] or row["photo_id"]
            if observation in seen:
                repeated.append(row)
            else:
                seen.add(observation)
                distinct.append(row)
                if len(distinct) == count:
                    break
        selection.extend(distinct + repeated[:count - len(distinct)])
    return selection, species, digest


def verified_image_bytes(root, row):
    """Open an exact validation entry without following aliases, then hash its bytes."""
    return supervised_image_bytes(root, row, "val")


def supervised_image_bytes(root, row, split):
    """Open a manifest-selected train/val source using no-follow descriptors."""
    if split not in {"train", "val"} or row.get("split", split) != split:
        raise ValueError("Invalid supervised image split")
    path = Path(row["local_path"])
    if path.is_absolute() or ".." in path.parts or path.parent.parent != VAL.parent / split:
        raise ValueError(f"Unsafe validation path: {path}")
    # Traverse from a trusted repo root. O_NOFOLLOW protects every component,
    # including if a path is replaced between selection and reading.
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(root, flags)
    try:
        for part in path.parts[:-1]:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        image_fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
        with os.fdopen(image_fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"Expected a regular validation image: {path}")
            contents = stream.read()
    finally:
        os.close(fd)
    if hashlib.sha256(contents).hexdigest() != row["file_sha256"]:
        raise ValueError(f"Image checksum mismatch: {path}")
    return contents


def oriented_image(contents):
    with Image.open(io.BytesIO(contents)) as image:
        source = prepare_image(image)
    if not source.width or not source.height:
        raise ValueError("Empty source image")
    return source


def padded_box(box, size, padding):
    left, top, right, bottom = box
    dx, dy = (right - left) * padding, (bottom - top) * padding
    return (max(0, floor(left - dx)), max(0, floor(top - dy)),
            min(size[0], ceil(right + dx)), min(size[1], ceil(bottom + dy)))


def primary_crop(source, detections, padding):
    """Record all accepted boxes and extract the first usable crop in ranked order."""
    details = []
    for index, detection in detections:
        box = detection.box
        valid = is_valid_pixel_box(box, source.size)
        width, height = (box[2] - box[0], box[3] - box[1]) if valid else (None, None)
        integer_box = isinstance(box, tuple) and all(type(value) is int for value in box)
        details.append({
            "index": index, "confidence": detection.confidence, "box": box if integer_box else repr(box),
            "width": width, "height": height,
            "relative_area": width * height / (source.width * source.height) if valid else None,
            "crop_box": padded_box(box, source.size, padding) if valid else None,
            "valid": valid, "selected": False,
            "crop_error": None if valid else "Invalid half-open oriented pixel box",
            **({"prompt": detection.prompt} if hasattr(detection, "prompt") else {}),
        })
    ranked = sorted((item for item in details if item["valid"]),
                    key=lambda item: (-item["confidence"], item["box"], item["index"]))
    for item in ranked:
        try:
            # Source is already oriented RGB and bounds were checked above.
            crop = source.crop(item["crop_box"])
            if not crop.width or not crop.height:
                raise ValueError("Empty crop")
        except Exception as exc:
            item.update(valid=False, crop_error=f"{type(exc).__name__}: {exc}")
            continue
        item["selected"] = True
        return details, item, crop
    return details, None, None


def validate_prediction(result, species):
    if not isinstance(result, ProbabilityResult):
        raise ValueError("Expected a ProbabilityResult from the classifier")
    probabilities = result.probabilities
    classification = result.classification
    if (len(probabilities) != len(species) or not all(map(unit_number, probabilities))
            or abs(fsum(probabilities) - 1) > float(PROBABILITY_SUM_TOLERANCE)):
        raise ValueError("Invalid classifier probability vector")
    ranked = classification.top3
    if (len(ranked) != 3 or classification.primary != ranked[0]
            or len({item.class_id for item in ranked}) != 3):
        raise ValueError("Invalid classifier Top-3")
    for item, score in zip(ranked, sorted(probabilities, reverse=True)[:3]):
        i = item.class_id
        if (type(i) is not int or not 0 <= i < len(species)
                or item.scientific_name != species[i] or item.confidence != score
                or probabilities[i] != score):
            raise ValueError("Classifier ranking differs from the probability vector or mapping")
    return classification


def error_text(exc):
    return f"{type(exc).__name__}: {exc}"


def attempt_photo(root, row, experiments, species, classifier, detectors, run_id, sync=lambda: None):
    """Decode once, call each distinct threshold, and account for every configuration."""
    image_error, source, prepare_ms = None, None, None
    try:
        contents = verified_image_bytes(root, row)
    except (OSError, ValueError) as exc:
        image_error = ("integrity", error_text(exc))
    else:
        prepare_start = perf_counter()
        try:
            source = oriented_image(contents)
        except Exception as exc:
            image_error = ("input", error_text(exc))
        prepare_ms = (perf_counter() - prepare_start) * 1000

    cached = {}
    for experiment in experiments:
        threshold = experiment.threshold
        record = {
            "run_id": run_id, "configuration": experiment.id, "photo_id": row["photo_id"],
            "local_path": row["local_path"], "true_class_id": int(row["class_id"]),
            "scientific_name": row["scientific_name"], "group": row["group"],
            "oriented_size": source.size if source else None,
            "threshold": threshold, "padding": experiment.padding,
            "status": "success", "error_stage": None, "error": None,
            "detection_count": None, "detections": [], "primary": None,
            "pred_class_id": None, "pred_scientific_name": None, "confidence": None,
            "top3": None, "probabilities": None, "top1_correct": False, "top3_correct": False,
            "detector_reused": False, "prepare_ms": prepare_ms, "detector_ms": None,
            "crop_ms": None, "classifier_ms": None, "component_total_ms": None,
            "standalone_e2e_ms": None,
        }

        if image_error:
            stage, message = image_error
            record.update(status=f"{stage}_failure", error_stage=stage, error=message)
            yield record
            continue

        crop = source
        if threshold is not None:
            record["detector_reused"] = threshold in cached
            if threshold not in cached:
                start = perf_counter()
                detections, error = None, None
                try:
                    detections = detectors[threshold].detect_indexed(source)
                    if not isinstance(detections, list) or any(
                        type(index) is not int or index < 0 or not isinstance(item, Detection)
                        or item.category != "animal" or not unit_number(item.confidence)
                        for index, item in detections
                    ):
                        raise ValueError("Detector returned invalid accepted detections")
                except Exception as exc:
                    error = error_text(exc)
                cached[threshold] = detections, error, (perf_counter() - start) * 1000
            detections, error, record["detector_ms"] = cached[threshold]
            if error:
                record.update(status="detector_failure", error_stage="detector", error=error)
            else:
                record["detection_count"] = len(detections)
                if not detections:
                    record["status"] = "no_detection"
                else:
                    start = perf_counter()
                    record["detections"], record["primary"], crop = primary_crop(
                        source, detections, experiment.padding
                    )
                    record["crop_ms"] = (perf_counter() - start) * 1000
                    if crop is None:
                        record.update(status="invalid_crop", error_stage="crop",
                                      error="No accepted box yielded a usable crop")
        if record["status"] == "success":
            start = perf_counter()
            try:
                sync()
                start = perf_counter()
                result = classifier.predict_probabilities(crop)
                sync()
                classification = validate_prediction(result, species)
            except Exception as exc:
                record.update(status="classifier_failure", error_stage="classifier",
                              error=error_text(exc))
            finally:
                record["classifier_ms"] = (perf_counter() - start) * 1000
            if record["status"] == "success":
                primary = classification.primary
                record.update(
                    pred_class_id=primary.class_id, pred_scientific_name=primary.scientific_name,
                    confidence=primary.confidence, top3=[asdict(item) for item in classification.top3],
                    probabilities=result.probabilities, top1_correct=primary.class_id == record["true_class_id"],
                    top3_correct=any(item.class_id == record["true_class_id"] for item in classification.top3),
                )
        record["component_total_ms"] = sum(record[key] or 0 for key in
                                           ("prepare_ms", "detector_ms", "crop_ms", "classifier_ms"))
        if len(experiments) == 1:
            record["standalone_e2e_ms"] = (perf_counter() - prepare_start) * 1000
        yield record
