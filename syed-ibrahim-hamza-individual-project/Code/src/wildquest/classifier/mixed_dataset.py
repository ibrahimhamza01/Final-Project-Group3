"""Choose a conservative alternate crop view of a frozen training photograph."""

import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from wildquest.detection.crops import is_valid_pixel_box
from wildquest.evaluation.pipeline_validation import (
    oriented_image, padded_box, primary_crop, sha256, supervised_image_bytes,
)
from .dataset import configured_transform


def config_digest(settings):
    return hashlib.sha256(json.dumps(settings, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def crop_inventory(source, detections, *, padding=0.15, minimum_confidence=0.45):
    """Require one accepted animal and a substantial box with usable detail."""
    details, primary, _ = primary_crop(source, detections, padding)
    if not details:
        reason = "no_detection"
    elif len(details) != 1:
        reason = "ambiguous_multiple_detections"
    elif primary is None:
        reason = "invalid_geometry"
    elif primary["confidence"] < minimum_confidence:
        reason = "low_detector_confidence"
    elif min(primary["width"], primary["height"]) < 64 or not 0.025 <= primary["relative_area"] <= 0.85:
        reason = "insufficient_crop_geometry"
    else:
        reason = None
    return primary, reason


def cache_path(directory, photo_id):
    return directory / "records" / f"{photo_id}.json"


def read_cache(directory, rows, manifest_hash):
    metadata = json.loads((directory / "cache.json").read_text())
    digest = config_digest(metadata["settings"])
    if metadata["digest"] != digest or metadata["settings"]["manifest_sha256"] != manifest_hash:
        raise ValueError("Incompatible training crop cache metadata")
    recorded = {r["photo_id"]: r for r in rows}
    eligible, fingerprints = {}, {}
    for path in sorted((directory / "records").glob("*.json")):
        row = recorded.get(path.stem)
        item = json.loads(path.read_text())
        if (row is None or row["split"] != "train" or item["split"] != "train" or item["photo_id"] != path.stem
                or item["class_id"] != int(row["class_id"]) or item["source_sha256"] != row["file_sha256"]
                or item["source_path"] != row["local_path"] or item["config_sha256"] != digest):
            raise ValueError(f"Stale or invalid training crop entry: {path}")
        fingerprints[path.stem] = sha256(path)
        if item["eligible"]:
            detail = item["primary"]
            box, size = tuple(detail["box"]), tuple(item["oriented_size"])
            expected = padded_box(box, size, metadata["settings"]["padding"])
            if not is_valid_pixel_box(box, size) or tuple(detail["crop_box"]) != expected:
                raise ValueError(f"Invalid training crop coordinates: {path}")
            eligible[path.stem] = (size, expected)
    return eligible, config_digest({"settings": digest, "records": fingerprints})


class FrozenViews(Dataset):
    """Use the same labeled population for both training candidates."""

    def __init__(self, root, rows, split, preprocessing, *, crops=None, fraction=0.5):
        if split not in {"train", "val"} or not rows or any(r["split"] != split for r in rows):
            raise ValueError("Expected a nonempty single-split training or validation population")
        if crops is not None and split != "train":
            raise ValueError("Crop training views may only be loaded for the training split")
        if not 0 <= fraction <= 1:
            raise ValueError("Crop fraction must be between 0 and 1")
        self.root, self.rows, self.split = Path(root), rows, split
        self.crops, self.fraction = crops or {}, fraction
        self.transform = configured_transform(split, preprocessing)
        self.crop_indices = set()

    def select_views(self, seed, epoch):
        generator = torch.Generator().manual_seed(seed + epoch)
        sample = torch.rand(len(self.rows), generator=generator).tolist()
        self.crop_indices = {i for i, row in enumerate(self.rows)
                             if sample[i] < self.fraction and row["photo_id"] in self.crops}
        return len(self.crop_indices)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        pixels = oriented_image(supervised_image_bytes(self.root, row, self.split))
        if index in self.crop_indices:
            size, box = self.crops[row["photo_id"]]
            if pixels.size != size:
                raise ValueError("Source orientation changed since crop preparation")
            pixels = pixels.crop(box)
        return self.transform(pixels), int(row["class_id"])
