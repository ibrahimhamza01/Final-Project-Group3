"""Frozen train and validation inputs for Issue #32 experiments."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from torch.utils.data import Dataset

from wildquest.evaluation.improvement import partition
from wildquest.evaluation.pipeline_validation import (
    oriented_image, supervised_image_bytes, supervised_selection, verified_image_bytes,
)
from wildquest.inference.classifier import _species_from_mapping

MANIFEST_SHA256 = "077add77be30fd2766e3b955b04eec3b2c7dd5f737adba50cd7b8b1474e2d9e9"
MAPPING_SHA256 = "61af9ba52a7947a55139b8b0791577b35bb22e3319896a121f1396351cb0f42a"
SPLIT_COUNTS = {"train": 18750, "val": 2500, "test": 2500, "dmv_test": 1250}
PARTITION_COUNTS = {"development": 1284, "comparison": 1216}


def frozen_species(configs):
    mapping = configs / "class_mapping.json"
    contents = mapping.read_bytes()
    if hashlib.sha256(contents).hexdigest() != MAPPING_SHA256:
        raise ValueError("Frozen class mapping differs from the approved revision")
    return _species_from_mapping(json.loads(contents), str(mapping))


def load_frozen_splits(repo_root: Path, *, val_partition="development"):
    """Verify canonical metadata and select full populations before partitioning."""
    if val_partition not in (None, *PARTITION_COUNTS):
        raise ValueError(f"Invalid validation partition: {val_partition!r}")
    configs = repo_root / "Code/configs"
    species = frozen_species(configs)
    train, _, train_sha = supervised_selection(configs, "train")
    val, _, val_sha = supervised_selection(configs, "val")
    if train_sha != MANIFEST_SHA256 or val_sha != MANIFEST_SHA256:
        raise ValueError("Frozen manifest differs from the approved revision")

    counts = Counter(partition(row) for row in val)
    if counts != PARTITION_COUNTS:
        raise ValueError(f"Unexpected validation partition counts: {counts}")
    for rows, expected in ((train, 750), (val, 100)):
        if Counter(row["class_id"] for row in rows) != {str(i): expected for i in range(25)}:
            raise ValueError("Unexpected class populations in the frozen split")

    by_split = defaultdict(list)
    contents = (configs / "dataset_manifest.csv").read_bytes()
    if hashlib.sha256(contents).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Frozen manifest metadata changed during selection")
    for row in csv.DictReader(io.StringIO(contents.decode("utf-8"), newline="")):
        by_split[row["split"]].append(row)
    if {split: len(rows) for split, rows in by_split.items()} != SPLIT_COUNTS:
        raise ValueError("Unexpected frozen split populations")
    subsets = {**by_split, **{name: [r for r in val if partition(r) == name]
                             for name in PARTITION_COUNTS}}
    audit = {}
    pairs = [*combinations(SPLIT_COUNTS, 2), tuple(PARTITION_COUNTS)]
    for key in ("photo_id", "file_sha256", "observation_uuid"):
        values = {name: {r[key] for r in rows if r[key]} for name, rows in subsets.items()}
        audit[key] = {
            "missing": {name: sum(not r[key] for r in rows) for name, rows in subsets.items()},
            "duplicates": {name: sum(bool(r[key]) for r in rows) - len(values[name])
                           for name, rows in subsets.items()},
            "overlaps": {f"{a}/{b}": len(values[a] & values[b]) for a, b in pairs},
        }
        if any(audit[key]["overlaps"].values()):
            raise ValueError(f"Frozen split overlap on {key}: {audit[key]['overlaps']}")
    selected = val if val_partition is None else [r for r in val if partition(r) == val_partition]
    return train, selected, {
        "manifest_sha256": train_sha, "mapping_sha256": MAPPING_SHA256,
        "species": list(species), "train_count": len(train), "val_count": len(selected),
        "val_partition": val_partition or "all", "split_counts": dict(SPLIT_COUNTS),
        "partition_counts": dict(counts), "integrity": audit,
    }


def verify_population(root, train, val):
    """Fail at the first corrupt or missing input before reporting any result."""
    for row in train:
        supervised_image_bytes(root, row, "train")
    for row in val:
        verified_image_bytes(root, row)
    return {"train_bytes_verified": len(train), "val_bytes_verified": len(val)}


class WildQuestImageDataset(Dataset):
    """Decode the exact, hash-verified manifest bytes on every item access."""

    def __init__(self, repo_root, rows, transform, *, split="val"):
        if split not in {"train", "val"} or any(row.get("split") != split for row in rows):
            raise ValueError("Dataset rows must belong to the requested train or validation split")
        self.repo_root = Path(repo_root)
        self.rows = rows
        self.transform = transform
        self.split = split

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        class_id, photo, extension = row["class_id"], row["photo_id"], row["extension"]
        if (not re.fullmatch(r"0|[1-9]|1[0-9]|2[0-4]", class_id)
                or not re.fullmatch(r"[0-9]+", photo) or extension not in {"jpeg", "jpg", "png"}
                or row["local_path"] != f"data/raw/images/{self.split}/{int(class_id):02d}/{photo}.{extension}"):
            raise ValueError(f"Unsafe or unexpected frozen image path for photo {photo}")
        contents = (verified_image_bytes(self.repo_root, row) if self.split == "val"
                    else supervised_image_bytes(self.repo_root, row, "train"))
        return self.transform(oriented_image(contents)), int(row["class_id"])
