"""Frozen train/validation dataset loader for Issue #32 experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from torch.utils.data import Dataset

from wildquest.detection.crops import prepare_image
from wildquest.evaluation.improvement import partition
from wildquest.evaluation.pipeline_validation import sha256, supervised_selection


def load_frozen_splits(
    repo_root: Path,
    *,
    val_partition: str | None = "development",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Load frozen train and val rows without touching held-out test splits."""
    configs_dir = repo_root / "Code" / "configs"
    train_rows, _, manifest_sha = supervised_selection(configs_dir, "train")
    val_rows, _, _ = supervised_selection(configs_dir, "val")

    train_ids = {r["photo_id"] for r in train_rows}
    val_ids = {r["photo_id"] for r in val_rows}
    if train_ids & val_ids:
        raise ValueError("Frozen train and validation photo IDs overlap")

    train_shas = {r["file_sha256"] for r in train_rows}
    val_shas = {r["file_sha256"] for r in val_rows}
    if train_shas & val_shas:
        raise ValueError("Frozen train and validation image SHA-256 checksums overlap")

    train_obs = {r["observation_uuid"] for r in train_rows if r.get("observation_uuid")}
    val_obs = {r["observation_uuid"] for r in val_rows if r.get("observation_uuid")}
    if train_obs & val_obs:
        raise ValueError("Frozen train and validation observation UUIDs overlap")

    if val_partition is not None:
        if val_partition not in {"development", "comparison"}:
            raise ValueError(f"Invalid val_partition: {val_partition!r}")
        val_rows = [r for r in val_rows if partition(r) == val_partition]

    mapping_path = configs_dir / "class_mapping.json"
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    meta = {
        "manifest_sha256": manifest_sha,
        "mapping_sha256": sha256(mapping_path),
        "species": [mapping["id_to_label"][str(i)] for i in range(25)],
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "val_partition": val_partition or "all",
    }
    return train_rows, val_rows, meta


class WildQuestImageDataset(Dataset):
    """EXIF-oriented RGB dataset backed by frozen manifest rows."""

    def __init__(
        self,
        repo_root: Path,
        rows: list[dict[str, Any]],
        transform: Callable[[Any], Any],
    ) -> None:
        self.repo_root = Path(repo_root)
        self.rows = rows
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[Any, int]:
        row = self.rows[index]
        image_path = self.repo_root / row["local_path"]
        image = prepare_image(image_path)
        tensor = self.transform(image)
        return tensor, int(row["class_id"])
