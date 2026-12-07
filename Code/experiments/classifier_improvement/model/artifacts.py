"""Bind experimental checkpoints to a verified dataset and inference recipe."""

from __future__ import annotations

import hashlib
import json
import pickle
import re
from pathlib import Path

import torch

from .dataset import MANIFEST_SHA256, MAPPING_SHA256
from .transforms import eval_resize_size

RECEIVED = {
    "efficientnet_b0_224_recipe": (
        "b51d7d378c2237b0db12c2ed000fe620d3ccde38121f8d494b3796e7f051cdb1",
        "0ad6935da966ddee6950bd7fffea3273ac2d331b1ae429c13f8de83e52e8b953",
    ),
    "convnext_small_224_v1": (
        "dd8d1493de2370190081fc8a783fee15b02ae92ac74dcb226e613962aebb4fd9",
        "c3eb76a5ced0c56469337c367b243093f6fc7dfdc1c49b1455c418732556a61c",
    ),
    "convnext_small_384_v1": (
        "110f4846f6faf33284fb344cc4d7f390d80c450135b15301414e8a3c48a74e6f",
        "b66aaee1b3f5c7be137bd725648d31b5fa87ba76b74d743c71a7392df71f6443",
    ),
}
FROZEN_TRAINING = {
    "manifest_sha256": MANIFEST_SHA256, "mapping_sha256": MAPPING_SHA256,
    "train_count": 18750, "val_count": 1284, "val_partition": "development",
}
RECIPE = "exif_rgb_bicubic_short_edge_center_crop_imagenet_v1"


def checkpoint_data(path, expected_sha256):
    """Load the same stream that was hashed, using PyTorch's restricted loader."""
    if not isinstance(expected_sha256, str) or not re.fullmatch("[a-f0-9]{64}", expected_sha256):
        raise ValueError("A pinned checkpoint SHA-256 is required")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected_sha256:
            raise ValueError(f"Checkpoint SHA-256 mismatch: {path}")
        stream.seek(0)
        try:
            payload = torch.load(stream, map_location="cpu", weights_only=True)
        except (OSError, EOFError, pickle.UnpicklingError, RuntimeError, ValueError, IndexError) as exc:
            raise ValueError(f"Cannot load experimental checkpoint {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Experimental checkpoint must contain a metadata dictionary")
    return payload


def resolve_artifact(path, species, expected_sha256=None):
    known = next(((name, sidecar_sha) for name, (checkpoint_sha, sidecar_sha) in RECEIVED.items()
                  if checkpoint_sha == expected_sha256), None)
    if expected_sha256 is None and path.name == "best.pt" and path.parent.name in RECEIVED:
        expected_sha256, sidecar_sha = RECEIVED[path.parent.name]
        known = path.parent.name, sidecar_sha
    payload = checkpoint_data(path, expected_sha256)
    config = payload.get("config")
    if not isinstance(config, dict):
        raise ValueError("Experimental checkpoint is missing its explicit configuration")
    keys = ("arch", "image_size", "eval_crop_pct", "num_classes")
    if any(key not in payload or key not in config or payload[key] != config[key] for key in keys):
        raise ValueError("Checkpoint architecture and preprocessing metadata must agree with its configuration")
    if type(payload["num_classes"]) is not int or payload["num_classes"] != len(species):
        raise ValueError("Experimental checkpoint must declare exactly 25 classes")
    names = payload.get("species")
    if not isinstance(names, (list, tuple)) or tuple(names) != species:
        raise ValueError("Experimental checkpoint species order differs from the frozen class IDs")
    resize = eval_resize_size(payload["image_size"], payload["eval_crop_pct"])
    dataset = payload.get("dataset")
    recipe = payload.get("preprocessing")
    sidecar = None
    if known:
        run, sidecar_sha = known
        sidecar_path = path.with_name("provenance.json")
        try:
            data = sidecar_path.read_bytes()
        except FileNotFoundError as exc:
            raise ValueError("Missing received checkpoint provenance") from exc
        if hashlib.sha256(data).hexdigest() != sidecar_sha:
            raise ValueError("Received checkpoint provenance SHA-256 mismatch")
        sidecar = json.loads(data)
        if (config.get("run_id") != run or sidecar["best_checkpoint_sha256"] != expected_sha256
                or sidecar["model"]["arch"] != payload["arch"]
                or sidecar["model"]["num_classes"] != len(species)
                or sidecar["best_epoch"] != payload["epoch"]
                or sidecar["best_val_top1"] != round(payload["best_val_top1"], 6)):
            raise ValueError("Received checkpoint metadata contradicts its pinned provenance")
        dataset = sidecar["dataset"]
        recipe = RECIPE
    if dataset != FROZEN_TRAINING or recipe != RECIPE:
        raise ValueError("Missing or incompatible frozen dataset provenance or preprocessing recipe")
    state = payload.get("model_state_dict")
    if not isinstance(state, dict) or not state or any(
        not isinstance(key, str) or not isinstance(value, torch.Tensor) for key, value in state.items()
    ):
        raise ValueError("Expected a tensor-only model state dictionary")
    metadata = {
        "checkpoint": str(path), "checkpoint_sha256": expected_sha256,
        "checkpoint_bytes": path.stat().st_size, "arch": payload["arch"],
        "image_size": payload["image_size"], "eval_crop_pct": payload["eval_crop_pct"],
        "resize_short_edge": resize, "preprocessing": recipe, "dataset": dataset,
        "num_classes": len(species), "epoch": payload.get("epoch"),
        "best_val_top1": payload.get("best_val_top1"), "author_provenance": sidecar,
        "provenance_sha256": known[1] if known else None,
    }
    return payload, metadata
