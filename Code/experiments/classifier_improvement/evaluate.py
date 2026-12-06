#!/usr/bin/env python3
"""Evaluate Issue #32 experimental classifier on the frozen validation split."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

_EXPERIMENT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _EXPERIMENT_DIR.parents[2]
_CODE_SRC = _REPO_ROOT / "Code" / "src"
for _p in (str(_EXPERIMENT_DIR), str(_CODE_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wildquest.evaluation.improvement import partition
from wildquest.evaluation.pipeline_validation import supervised_selection
from wildquest.inference.classifier import _resolve_device

from model.architecture import build_experimental_model
from model.dataset import WildQuestImageDataset
from model.transforms import build_eval_transform


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict[str, float]]]:
    """Compute 10-bin Expected Calibration Error and bin reliability stats."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    reliability = []
    n = len(labels)
    for idx in range(n_bins):
        lo, hi = bins[idx], bins[idx + 1]
        mask = (confidences >= lo) & (confidences <= hi if idx == n_bins - 1 else confidences < hi)
        count = int(mask.sum())
        if count == 0:
            reliability.append({"bin_lower": float(lo), "bin_upper": float(hi), "count": 0, "acc": 0.0, "conf": 0.0})
            continue
        acc = float(accuracies[mask].mean())
        conf = float(confidences[mask].mean())
        ece += (count / max(1, n)) * abs(acc - conf)
        reliability.append({"bin_lower": float(lo), "bin_upper": float(hi), "count": count, "acc": acc, "conf": conf})
    return float(ece), reliability


def fit_temperature(dev_logits: torch.Tensor, dev_labels: torch.Tensor) -> float:
    """Fit scalar temperature on development logits by minimizing NLL."""
    best_temp = 1.0
    best_nll = float("inf")
    for temp in np.arange(0.50, 2.55, 0.05):
        nll = float(F.cross_entropy(dev_logits / float(temp), dev_labels).item())
        if nll < best_nll:
            best_nll = nll
            best_temp = float(round(float(temp), 2))
    return best_temp


def _confusion_matrix_np(labels: np.ndarray, preds: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (labels, preds), 1)
    return cm


def _classification_metrics(
    labels: np.ndarray,
    preds: np.ndarray,
    species: list[str],
) -> tuple[float, float, dict[str, dict[str, float]]]:
    num_classes = len(species)
    cm = _confusion_matrix_np(labels, preds, num_classes)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    support = cm.sum(axis=1).astype(np.float64)

    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    denom = precision + recall
    f1 = np.divide(2.0 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)

    macro_f1 = float(f1.mean()) if num_classes > 0 else 0.0
    total_support = float(support.sum())
    weighted_f1 = float((f1 * support).sum() / total_support) if total_support > 0 else 0.0
    per_class = {
        name: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1-score": float(f1[i]),
            "support": int(support[i]),
        }
        for i, name in enumerate(species)
    }
    return macro_f1, weighted_f1, per_class


def summarize_split(
    logits: torch.Tensor,
    labels: np.ndarray,
    rows: list[dict[str, Any]],
    species: list[str],
    temperature: float,
) -> dict[str, Any]:
    raw_probs = F.softmax(logits, dim=-1).numpy()
    cal_probs = F.softmax(logits / temperature, dim=-1).numpy()
    preds = cal_probs.argmax(axis=1)
    top3 = np.argsort(-cal_probs, axis=1)[:, :3]

    top1_acc = float((preds == labels).mean())
    top3_acc = float(np.any(top3 == labels[:, None], axis=1).mean())
    macro_f1, weighted_f1, per_class = _classification_metrics(labels, preds, species)

    raw_ece, _ = compute_ece(raw_probs, labels)
    cal_ece, reliability = compute_ece(cal_probs, labels)

    group_indices: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        group_indices[row["group"]].append(idx)

    group_metrics = {}
    for group, idxs in sorted(group_indices.items()):
        g_labels = labels[idxs]
        g_preds = preds[idxs]
        g_top3 = top3[idxs]
        group_metrics[group] = {
            "count": len(idxs),
            "top1": float((g_preds == g_labels).mean()),
            "top3": float(np.any(g_top3 == g_labels[:, None], axis=1).mean()),
        }

    cal_conf = cal_probs.max(axis=1)
    cutoff_stats = {}
    for cutoff in (0.50, 0.65, 0.70, 0.80, 0.90):
        mask = cal_conf >= cutoff
        cov = float(mask.mean())
        acc = float((preds[mask] == labels[mask]).mean()) if mask.any() else 0.0
        mistakes = int(((preds != labels) & mask).sum())
        cutoff_stats[f"{cutoff:.2f}"] = {
            "coverage": cov,
            "accepted_accuracy": acc,
            "accepted_count": int(mask.sum()),
            "accepted_mistakes": mistakes,
        }

    return {
        "count": len(labels),
        "correct_top1": int((preds == labels).sum()),
        "incorrect_top1": int((preds != labels).sum()),
        "top1": top1_acc,
        "top3": top3_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "raw_ece": raw_ece,
        "calibrated_ece": cal_ece,
        "reliability_bins": reliability,
        "groups": group_metrics,
        "cutoffs": cutoff_stats,
        "per_class": per_class,
    }


@torch.inference_mode()
def evaluate_checkpoint(
    checkpoint_path: Path,
    output_dir: Path,
    *,
    repo_root: Path = _REPO_ROOT,
    device_name: str = "cuda:0",
    batch_size: int = 32,
    num_workers: int = 4,
) -> dict[str, Any]:
    device = _resolve_device(device_name)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = payload.get("config", {})
    arch = str(payload.get("arch") or config.get("arch"))
    image_size = int(payload.get("image_size") or config.get("image_size") or 384)
    eval_crop_pct = float(payload.get("eval_crop_pct") or config.get("eval_crop_pct") or 0.875)
    num_classes = int(payload.get("num_classes") or 25)

    model, _ = build_experimental_model(
        arch,
        num_classes=num_classes,
        pretrained=False,
        drop_path_rate=float(config.get("drop_path_rate", 0.0)),
        dropout=float(config.get("dropout", 0.0)),
    )
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval().to(device)

    configs_dir = repo_root / "Code" / "configs"
    val_rows, _, manifest_sha = supervised_selection(configs_dir, "val")
    mapping = json.loads((configs_dir / "class_mapping.json").read_text(encoding="utf-8"))
    species = [mapping["id_to_label"][str(i)] for i in range(num_classes)]

    dataset = WildQuestImageDataset(repo_root, val_rows, build_eval_transform(image_size, crop_pct=eval_crop_pct))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    all_logits = []
    for images, _ in loader:
        logits = model(images.to(device, non_blocking=True)).detach().float().cpu()
        all_logits.append(logits)
    logits_tensor = torch.cat(all_logits, dim=0)
    labels = np.array([int(r["class_id"]) for r in val_rows], dtype=np.int64)

    part_names = [partition(r) for r in val_rows]
    dev_idx = [i for i, p in enumerate(part_names) if p == "development"]
    cmp_idx = [i for i, p in enumerate(part_names) if p == "comparison"]

    temperature = fit_temperature(
        logits_tensor[dev_idx],
        torch.from_numpy(labels[dev_idx]),
    )

    metrics = {
        "checkpoint": str(checkpoint_path),
        "arch": arch,
        "image_size": image_size,
        "manifest_sha256": manifest_sha,
        "fitted_temperature_dev": temperature,
        "development": summarize_split(
            logits_tensor[dev_idx], labels[dev_idx], [val_rows[i] for i in dev_idx], species, temperature
        ),
        "comparison": summarize_split(
            logits_tensor[cmp_idx], labels[cmp_idx], [val_rows[i] for i in cmp_idx], species, temperature
        ),
        "all_validation": summarize_split(
            logits_tensor, labels, val_rows, species, temperature
        ),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    cal_probs = F.softmax(logits_tensor / temperature, dim=-1).numpy()
    preds = cal_probs.argmax(axis=1)
    with (output_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        fields = ["photo_id", "partition", "true_class_id", "pred_class_id", "confidence"] + [
            f"prob_{i}" for i in range(num_classes)
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for idx, row in enumerate(val_rows):
            rec = {
                "photo_id": row["photo_id"],
                "partition": part_names[idx],
                "true_class_id": int(labels[idx]),
                "pred_class_id": int(preds[idx]),
                "confidence": round(float(cal_probs[idx, preds[idx]]), 6),
            }
            for c in range(num_classes):
                rec[f"prob_{c}"] = round(float(cal_probs[idx, c]), 6)
            writer.writerow(rec)

    _save_plots(output_dir, labels, preds, species, metrics["all_validation"]["reliability_bins"])
    all_m = metrics["all_validation"]
    print(
        f"All Val (2,500): Top-1={all_m['top1']*100:.2f}% | Top-3={all_m['top3']*100:.2f}% | "
        f"Macro-F1={all_m['macro_f1']:.4f} | Temp={temperature:.2f} | Cal-ECE={all_m['calibrated_ece']:.4f}",
        flush=True,
    )
    return metrics


def _save_plots(
    output_dir: Path,
    labels: np.ndarray,
    preds: np.ndarray,
    species: list[str],
    reliability_bins: list[dict[str, float]],
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    cm = _confusion_matrix_np(labels, preds, len(species))
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(species)), labels=[str(i) for i in range(len(species))], fontsize=8)
    ax.set_yticks(range(len(species)), labels=[f"{i}: {s}" for i, s in enumerate(species)], fontsize=7)
    ax.set(xlabel="Predicted Class ID", ylabel="True Class", title="Validation Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    confs = [b["conf"] for b in reliability_bins if b["count"] > 0]
    accs = [b["acc"] for b in reliability_bins if b["count"] > 0]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Ideal")
    ax.plot(confs, accs, marker="o", label="Calibrated")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Confidence", ylabel="Accuracy", title="Reliability Diagram")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "calibration_plot.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Issue #32 experimental classifier")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    output_dir = args.output or args.checkpoint.parent
    evaluate_checkpoint(
        args.checkpoint,
        output_dir,
        device_name=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
