#!/usr/bin/env python3
"""Reproducible training script for Issue #32 experimental classifiers."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import random
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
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

from wildquest.evaluation.pipeline_validation import sha256
from wildquest.inference.classifier import _resolve_device

from model.architecture import build_experimental_model, split_param_groups
from model.dataset import WildQuestImageDataset, load_frozen_splits
from model.transforms import apply_mixup_cutmix, build_eval_transform, build_train_transform


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_json(data: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def atomic_torch_save(payload: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def save_history_and_plots(output_dir: Path, history: list[dict[str, Any]], *, plot: bool = False) -> None:
    fieldnames = [
        "epoch", "train_loss", "train_acc", "val_loss", "val_top1", "val_top3",
        "backbone_lr", "head_lr", "epoch_seconds",
    ]
    csv_path = output_dir / "history.csv"
    tmp = csv_path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)
    tmp.replace(csv_path)

    if plot and history:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt

        epochs = [r["epoch"] for r in history]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].plot(epochs, [r["train_loss"] for r in history], marker="o", label="train")
        axes[0].plot(epochs, [r["val_loss"] for r in history], marker="o", label="val_dev")
        axes[0].set(title="Loss", xlabel="Epoch", ylabel="Loss")
        axes[0].legend()

        axes[1].plot(epochs, [r["train_acc"] * 100 for r in history], marker="o", label="train_top1")
        axes[1].plot(epochs, [r["val_top1"] * 100 for r in history], marker="o", label="val_dev_top1")
        axes[1].set(title="Accuracy (%)", xlabel="Epoch", ylabel="Accuracy (%)")
        axes[1].legend()

        fig.tight_layout()
        fig.savefig(output_dir / "learning_curves.png", dpi=150)
        plt.close(fig)


def make_lr_lambda(warmup_epochs: int, total_epochs: int, min_lr_ratio: float):
    def lr_lambda(epoch_idx: int) -> float:
        if warmup_epochs > 0 and epoch_idx < warmup_epochs:
            return float(epoch_idx + 1) / float(warmup_epochs)
        progress = (epoch_idx - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine
    return lr_lambda


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    config: dict[str, Any],
    *,
    epoch: int,
    channels_last: bool,
    use_amp: bool,
    log_interval: int = 50,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    num_batches = len(loader)
    grad_clip = float(config.get("grad_clip_norm", 0.0))

    for step, (images, targets) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        if channels_last:
            images = images.to(memory_format=torch.channels_last)
        targets = targets.to(device, non_blocking=True)

        mixed_images, soft_targets = apply_mixup_cutmix(
            images,
            targets,
            num_classes=int(config.get("num_classes", 25)),
            mixup_alpha=float(config.get("mixup_alpha", 0.0)),
            cutmix_alpha=float(config.get("cutmix_alpha", 0.0)),
            mix_prob=float(config.get("mix_prob", 0.0)),
            label_smoothing=float(config.get("label_smoothing", 0.0)),
        )

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(mixed_images)
            log_probs = F.log_softmax(logits, dim=-1)
            loss = -(soft_targets * log_probs).sum(dim=-1).mean()

        scaler.scale(loss).backward()
        if grad_clip > 0.0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        batch_size = targets.size(0)
        total_loss += float(loss.item()) * batch_size
        total_correct += int((logits.argmax(dim=-1) == targets).sum().item())
        total_samples += batch_size

        if step % log_interval == 0 or step == num_batches:
            print(
                f"  [Epoch {epoch:02d}] step {step:03d}/{num_batches:03d} "
                f"loss={total_loss / total_samples:.4f} acc={total_correct / total_samples:.4f}",
                flush=True,
            )

    return total_loss / max(1, total_samples), total_correct / max(1, total_samples)


@torch.inference_mode()
def evaluate_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    channels_last: bool,
) -> tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    top1_correct = 0
    top3_correct = 0
    total_samples = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        if channels_last:
            images = images.to(memory_format=torch.channels_last)
        targets = targets.to(device, non_blocking=True)

        logits = model(images)
        loss = F.cross_entropy(logits, targets, reduction="sum")
        total_loss += float(loss.item())

        top3 = logits.topk(k=min(3, logits.size(-1)), dim=-1).indices
        top1_correct += int((top3[:, 0] == targets).sum().item())
        top3_correct += int((top3 == targets.unsqueeze(1)).any(dim=1).sum().item())
        total_samples += targets.size(0)

    n = max(1, total_samples)
    return total_loss / n, top1_correct / n, top3_correct / n


def run_training(
    config: dict[str, Any],
    output_dir: Path,
    *,
    repo_root: Path = _REPO_ROOT,
    device_name: str = "cuda:0",
    resume: bool = False,
    smoke: bool = False,
) -> dict[str, Any]:
    device = _resolve_device(device_name)
    seed_everything(int(config["seed"]))

    train_rows, val_rows, data_meta = load_frozen_splits(repo_root, val_partition="development")
    if smoke:
        train_rows = train_rows[:8]
        val_rows = val_rows[:8]

    image_size = int(config["image_size"])
    eval_crop_pct = float(config.get("eval_crop_pct", 0.875))
    train_tf = build_train_transform(
        image_size,
        randaugment_num_ops=int(config.get("randaugment_num_ops", 2)),
        randaugment_magnitude=int(config.get("randaugment_magnitude", 7)),
    )
    eval_tf = build_eval_transform(image_size, crop_pct=eval_crop_pct)

    train_ds = WildQuestImageDataset(repo_root, train_rows, train_tf)
    val_ds = WildQuestImageDataset(repo_root, val_rows, eval_tf)

    batch_size = 4 if smoke else int(config["batch_size"])
    num_workers = 0 if smoke else int(config.get("num_workers", 4))
    generator = torch.Generator().manual_seed(int(config["seed"]))
    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": num_workers > 0,
    }
    train_loader = DataLoader(train_ds, shuffle=True, generator=generator, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)

    model, model_meta = build_experimental_model(
        str(config["arch"]),
        num_classes=int(config.get("num_classes", 25)),
        pretrained=bool(config.get("pretrained", True)) and not smoke,
        drop_path_rate=float(config.get("drop_path_rate", 0.2)),
        dropout=float(config.get("dropout", 0.2)),
    )
    channels_last = bool(config.get("channels_last", True)) and device.type == "cuda"
    model.to(device)
    if channels_last:
        model.to(memory_format=torch.channels_last)

    head_prefix = model_meta["head_prefix"].split(".")[0]
    param_groups = split_param_groups(
        model,
        head_lr=float(config["head_lr"]),
        backbone_lr=float(config["backbone_lr"]),
        weight_decay=float(config.get("weight_decay", 0.05)),
        head_prefix=head_prefix,
    )
    optimizer = torch.optim.AdamW(param_groups)
    total_epochs = 2 if smoke else int(config["epochs"])
    warmup_epochs = 0 if smoke else int(config.get("warmup_epochs", 2))
    min_lr_ratio = float(config.get("min_lr", 1e-6)) / max(1e-8, float(config["head_lr"]))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=make_lr_lambda(warmup_epochs, total_epochs, min_lr_ratio),
    )
    use_amp = bool(config.get("use_amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    output_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt = output_dir / "last.pt"
    best_ckpt = output_dir / "best.pt"

    history: list[dict[str, Any]] = []
    best_top1 = -1.0
    best_epoch = 0
    stale_epochs = 0
    start_epoch = 1

    if resume and last_ckpt.is_file():
        ckpt = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        history = list(ckpt.get("history", []))
        best_top1 = float(ckpt.get("best_val_top1", -1.0))
        best_epoch = int(ckpt.get("best_epoch", 0))
        stale_epochs = int(ckpt.get("stale_epochs", 0))
        start_epoch = int(ckpt["epoch"]) + 1
        print(f"Resumed from epoch {start_epoch - 1} (best_val_top1={best_top1:.4f})", flush=True)

    atomic_json(config, output_dir / "config.json")
    provenance = {
        "schema": 1,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "use_amp": use_amp,
        "channels_last": channels_last,
        "model": model_meta,
        "dataset": {
            "manifest_sha256": data_meta["manifest_sha256"],
            "mapping_sha256": data_meta["mapping_sha256"],
            "train_count": len(train_ds),
            "val_count": len(val_ds),
            "val_partition": "development",
        },
        "smoke": smoke,
    }
    atomic_json(provenance, output_dir / "provenance.json")

    patience = int(config.get("early_stopping_patience", 5))
    total_start = perf_counter()

    for epoch in range(start_epoch, total_epochs + 1):
        ep_start = perf_counter()
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            config,
            epoch=epoch,
            channels_last=channels_last,
            use_amp=use_amp,
        )
        val_loss, val_top1, val_top3 = evaluate_loader(
            model, val_loader, device, channels_last=channels_last
        )
        scheduler.step()
        ep_seconds = perf_counter() - ep_start

        lrs = [g["lr"] for g in optimizer.param_groups]
        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_top1": round(val_top1, 6),
            "val_top3": round(val_top3, 6),
            "backbone_lr": lrs[0],
            "head_lr": lrs[-1],
            "epoch_seconds": round(ep_seconds, 2),
        }
        history.append(record)
        print(
            f"Epoch {epoch:02d}/{total_epochs:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc * 100:.2f}% | "
            f"val_dev_loss={val_loss:.4f} val_dev_top1={val_top1 * 100:.2f}% "
            f"val_dev_top3={val_top3 * 100:.2f}% | {ep_seconds:.1f}s",
            flush=True,
        )

        is_best = val_top1 > best_top1
        if is_best:
            best_top1 = val_top1
            best_epoch = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1

        checkpoint_payload = {
            "arch": config["arch"],
            "num_classes": int(config.get("num_classes", 25)),
            "image_size": image_size,
            "eval_crop_pct": eval_crop_pct,
            "species": data_meta["species"],
            "config": config,
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_val_top1": best_top1,
            "stale_epochs": stale_epochs,
            "history": history,
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
        }
        atomic_torch_save(checkpoint_payload, last_ckpt)
        if is_best:
            best_payload = {
                k: v for k, v in checkpoint_payload.items()
                if k not in {"optimizer_state_dict", "scheduler_state_dict", "scaler_state_dict"}
            }
            atomic_torch_save(best_payload, best_ckpt)
            print(f"  -> Saved new best.pt (epoch {epoch}, val_dev_top1={best_top1 * 100:.2f}%)", flush=True)

        save_history_and_plots(output_dir, history, plot=(epoch == total_epochs or stale_epochs >= patience))
        if stale_epochs >= patience:
            print(f"Early stopping triggered at epoch {epoch} (best epoch {best_epoch}).", flush=True)
            break

    total_seconds = perf_counter() - total_start
    save_history_and_plots(output_dir, history, plot=True)
    provenance["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    provenance["training_seconds"] = round(total_seconds, 2)
    provenance["best_epoch"] = best_epoch
    provenance["best_val_top1"] = round(best_top1, 6)
    provenance["best_checkpoint_sha256"] = sha256(best_ckpt) if best_ckpt.is_file() else None
    atomic_json(provenance, output_dir / "provenance.json")
    print(f"Training complete in {total_seconds:.1f}s. Best dev Top-1: {best_top1 * 100:.2f}% (epoch {best_epoch})", flush=True)
    return provenance


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Issue #32 experimental classifier")
    parser.add_argument("--config", type=Path, required=True, help="Path to training JSON config")
    parser.add_argument("--output", type=Path, default=None, help="Output run directory")
    parser.add_argument("--device", default="cuda:0", help="Torch device (e.g. cuda:0, cpu)")
    parser.add_argument("--resume", action="store_true", help="Resume from last.pt in output dir")
    parser.add_argument("--smoke", action="store_true", help="Run a tiny synthetic-scale smoke test")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    run_id = config.get("run_id", args.config.stem)
    output_dir = args.output or (_REPO_ROOT / "outputs" / "classifier_experiments" / run_id)
    run_training(config, output_dir, device_name=args.device, resume=args.resume, smoke=args.smoke)


if __name__ == "__main__":
    main()
