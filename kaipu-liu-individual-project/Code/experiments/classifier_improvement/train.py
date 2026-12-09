#!/usr/bin/env python3
"""Reproducible training script for Issue #32 experimental classifiers."""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
import platform
import random
import re
import sys
from datetime import datetime, timezone
from importlib.metadata import version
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
for _p in (str(_REPO_ROOT / "Code"), str(_CODE_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wildquest.evaluation.improvement import partition
from wildquest.evaluation.pipeline_validation import sha256
from wildquest.inference.classifier import _resolve_device

from experiments.classifier_improvement.model.architecture import (
    ARCH_REGISTRY, build_experimental_model, split_param_groups,
)
from experiments.classifier_improvement.model.artifacts import RECIPE, checkpoint_data
from experiments.classifier_improvement.model.dataset import WildQuestImageDataset, load_frozen_splits, verify_population
from experiments.classifier_improvement.model.transforms import (
    apply_mixup_cutmix, build_eval_transform, build_train_transform, eval_resize_size,
)


def validate_config(config):
    required = {
        "run_id", "arch", "pretrained", "num_classes", "image_size", "eval_crop_pct",
        "drop_path_rate", "dropout", "seed", "batch_size", "num_workers", "epochs",
        "warmup_epochs", "early_stopping_patience", "head_lr", "backbone_lr", "min_lr",
        "weight_decay", "label_smoothing", "mixup_alpha", "cutmix_alpha", "mix_prob",
        "randaugment_num_ops", "randaugment_magnitude", "grad_clip_norm", "use_amp", "channels_last",
    }
    if not isinstance(config, dict) or config.keys() != required:
        raise ValueError("Training config must contain exactly the fields in the supplied recipes")
    if (not isinstance(config["run_id"], str) or not re.fullmatch("[a-z0-9][a-z0-9_-]{0,63}", config["run_id"])
            or not isinstance(config["arch"], str) or config["arch"] not in ARCH_REGISTRY):
        raise ValueError("Invalid run ID or architecture")
    for key in ("pretrained", "use_amp", "channels_last"):
        if type(config[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    for key, minimum, maximum in (
        ("num_classes", 25, 25), ("seed", 0, 2**32 - 1), ("batch_size", 1, None),
        ("num_workers", 0, None), ("epochs", 1, None), ("warmup_epochs", 0, config["epochs"]),
        ("early_stopping_patience", 1, None), ("randaugment_num_ops", 0, None),
        ("randaugment_magnitude", 0, 30),
    ):
        value = config[key]
        if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
            raise ValueError(f"Invalid integer config value for {key}")
    if config["warmup_epochs"] >= config["epochs"]:
        raise ValueError("Warmup must end before the final epoch")
    eval_resize_size(config["image_size"], config["eval_crop_pct"])
    for key in ("head_lr", "backbone_lr", "min_lr", "weight_decay", "label_smoothing",
                "drop_path_rate", "dropout", "mixup_alpha", "cutmix_alpha", "mix_prob", "grad_clip_norm"):
        value = config[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if (not 0 < config["min_lr"] <= min(config["head_lr"], config["backbone_lr"])
            or any(config[key] >= 1 for key in ("drop_path_rate", "dropout", "label_smoothing"))
            or config["mix_prob"] > 1
            or (config["mix_prob"] and not (config["mixup_alpha"] or config["cutmix_alpha"]))):
        raise ValueError("Invalid learning rate, regularization, or mixing settings")


def rng_state(train_generator, val_generator, device):
    algorithm, keys, position, has_gaussian, cached = np.random.get_state()
    return {
        "python": random.getstate(), "numpy": (algorithm, keys.tolist(), position, has_gaussian, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "train_loader": train_generator.get_state(), "val_loader": val_generator.get_state(),
    }


def restore_rng(state, train_generator, val_generator, device):
    random.setstate(state["python"])
    algorithm, keys, position, has_gaussian, cached = state["numpy"]
    np.random.set_state((algorithm, np.array(keys, dtype=np.uint32), position, has_gaussian, cached))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)
    train_generator.set_state(state["train_loader"])
    val_generator.set_state(state["val_loader"])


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


def finish_checkpoint_write(output_dir):
    """Finish a checkpoint pair if the previous writer stopped during promotion."""
    pending = output_dir / "progress.pending.json"
    if not pending.exists():
        return
    expected = json.loads(pending.read_text())
    promotions = []
    for name in ("best", "last"):
        digest = expected[f"{name}_sha256"]
        target = output_dir / f"{name}.pt"
        staged = output_dir / f"{name}.pending.pt"
        if staged.is_file() and sha256(staged) == digest:
            promotions.append((staged, target))
        elif not target.is_file() or sha256(target) != digest:
            raise ValueError(f"Cannot recover interrupted {name} checkpoint promotion")
    for staged, target in promotions:
        staged.replace(target)
    pending.replace(output_dir / "progress.json")


def save_checkpoint_pair(output_dir, payload, is_best):
    last = output_dir / "last.pending.pt"
    atomic_torch_save(payload, last)
    if is_best:
        best = output_dir / "best.pending.pt"
        excluded = {"optimizer_state_dict", "scheduler_state_dict", "scaler_state_dict", "rng"}
        atomic_torch_save({key: value for key, value in payload.items() if key not in excluded}, best)
    else:
        best = output_dir / "best.pt"
    atomic_json({"last_sha256": sha256(last), "best_sha256": sha256(best)},
                output_dir / "progress.pending.json")
    finish_checkpoint_write(output_dir)


def save_history_and_plots(output_dir: Path, history: list[dict[str, Any]], *, plot: bool = False) -> None:
    fieldnames = [
        "epoch", "train_loss", "train_mix_target_agreement", "val_loss", "val_top1", "val_top3",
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

        axes[1].plot(epochs, [r["train_mix_target_agreement"] * 100 for r in history], marker="o", label="train_mix_target_agreement")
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
        progress = (epoch_idx - warmup_epochs) / max(1, total_epochs - warmup_epochs - 1)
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
    total_agreement = 0.0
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
        # Undo smoothing so agreement is weighted only by the original mix coefficients.
        smoothing = config["label_smoothing"]
        predicted = soft_targets.gather(1, logits.argmax(dim=-1, keepdim=True))
        membership = (predicted - smoothing / config["num_classes"]) / (1 - smoothing)
        total_agreement += float(membership.sum().item())
        total_samples += batch_size

        if step % log_interval == 0 or step == num_batches:
            print(
                f"  [Epoch {epoch:02d}] step {step:03d}/{num_batches:03d} "
                f"loss={total_loss / total_samples:.4f} mix_target_agreement={total_agreement / total_samples:.4f}",
                flush=True,
            )

    return total_loss / max(1, total_samples), total_agreement / max(1, total_samples)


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


def run_training(config, output_dir, *, repo_root=_REPO_ROOT, device_name="cuda:0",
                 resume=False, smoke=False):
    validate_config(config)
    if resume:
        if output_dir.is_symlink() or not output_dir.is_dir():
            raise ValueError("Continuation requires a real training output directory")
        if not any((output_dir / name).is_file() for name in ("progress.json", "progress.pending.json")):
            raise ValueError("Continuation requires a last.pt and progress file from the revised trainer")
    else:
        output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            finish_checkpoint_write(output_dir)
        return _run_training(config, output_dir, repo_root=repo_root, device_name=device_name,
                             resume=resume, smoke=smoke)


def _run_training(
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

    train_rows, val_rows, data_meta = load_frozen_splits(repo_root, val_partition=None)
    if not smoke:
        verify_population(repo_root, train_rows, val_rows)
    val_rows = [row for row in val_rows if partition(row) == "development"]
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

    train_ds = WildQuestImageDataset(repo_root, train_rows, train_tf, split="train")
    val_ds = WildQuestImageDataset(repo_root, val_rows, eval_tf)

    batch_size = 4 if smoke else int(config["batch_size"])
    num_workers = 0 if smoke else int(config.get("num_workers", 4))
    generator = torch.Generator().manual_seed(int(config["seed"]))
    val_generator = torch.Generator().manual_seed(config["seed"] + 1)
    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": False,
    }
    train_loader = DataLoader(train_ds, shuffle=True, generator=generator, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, generator=val_generator, **loader_kwargs)

    model, model_meta = build_experimental_model(
        str(config["arch"]),
        num_classes=int(config.get("num_classes", 25)),
        pretrained=config["pretrained"] and not (smoke or resume),
        drop_path_rate=float(config.get("drop_path_rate", 0.2)),
        dropout=float(config.get("dropout", 0.2)),
    )
    channels_last = bool(config.get("channels_last", True)) and device.type == "cuda"
    model.to(device)
    if channels_last:
        model.to(memory_format=torch.channels_last)

    head_prefix = model_meta["head_prefix"]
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
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=[make_lr_lambda(warmup_epochs, total_epochs, config["min_lr"] / group["lr"])
                   for group in optimizer.param_groups],
    )
    use_amp = bool(config.get("use_amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    last_ckpt = output_dir / "last.pt"
    best_ckpt = output_dir / "best.pt"

    history: list[dict[str, Any]] = []
    best_top1 = -1.0
    best_epoch = 0
    stale_epochs = 0
    start_epoch = 1

    progress_path = output_dir / "progress.json"
    old_provenance = None
    runtime = {"device": str(device), "torch": str(torch.__version__),
               "torchvision": version("torchvision"), "pillow": version("Pillow"),
               "python": platform.python_version(), "cuda": torch.version.cuda,
               "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
               "cudnn": torch.backends.cudnn.version() if device.type == "cuda" else None,
               "threads": torch.get_num_threads()}
    frozen_dataset = {"manifest_sha256": data_meta["manifest_sha256"],
                      "mapping_sha256": data_meta["mapping_sha256"], "train_count": len(train_ds),
                      "val_count": len(val_ds), "val_partition": "development"}
    if resume:
        progress = json.loads(progress_path.read_text())
        ckpt = checkpoint_data(last_ckpt, progress["last_sha256"])
        if (ckpt.get("schema") != 2 or ckpt.get("config") != config or ckpt.get("dataset") != frozen_dataset
                or ckpt.get("runtime") != runtime or ckpt.get("smoke") != smoke
                or ckpt.get("species") != data_meta["species"]
                or sha256(best_ckpt) != progress["best_sha256"]):
            raise ValueError("Continuation settings, provenance, or checkpoint pair differ")
        old_provenance = json.loads((output_dir / "provenance.json").read_text())
        if ckpt["epoch"] >= total_epochs or ckpt["stale_epochs"] >= config["early_stopping_patience"]:
            raise ValueError("Training has already reached its configured stopping point")
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        history = list(ckpt.get("history", []))
        best_top1 = float(ckpt.get("best_val_top1", -1.0))
        best_epoch = int(ckpt.get("best_epoch", 0))
        stale_epochs = int(ckpt.get("stale_epochs", 0))
        start_epoch = int(ckpt["epoch"]) + 1
        restore_rng(ckpt["rng"], generator, val_generator, device)
        del ckpt
        print(f"Continuing after epoch {start_epoch - 1}; deterministic equivalence is unverified.", flush=True)

    atomic_json(config, output_dir / "config.json")
    provenance = {
        "schema": 2,
        "started_at_utc": (old_provenance["started_at_utc"] if old_provenance
                           else datetime.now(timezone.utc).isoformat()),
        **runtime,
        "resume_count": (old_provenance["resume_count"] + 1 if old_provenance else 0),
        "continuation": "epoch-boundary continuation; exact deterministic equivalence unverified",
        "preprocessing": RECIPE,
        "use_amp": use_amp,
        "channels_last": channels_last,
        "model": model_meta,
        "dataset": frozen_dataset,
        "smoke": smoke,
    }
    if old_provenance:
        provenance["model"] = old_provenance["model"]
    atomic_json(provenance, output_dir / "provenance.json")

    patience = int(config.get("early_stopping_patience", 5))
    total_start = perf_counter()
    previous_seconds = float(old_provenance.get("training_seconds", 0)) if old_provenance else 0.0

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
        ep_seconds = perf_counter() - ep_start
        lrs = [g["lr"] for g in optimizer.param_groups]
        scheduler.step()
        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_mix_target_agreement": round(train_acc, 6),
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
            f"train_loss={train_loss:.4f} train_mix_target_agreement={train_acc * 100:.2f}% | "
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
            "schema": 2, "dataset": frozen_dataset, "preprocessing": RECIPE,
            "smoke": smoke, "runtime": runtime, "rng": rng_state(generator, val_generator, device),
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
        save_checkpoint_pair(output_dir, checkpoint_payload, is_best)
        if is_best:
            print(f"  -> Saved new best.pt (epoch {epoch}, val_dev_top1={best_top1 * 100:.2f}%)", flush=True)
        save_history_and_plots(output_dir, history, plot=(epoch == total_epochs or stale_epochs >= patience))
        if stale_epochs >= patience:
            print(f"Early stopping triggered at epoch {epoch} (best epoch {best_epoch}).", flush=True)
            break

    total_seconds = perf_counter() - total_start
    save_history_and_plots(output_dir, history, plot=True)
    provenance["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    provenance["training_seconds"] = round(previous_seconds + total_seconds, 2)
    provenance["epoch_seconds_total"] = round(sum(row["epoch_seconds"] for row in history), 2)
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
    validate_config(config)
    run_id = config["run_id"]
    output_dir = args.output or (_REPO_ROOT / "outputs" / "classifier_experiments" / run_id)
    run_training(config, output_dir, device_name=args.device, resume=args.resume, smoke=args.smoke)


if __name__ == "__main__":
    main()
