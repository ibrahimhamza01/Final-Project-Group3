#!/usr/bin/env python3
"""Continue from the frozen WildQuest checkpoint using full or mixed training views."""

import argparse
import shutil
import sys
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader

from predict_image_v2 import ROOT, load_config
from prepare_training_crops import atomic_json
from train_classifier import run_epoch, seed_everything
from wildquest.classifier.mixed_dataset import FrozenViews, read_cache
from wildquest.classifier.model import make_optimizer, set_trainable_feature_blocks
from wildquest.evaluation.cv_validation_reports import table
from wildquest.evaluation.improvement import partition
from wildquest.evaluation.pipeline_validation import sha256, supervised_selection
from wildquest.inference.classifier import EfficientNetClassifier, _resolve_device


def atomic_save(value, path):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def promote(last, best):
    temporary = best.with_suffix(".tmp")
    shutil.copyfile(last, temporary)
    temporary.replace(best)


def reports(output, history, *, final=False):
    table(output / "history.csv", history)
    if final:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for ax, metric in zip(axes, ("loss", "accuracy")):
            for split in ("train", "val"):
                ax.plot([r["epoch"] for r in history], [r[f"{split}_{metric}"] for r in history],
                        marker="o", label=split)
            ax.set(xlabel="Fine-tuning epoch", ylabel=metric)
            ax.legend()
        fig.tight_layout()
        fig.savefig(output / "learning_curves.png")
        plt.close(fig)


def train(config, output, *, device_name, crop_cache=None, resume=False, smoke=False):
    device = _resolve_device(device_name)
    seed_everything(config["seed"])
    torch.set_num_threads(2)
    if not 1 <= config["epochs"] <= 8 or config["early_stopping_patience"] < 1:
        raise ValueError("Use a positive patience and 1–8 continuation epochs")
    settings = ROOT / "Code/configs"
    train_rows, _, digest = supervised_selection(settings, "train")
    val_rows, _, _ = supervised_selection(settings, "val")
    if {r["photo_id"] for r in train_rows} & {r["photo_id"] for r in val_rows}:
        raise ValueError("Frozen train and validation photo IDs overlap")
    if {r["file_sha256"] for r in train_rows} & {r["file_sha256"] for r in val_rows}:
        raise ValueError("Frozen train and validation image checksums overlap")
    train_observations = {r["observation_uuid"] for r in train_rows if r["observation_uuid"]}
    if train_observations & {r["observation_uuid"] for r in val_rows}:
        raise ValueError("Frozen train and validation observations overlap")
    crops, cache_digest = read_cache(crop_cache, train_rows, digest) if crop_cache else (None, None)
    if crop_cache and not crops:
        raise ValueError("Mixed-view training requires eligible training-only crop records")
    val_rows = [r for r in val_rows if partition(r) == "development"]
    if smoke:
        train_rows, val_rows = train_rows[:8], val_rows[:8]

    init = ROOT / config["initial_checkpoint"]
    initial_hash = sha256(init)
    adapter = EfficientNetClassifier(init, device=device)
    model = adapter._model
    channels_last = device.type == "cuda"
    if channels_last:
        model.to(memory_format=torch.channels_last)
    del adapter
    set_trainable_feature_blocks(model, config["unfreeze_last_n"])
    optimizer = make_optimizer(model, head_lr=config["head_lr"], backbone_lr=config["backbone_lr"],
                               weight_decay=config["weight_decay"])
    epochs = 1 if smoke else config["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    loss = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(config["seed"])
    loader_options = dict(batch_size=4 if smoke else config["batch_size"],
                          num_workers=0 if smoke else config["num_workers"],
                          pin_memory=device.type == "cuda")
    training = FrozenViews(ROOT, train_rows, "train", config["preprocessing"],
                           crops=crops, fraction=config["crop_fraction"])
    validation = FrozenViews(ROOT, val_rows, "val", config["preprocessing"])
    train_loader = DataLoader(training, shuffle=True, generator=generator, **loader_options)
    val_loader = DataLoader(validation, shuffle=False, **loader_options)
    mapping = load_config(settings / "class_mapping.json")
    provenance = {
        "schema": 1, "config": config, "initial_sha256": initial_hash, "manifest_sha256": digest,
        "mapping_sha256": sha256(settings / "class_mapping.json"), "view": "mixed" if crop_cache else "full",
        "crop_cache_sha256": cache_digest, "eligible_crops": len(crops or {}), "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch": str(torch.__version__), "channels_last": channels_last,
        "smoke": smoke, "train_count": len(training),
        "validation_count": len(validation), "validation_partition": "development",
    }
    output.mkdir(parents=True, exist_ok=resume)
    import fcntl
    with (output / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        last, best = output / "last.pt", output / "best.pt"
        history, best_epoch, stale, start = [], 0, 0, 1
        if resume:
            checkpoint = torch.load(last, map_location="cpu", weights_only=True)
            if checkpoint["provenance"] != provenance:
                raise ValueError("Resume checkpoint experiment provenance differs from this invocation")
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
            generator.set_state(checkpoint["loader_rng"])
            torch.set_rng_state(checkpoint["torch_rng"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
            history, best_epoch, stale = checkpoint["history"], checkpoint["best_epoch"], checkpoint["stale"]
            start = checkpoint["epoch"] + 1
            if best_epoch == checkpoint["epoch"]:
                promote(last, best)
        atomic_json(output / "metadata.json", {**provenance, "status": "running", "epochs_completed": start - 1})
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        for epoch in range(start, epochs + 1):
            if stale >= config["early_stopping_patience"]:
                break
            crop_views = training.select_views(config["seed"], epoch)
            started = perf_counter()
            tr_loss, tr_acc = run_epoch(model, train_loader, device, loss, optimizer, scaler, validate_batches=True,
                                        channels_last=channels_last)
            train_seconds = perf_counter() - started
            val_loss, val_acc = run_epoch(model, val_loader, device, loss, validate_batches=True, amp=False,
                                          channels_last=channels_last)
            rates = scheduler.get_last_lr()
            scheduler.step()
            row = dict(epoch=epoch, train_loss=tr_loss, train_accuracy=tr_acc, val_loss=val_loss,
                       val_accuracy=val_acc, head_lr=rates[0], backbone_lr=rates[-1],
                       crop_views=crop_views, train_seconds=train_seconds, epoch_seconds=perf_counter() - started,
                       training_images_per_second=len(training) / train_seconds)
            history.append(row)
            improved = not best_epoch or (val_acc, -val_loss) > (
                history[best_epoch - 1]["val_accuracy"], -history[best_epoch - 1]["val_loss"])
            best_epoch, stale = (epoch, 0) if improved else (best_epoch, stale + 1)
            atomic_save({
                "epoch": epoch, "stage": "continued_fine_tune", "last_unfrozen_blocks": config["unfreeze_last_n"],
                "preprocessing": config["preprocessing"], "class_mapping": mapping, "manifest_sha256": digest,
                "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(), "scaler_state_dict": scaler.state_dict(),
                "config": config, "provenance": provenance, "val_accuracy": val_acc, "val_loss": val_loss,
                "loader_rng": generator.get_state(), "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                "history": history, "best_epoch": best_epoch, "stale": stale,
            }, last)
            if improved:
                promote(last, best)
            reports(output, history)
            atomic_json(output / "metadata.json", {**provenance, "status": "running",
                                                 "epochs_completed": epoch, "best_epoch": best_epoch})
            print(row, flush=True)
        reports(output, history, final=True)
        if (sha256(init) != initial_hash or sha256(settings / "dataset_manifest.csv") != digest
                or sha256(settings / "class_mapping.json") != provenance["mapping_sha256"]):
            raise ValueError("Training source artifact changed")
        if crop_cache and not smoke and read_cache(crop_cache, train_rows, digest)[1] != cache_digest:
            raise ValueError("Training crop inventory changed")
        atomic_json(output / "metadata.json", {
            **provenance, "status": "smoke_complete" if smoke else "complete",
            "epochs_completed": len(history), "best_epoch": best_epoch,
            "best_sha256": sha256(best), "last_sha256": sha256(last),
            "epoch_seconds_total": sum(r["epoch_seconds"] for r in history),
            "peak_torch_cuda_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "Code/configs/classifier_improvement.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--crop-cache", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "outputs/cv_improvement"):
        raise ValueError("Use a distinct experiment directory below outputs/cv_improvement")
    train(load_config(args.config), output, device_name=args.device,
          crop_cache=args.crop_cache, resume=args.resume, smoke=args.smoke)


if __name__ == "__main__":
    main()
