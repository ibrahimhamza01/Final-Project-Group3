"""Verify received files and reconcile the author's summary against run records."""

import argparse
import csv
import json
import re
from pathlib import Path

from PIL import Image

from review import CODE, RECEIVED, ROOT, checkpoint, sha256, write_json
from experiments.classifier_improvement.model.artifacts import resolve_artifact
from experiments.classifier_improvement.model.dataset import frozen_species


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def audit(run, species, summary):
    path, digest = checkpoint(run)
    folder = path.parent
    payload, info = resolve_artifact(path, species, digest)
    config = json.loads((folder / "config.json").read_text())
    metrics = json.loads((folder / "metrics.json").read_text())
    benchmark = json.loads((folder / "benchmark.json").read_text())
    provenance = info["author_provenance"]
    history = read_csv(folder / "history.csv")
    best = max(history, key=lambda r: float(r["val_top1"]))
    epoch = int(best["epoch"])
    if (payload["config"] != config or not 1 <= epoch <= len(history)
            or [int(r["epoch"]) for r in history] != list(range(1, len(history) + 1))
            or payload["epoch"] != epoch or payload["best_epoch"] != epoch
            or float(best["val_top1"]) != round(payload["best_val_top1"], 6)):
        raise ValueError(f"Configuration or best epoch disagrees with training history: {run}")
    for a, b in zip(payload["history"], history[:epoch], strict=True):
        if a.keys() != b.keys() or any(float(a[k]) != float(b[k]) for k in a):
            raise ValueError(f"Checkpoint and exported epoch history disagree: {run}")

    log = next(folder.glob("*.log")).read_text()
    epochs = re.findall(
        r"Epoch (\d+)/\d+ \| train_loss=([\d.]+) train_acc=([\d.]+)% \| "
        r"val_dev_loss=([\d.]+) val_dev_top1=([\d.]+)% val_dev_top3=([\d.]+)% \| ([\d.]+)s", log,
    )
    tolerances = (0, .000051, .0051, .000051, .0051, .0051, .0551)
    keys = ("epoch", "train_loss", "train_acc", "val_loss", "val_top1", "val_top3", "epoch_seconds")
    for logged, recorded in zip(epochs, history, strict=True):
        expected = [float(recorded[k]) * (100 if k in {"train_acc", "val_top1", "val_top3"} else 1) for k in keys]
        if any(abs(float(l) - r) > t for l, r, t in zip(logged, expected, tolerances, strict=True)):
            raise ValueError(f"Logged epoch values contradict history: {run}")
    stop = len(history)
    patience = config["early_stopping_patience"]
    run_ended_correctly = (
        (stop == config["epochs"] or stop == epoch + patience)
        and re.search(r"Training complete in ([\d.]+)s", log) is not None
    )
    if not run_ended_correctly:
        raise ValueError(f"Unexpected run termination or duration: {run}")

    aggregate = metrics["all_validation"]
    line = {
        "arch": config["arch"], "image_size": str(config["image_size"]),
        "dev_top1": f'{metrics["development"]["top1"]:.2%}'.rstrip("%"),
        "cmp_top1": f'{metrics["comparison"]["top1"]:.2%}'.rstrip("%"),
        "all_top1": f'{aggregate["top1"]:.2%}'.rstrip("%"),
        "all_top3": f'{aggregate["top3"]:.2%}'.rstrip("%"),
        "all_macro_f1": f'{aggregate["macro_f1"]:.4f}',
        "fitted_temp": f'{metrics["fitted_temperature_dev"]:.2f}',
        "cal_ece": f'{aggregate["calibrated_ece"]:.4f}',
        "acc_at_065": f'{aggregate["cutoffs"]["0.65"]["accepted_accuracy"]:.2%}'.rstrip("%"),
        "cov_at_065": f'{aggregate["cutoffs"]["0.65"]["coverage"]:.2%}'.rstrip("%"),
        "median_ms": f'{benchmark["median_ms"]:.2f}', "p95_ms": f'{benchmark["p95_ms"]:.2f}',
        "params": str(benchmark["parameter_count"]), "checkpoint_mb": f'{benchmark["checkpoint_mb"]:.2f}',
    }
    for group in ("amphibian", "bird", "mammal", "reptile"):
        line[f"{group}_top1"] = f'{aggregate["groups"][group.title()]["top1"]:.2%}'.rstrip("%")
    discrepancies = {key: {"summary": summary[key], "details": value}
                     for key, value in line.items() if summary[key] != value}
    for filename in ("learning_curves.png", "confusion_matrix.png", "calibration_plot.png"):
        with Image.open(folder / filename) as image:
            image.verify()
    return {
        "inference": info, "config": config, "benchmark": benchmark, "training_epochs": stop,
        "best_history_row": best, "last_history_row": history[-1], "history_matches_checkpoint_through_epoch": epoch,
        "last_checkpoint_available": (folder / "last.pt").is_file(), "summary_discrepancies": discrepancies,
        "history_epoch_seconds_sum": round(sum(float(h["epoch_seconds"]) for h in history), 2),
        "recorded_training_seconds": provenance["training_seconds"],
        "artifacts": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)}
                      for p in sorted(folder.iterdir()) if p.is_file()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    table = read_csv(Path(__file__).parent / "results/comparison.csv")
    summaries = {row["run_id"]: row for row in table}
    species = frozen_species(CODE / "configs")
    write_json(args.output, {run: audit(run, species, summaries[run]) for run in RECEIVED})


if __name__ == "__main__":
    main()
