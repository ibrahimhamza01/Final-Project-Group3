"""Report-ready figures for final evaluation (matplotlib, 200 dpi PNG).

Every figure names its dataset split in the title and states what each axis measures.
Species are labeled with the frozen scientific names.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence

DPI = 200
COLORS = {"precision": "#4C72B0", "recall": "#DD8452", "f1": "#55A868",
          "correct": "#55A868", "incorrect": "#C44E52", "first": "#4C72B0", "second": "#DD8452"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.bbox": "tight"})
    return plt


def _save(fig, path):
    fig.savefig(path, dpi=DPI)
    import matplotlib.pyplot as plt
    plt.close(fig)


def per_class_chart(path, per_class: Sequence[dict], split_label: str):
    plt = _plt()
    rows = sorted((r for r in per_class if r["support"]), key=lambda r: r["f1"])
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(rows) + 1.6))
    height = 0.27
    ys = range(len(rows))
    for offset, key in ((-height, "precision"), (0, "recall"), (height, "f1")):
        ax.barh([y + offset for y in ys], [r[key] for r in rows], height=height,
                color=COLORS[key], label=key.capitalize() if key != "f1" else "F1")
    ax.set_yticks(list(ys), [r["scientific_name"] for r in rows], fontstyle="italic")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Score (precision = TP / predicted, recall = TP / true, F1 = harmonic mean)")
    ax.set_title(f"Per-species precision, recall and F1 — {split_label}", pad=28)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    _save(fig, path)


def strongest_weakest_chart(path, strongest, weakest, split_label: str):
    plt = _plt()
    rows = list(weakest)[::-1] + list(strongest)[::-1]
    names = [r["scientific_name"] for r in rows]
    colors = [COLORS["incorrect"]] * len(weakest) + [COLORS["correct"]] * len(strongest)
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(rows) + 1.4))
    ax.barh(range(len(rows)), [r["f1"] for r in rows], color=colors)
    for y, r in enumerate(rows):
        ax.text(r["f1"] + 0.01, y, f"{r['f1']:.2f} (n={r['support']})", va="center", fontsize=8)
    ax.set_xlim(0, 1.15)
    ax.set_yticks(range(len(rows)), names, fontstyle="italic")
    ax.set_xlabel("F1 score")
    ax.set_title(f"Strongest (green) and weakest (red) species by F1 — {split_label}")
    _save(fig, path)


def top_confusions_chart(path, confusions, split_label: str, limit: int = 10):
    plt = _plt()
    rows = list(confusions)[:limit][::-1]
    fig, ax = plt.subplots(figsize=(9, 0.42 * max(len(rows), 1) + 1.4))
    if rows:
        labels = [f"{r['true_species']} → {r['predicted_species']}" for r in rows]
        ax.barh(labels, [r["count"] for r in rows], color=COLORS["incorrect"])
        for y, r in enumerate(rows):
            ax.text(r["count"], y, f" {r['count']} ({r['share_of_true_class']:.0%} of true class)",
                    va="center", fontsize=8)
        ax.set_xlim(0, max(r["count"] for r in rows) * 1.35)
    else:
        ax.text(0.5, 0.5, "No misclassifications", ha="center", transform=ax.transAxes)
    ax.set_xlabel("Number of images (true species → predicted species)")
    ax.set_title(f"Most common misclassifications — {split_label}")
    _save(fig, path)


def confidence_chart(path, records, split_label: str, threshold: float | None):
    plt = _plt()
    bins = [i / 20 for i in range(21)]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for correct, label in ((True, "Correct"), (False, "Incorrect")):
        values = [r["confidence"] for r in records if r["correct"] == correct
                  and r["confidence"] is not None]
        ax.hist(values, bins=bins, alpha=0.65, label=f"{label} (n={len(values)})",
                color=COLORS["correct" if correct else "incorrect"])
    if threshold is not None:
        ax.axvline(threshold, color="black", linestyle="--", label=f"Supplied threshold {threshold:.2f}")
    ax.set_xlabel("Predicted-class confidence (softmax probability)")
    ax.set_ylabel("Images")
    ax.set_title(f"Confidence of correct and incorrect predictions — {split_label}")
    ax.legend(frameon=False)
    _save(fig, path)


def latency_chart(path, latencies: Sequence[float], split_label: str, source: str):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.hist(latencies, bins=40, color=COLORS["first"])
    ax.set_xlabel("Elapsed time per image (ms)")
    ax.set_ylabel("Images")
    ax.set_title(f"{split_label}\n{source}", wrap=True)
    _save(fig, path)


def read_training_history(path) -> list[dict]:
    """Read history.csv from train_classifier.py. Missing columns raise; nothing is invented."""
    with Path(path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    needed = {"epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy"}
    if not rows or not needed.issubset(rows[0]):
        raise ValueError(f"{path} must be a training history.csv with columns {sorted(needed)}")
    return rows


def training_curves_chart(path, history: Sequence[dict]):
    plt = _plt()
    epochs = [int(r["epoch"]) for r in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, label in ((axes[0], "loss", "Cross-entropy loss"),
                              (axes[1], "accuracy", "Top-1 accuracy")):
        ax.plot(epochs, [float(r[f"train_{metric}"]) for r in history], "o-", label="Training")
        ax.plot(epochs, [float(r[f"val_{metric}"]) for r in history], "s-", label="Validation")
        stages = [r.get("stage") for r in history]
        for i in range(1, len(stages)):
            if stages[i] != stages[i - 1]:
                ax.axvline(epochs[i] - 0.5, color="gray", linestyle=":", label="Stage change")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.legend(frameon=False)
    fig.suptitle("EfficientNet-B0 training history (train and validation splits only)")
    _save(fig, path)


def example_grid(path, examples: Sequence[dict], title: str, example_image) -> bool:
    """Contact sheet loaded through the same authorized byte reader used for inference."""
    if not examples:
        return False
    plt = _plt()
    columns = min(4, len(examples))
    rows = (len(examples) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(3.4 * columns, 3.9 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, example in zip(axes.flat, examples):
        with example_image(example["sample_id"]) as image:
            image.thumbnail((512, 512))
            ax.imshow(image)
        confidence = example["confidence"]
        score = "" if confidence is None else f" ({confidence:.2f})"
        ax.set_title(f"True: {example['true_species']}\nPred: {example['predicted_species']}"
                     f"{score}", fontsize=8)
        ax.text(0.5, -0.04, example["attribution"], transform=ax.transAxes, ha="center",
                va="top", fontsize=6, wrap=True)
    fig.suptitle(title)
    _save(fig, path)
    return True


def split_figures(run_dir, report: dict, examples: dict, *, example_image=None,
                  training_history=None) -> list[str]:
    run_dir = Path(run_dir)
    summary, label = report["summary"], report["summary"]["split_label"]
    conditional_label = f"{label}, successful predictions"
    names = []
    if report["records"]:
        names += ["per_class_metrics.png", "strongest_weakest.png", "top_confusions.png"]
        per_class_chart(run_dir / names[0], report["per_class"], conditional_label)
        strongest_weakest_chart(run_dir / names[1], summary["strongest_classes"],
                                summary["weakest_classes"], conditional_label)
        top_confusions_chart(run_dir / names[2], summary["top_confusions"], conditional_label)
    if summary["confidence"]:
        threshold = (summary["threshold_report"] or {}).get("threshold")
        confidence_chart(run_dir / "confidence_histogram.png", report["records"], conditional_label, threshold)
        names.append("confidence_histogram.png")
    latencies = [r["latency_ms"] for r in report["latency_records"] if r["latency_ms"] is not None]
    if latencies:
        latency_chart(run_dir / "latency_histogram.png", latencies, label, summary["latency_ms"]["source"])
        names.append("latency_histogram.png")
    if training_history:
        training_curves_chart(run_dir / "training_curves.png", read_training_history(training_history))
        names.append("training_curves.png")
    if example_image is not None:
        for kind, heading in (("correct", "Representative correct predictions"),
                              ("incorrect", "Highest-confidence incorrect predictions")):
            name = f"examples_{kind}.png"
            if example_grid(run_dir / name, examples[kind], f"{heading} — {label}", example_image):
                names.append(name)
    return names


def comparison_figures(output_dir, comparison: dict) -> list[str]:
    plt = _plt()
    output_dir = Path(output_dir)
    first, second = comparison["first"]["label"], comparison["second"]["label"]

    metrics = [r for r in comparison["overall"]
               if r["metric"] in ("conditional_top1_accuracy", "conditional_macro_f1",
                                  "all_attempt_top1_recognition_accuracy", "all_attempt_macro_f1")
               and r["first"] is not None and r["second"] is not None]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    xs = range(len(metrics))
    for offset, key, label in ((-0.2, "first", first), (0.2, "second", second)):
        bars = ax.bar([x + offset for x in xs], [r[key] for r in metrics], width=0.4,
                      label=label, color=COLORS[key])
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
    labels = {"conditional_top1_accuracy": "Conditional\nTop-1",
              "conditional_macro_f1": "Conditional\nmacro F1",
              "all_attempt_top1_recognition_accuracy": "All-attempt\nTop-1",
              "all_attempt_macro_f1": "All-attempt\nmacro F1"}
    ax.set_xticks(list(xs), [labels[r["metric"]] for r in metrics])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title(f"Overall metrics: {first} vs {second} (reported separately)", pad=28)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    _save(fig, output_dir / "comparison_overall.png")

    rows = sorted(comparison["per_class"], key=lambda r: r["f1_difference"])
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(rows) + 1.6))
    for y, r in enumerate(rows):
        ax.plot([r["f1_first"], r["f1_second"]], [y, y], color="#999999", zorder=1)
    ax.scatter([r["f1_first"] for r in rows], range(len(rows)), color=COLORS["first"],
               label=first, zorder=2)
    ax.scatter([r["f1_second"] for r in rows], range(len(rows)), color=COLORS["second"],
               label=second, zorder=2)
    ax.set_yticks(range(len(rows)), [r["scientific_name"] + (" *" if r["low_support"] else "")
                                     for r in rows], fontstyle="italic")
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("F1 score (sorted by change; * = low support)")
    ax.set_title(f"All-attempt per-species F1: {first} vs {second}", pad=28)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    _save(fig, output_dir / "comparison_per_class_f1.png")
    return ["comparison_overall.png", "comparison_per_class_f1.png"]


def reliability_chart(path, bins, ece, split_label):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 5))
    ax.plot([0, 1], [0, 1], "--", color="#999999", label="Perfect calibration")
    occupied = [b for b in bins if b["count"]]
    if occupied:
        peak = max(b["count"] for b in occupied)
        ax.scatter([b["mean_confidence"] for b in occupied], [b["observed_accuracy"] for b in occupied],
                   s=[20 + 180 * b["count"] / peak for b in occupied], color=COLORS["first"],
                   alpha=0.8, label=f"Occupied bins (ECE {ece:.4f})")
    else:
        ax.text(0.5, 0.3, "No selected predictions", ha="center")
    ax.set(xlim=(0, 1.02), ylim=(0, 1.02), xlabel="Mean calibrated Top-1 confidence",
           ylabel="Observed Top-1 accuracy", title=f"Top-label reliability · {split_label}")
    ax.legend(loc="upper left", frameon=False)
    _save(fig, path)


def v2_failure_chart(path, stages, split_label):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    if stages:
        bars = ax.barh([s["stage"] for s in stages], [s["images"] for s in stages], color=COLORS["first"])
        ax.bar_label(bars, padding=4)
        ax.set_xlim(0, max(s["images"] for s in stages) * 1.15)
    else:
        ax.text(0.5, 0.5, "No stage errors", transform=ax.transAxes, ha="center")
        ax.set_yticks([])
    ax.set(xlabel="Attempted images with at least one error at the stage",
           title=f"Stage failures · {split_label}")
    _save(fig, path)


def v2_confusion_chart(path, matrix, species, extra_columns, split_label, labels):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(11, 8.5))
    counts = [list(row) + list(extra) for row, extra in zip(matrix, zip(*extra_columns), strict=True)]
    shares = [[n / sum(row) if sum(row) else 0 for n in row] for row in counts]
    chart = ax.imshow(shares, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    fig.colorbar(chart, ax=ax, label="Share of true-class support")
    for i, row in enumerate(counts):
        for j, count in enumerate(row):
            if count:
                ax.text(j, i, str(count), ha="center", va="center", fontsize=6,
                        color="white" if shares[i][j] > .6 else "#202020")
    ax.set_yticks(range(len(species)), species, fontsize=8, fontstyle="italic")
    ax.set_xticks(range(len(counts[0])), [*(f"{i:02d}" for i in range(len(species))), *labels],
                  rotation=55, fontsize=7)
    title = "Abstention-aware" if len(labels) == 2 else "Raw all-attempt"
    ax.set(xlabel="Predicted class ID or outcome", ylabel="True species",
           title=f"{title} confusion matrix · {split_label}")
    _save(fig, path)
