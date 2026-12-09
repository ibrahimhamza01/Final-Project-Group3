"""Noninteractive figures and reproducibly selected review images."""

import json
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from PIL import ImageDraw, ImageOps

from .pipeline_validation import oriented_image, verified_image_bytes
from .reporting import write_csv


def save(fig, directory, name):
    fig.tight_layout()
    fig.savefig(directory / f"{name}.png", dpi=160)
    plt.close(fig)


def bars(directory, name, labels, series, title, axis_label, maximum=None):
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.55), 5.2))
    width = 0.8 / len(series)
    for index, (label, values) in enumerate(series.items()):
        points = [(i - 0.4 + (index + 0.5) * width, value)
                  for i, value in enumerate(values) if value is not None]
        if points:
            x, y = zip(*points)
            ax.bar(x, y, width, label=label)
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set(title=title, ylabel=axis_label, ylim=(0, maximum))
    if ax.get_legend_handles_labels()[0]:
        ax.legend()
    ax.grid(axis="y", alpha=0.2)
    save(fig, directory, name)


def plots(output, comparisons, grouped, paired, timings, records):
    directory = output / "figures"
    directory.mkdir()
    names = [r["configuration"] for r in comparisons]
    bars(directory, "recognition", names, {
        "Top-1 / classified": [r["conditional_top1"] for r in comparisons],
        "Top-1 / all selected": [r["end_to_end_top1"] for r in comparisons],
        "Top-3 / all selected": [r["end_to_end_top3"] for r in comparisons],
    }, "Validation species recognition", "Fraction of photographs", 1)
    bars(directory, "macro_f1", names, {
        "Classified photos": [r["conditional_macro_f1"] for r in comparisons],
        "All selected photos": [r["end_to_end_macro_f1"] for r in comparisons],
    }, "Validation macro F1 across 25 species", "Macro F1", 1)

    crops = [r for r in comparisons if r["threshold"] is not None]
    if crops:
        for key, title in (("per_class", "species"), ("wildlife_group", "wildlife group")):
            series = {}
            labels = list(dict.fromkeys(r["label"] for r in grouped[key]))
            for r in crops:
                name = r["configuration"]
                series[name] = [row["coverage_all_attempted"] for row in grouped[key]
                                if row["configuration"] == name]
            if key == "per_class":
                fig, ax = plt.subplots(figsize=(9, 10))
                width = 0.8 / len(series)
                for i, (name, values) in enumerate(series.items()):
                    ax.barh([j - 0.4 + (i + 0.5) * width for j in range(len(labels))],
                            [value or 0 for value in values], width, label=name)
                ax.set_yticks(range(len(labels)), labels)
                ax.invert_yaxis()
                ax.set(xlim=(0, 1), xlabel="Detected / all selected photos",
                       title="Validation detection coverage by species")
                ax.legend(loc="lower right", fontsize=8)
                save(fig, directory, "coverage_per_class")
            else:
                bars(directory, "coverage_wildlife_group", labels, series,
                     f"Validation detection coverage by {title}", "Detected / all selected photos", 1)

        for field, title, subset in (
            ("threshold", "Detector threshold at zero padding",
             [r for r in crops if r["padding"] == 0]),
            ("padding", "Crop padding at threshold 0.20",
             [r for r in crops if r["threshold"] == 0.20]),
        ):
            if subset:
                subset.sort(key=lambda r: r[field])
                bars(directory, field, [str(r[field]) for r in subset], {
                    "Coverage / all selected": [r["coverage_all_attempted"] for r in subset],
                    "Top-1 / classified": [r["conditional_top1"] for r in subset],
                    "Top-1 / all selected": [r["end_to_end_top1"] for r in subset],
                }, f"Validation • {title}", "Fraction of photographs", 1)

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        distinct = {}
        for r in crops:
            distinct.setdefault(r["threshold"], r["configuration"])
        for threshold, name in sorted(distinct.items()):
            accepted = [d for r in records[name] for d in r["detections"]]
            for ax, field, label in zip(axes, ("confidence", "relative_area"),
                                       ("Detector confidence", "Box area / oriented photo area")):
                values = [d[field] for d in accepted if d[field] is not None]
                if values:
                    ax.hist(values, bins=20, range=(0, 1), histtype="step", label=f"{threshold:.2f}")
                ax.set(xlabel=label, ylabel="Accepted boxes")
        if axes[0].get_legend_handles_labels()[0]:
            axes[0].legend(title="Threshold")
        fig.suptitle("Validation accepted animal detections")
        save(fig, directory, "detector_distributions")

    if paired:
        from .cv_validation_reports import PAIRED_OUTCOMES

        fig, ax = plt.subplots(figsize=(10, 5))
        left = [0] * len(paired)
        for outcome in PAIRED_OUTCOMES:
            values = [r[outcome] for r in paired]
            if any(values):
                ax.barh([r["configuration"] for r in paired], values, left=left,
                        label=outcome.replace("_", " "))
                left = [a + b for a, b in zip(left, values)]
        ax.set(xlabel="Selected photos", title="Validation paired Top-1 outcomes")
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
        save(fig, directory, "paired_outcomes")

    timing = {(r["configuration"], r["component"]): r["median"] for r in timings}
    bars(directory, "latency", names, {
        label: [timing[name, component] for name in names]
        for component, label in (
            ("classifier_ms", "Classifier call"), ("detector_ms", "Detector call"),
            ("standalone_e2e_ms", "Standalone end-to-end"),
            ("component_total_ms", "Component sum estimate"),
        )
    }, "Validation inference latency", "Median milliseconds")


def candidate_examples(experiments, records, limit):
    baseline = next((records[e.id] for e in experiments if e.threshold is None), [])
    full = {r["photo_id"]: r for r in baseline}
    buckets = defaultdict(list)
    for experiment in experiments:
        if experiment.threshold is None and len(experiments) > 1:
            continue
        for r in records[experiment.id]:
            original = full.get(r["photo_id"])
            paired = original and original["status"] == r["status"] == "success"
            categories = []
            if paired:
                outcome = {
                    (True, True): "both_correct", (True, False): "full_only_correct",
                    (False, True): "crop_only_correct", (False, False): "both_incorrect",
                }[original["top1_correct"], r["top1_correct"]]
                categories.append((outcome, 0))
            if r["status"] == "no_detection":
                categories.append(("no_detection", 0))
            if (r["detection_count"] or 0) > 1:
                categories.append(("multiple_detections", -r["detection_count"]))
            if r["primary"]:
                box = r["primary"]
                categories.extend((("small_box", box["relative_area"]),
                                   ("large_box", -box["relative_area"]),
                                   ("low_detector_confidence", box["confidence"])))
            if r["status"] == "success" and not r["top1_correct"]:
                categories.append(("incorrect_high_confidence", -r["confidence"]))
            if experiment.threshold is not None and experiment.padding and r["primary"]:
                categories.append(("padded_crop", r["primary"]["relative_area"]))
            for category, score in categories:
                buckets[category, r["group"]].append((score, r["photo_id"], experiment.id, r))
    for bucket in buckets.values():
        bucket.sort(key=lambda item: item[:3])
    selected, seen = [], set()
    while buckets and len(selected) < limit:
        for key in sorted(buckets):
            bucket = buckets[key]
            while bucket:
                _, photo, experiment, r = bucket.pop(0)
                if photo not in seen:
                    selected.append((key[0], r, full.get(photo)))
                    seen.add(photo)
                    break
            if not bucket:
                del buckets[key]
            if len(selected) == limit:
                break
    return selected


def write_examples(output, root, rows, experiments, records, limit):
    chosen = candidate_examples(experiments, records, limit)
    images, audit = output / "examples", output / "audit"
    images.mkdir()
    audit.mkdir()
    selection = {row["photo_id"]: row for row in rows}
    worksheet = []
    for category, record, baseline in chosen:
        photo = record["photo_id"]
        row = selection[photo]
        directory = images / photo
        directory.mkdir()
        source = oriented_image(verified_image_bytes(root, row))
        source.save(directory / "original.jpg", quality=92)
        annotated = source.copy()
        draw = ImageDraw.Draw(annotated)
        for d in record["detections"]:
            if d["valid"]:
                left, top, right, bottom = d["box"]
                color = "#00fe91" if d["selected"] else "#ffbe34"
                draw.rectangle((left, top, right - 1, bottom - 1), outline=color, width=3)
                draw.text((left + 4, top + 4), f"{d['index']}: {d['confidence']:.3f}",
                          fill=color, stroke_width=1, stroke_fill="black")
        annotated.save(directory / "detections.jpg", quality=92)
        primary = record["primary"]
        if primary:
            source.crop(primary["box"]).save(directory / "crop.jpg", quality=92)
            if record["padding"]:
                source.crop(primary["crop_box"]).save(directory / "padded.jpg", quality=92)
        (directory / "metadata.json").write_text(json.dumps({
            "selection_reason": category, "source": row, "full_image": baseline,
            "experiment": record,
        }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        worksheet.append({
            "photo_id": photo, "configuration": record["configuration"],
            "group": row["group"], "scientific_name": row["scientific_name"],
            "selection_reason": category, "files": f"examples/{photo}",
            "manual_quality": "", "manual_notes": "",
        })

    write_csv(audit / "worksheet.csv",
              ["photo_id", "configuration", "group", "scientific_name", "selection_reason",
               "files", "manual_quality", "manual_notes"], worksheet)
    (audit / "rubric.txt").write_text(
        "Inspect the oriented image, annotated boxes, and crop before reading model predictions.\n"
        "Choose one primary category: valid individual; partial/tight; multiple animals; "
        "excessive background; incorrect object; no visible animal; ambiguous.\n"
        "For no detection, describe visible animal(s) and scene conditions in notes. "
        "Record occlusion, scale, blur, poor lighting, clutter, or camouflage only when visible.\n"
        "This targeted worksheet is qualitative and cannot estimate population rates.\n",
        encoding="utf-8",
    )
    if not worksheet:
        return
    columns = 4
    fig, axes = plt.subplots((len(worksheet) + columns - 1) // columns, columns,
                             figsize=(12, 2.3 * ((len(worksheet) + columns - 1) // columns)),
                             squeeze=False)
    from PIL import Image

    for item, ax in zip(worksheet, axes.flat):
        with Image.open(output / item["files"] / "detections.jpg") as annotated:
            ax.imshow(ImageOps.contain(annotated, (340, 240)))
        ax.set_title(f"{item['photo_id']} · {item['selection_reason'].replace('_', ' ')}", fontsize=8)
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle("Validation review examples • green marks the selected box")
    save(fig, images, "contact_sheet")
