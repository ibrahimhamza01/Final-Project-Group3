#!/usr/bin/env python3
"""Cache alternate training crop coordinates with resumable, per-photo provenance."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageDraw

from predict_image_v2 import DEFAULT_CONFIG, ROOT, load_config, make_detector
from wildquest.classifier.mixed_dataset import cache_path, config_digest, crop_inventory, read_cache
from wildquest.detection.megadetector import read_model_bundle
from wildquest.evaluation.cv_validation_reports import dump, table
from wildquest.evaluation.pipeline_validation import oriented_image, sha256, supervised_image_bytes, supervised_selection


def atomic_json(path, payload):
    temporary = path.with_suffix(".tmp")
    dump(temporary, payload)
    temporary.replace(path)


def detector_identity(settings):
    bundle = (ROOT / settings["bundle"]).resolve()
    if settings["kind"] == "megadetector":
        manifest, model, weights = read_model_bundle(bundle)
        return {"model": model["id"], "revision": bundle.parent.name,
                "sha256": {p.name: sha256(p) for p in (manifest, weights, bundle / "labels.txt")}}
    from wildquest.detection.grounding_dino import MODEL_FILES, PROMPTS, REPOSITORY, REVISION
    return {"model": REPOSITORY, "revision": REVISION, "prompts": list(PROMPTS),
            "sha256": {name: sha256(bundle / name) for name in MODEL_FILES}}


def audit(output, rows, results):
    by_class = {}
    for row in rows:
        record = results[row["photo_id"]]
        if record["eligible"]:
            by_class.setdefault(row["class_id"], row)
    if not by_class:
        return
    grid = Image.new("RGB", (5 * 260, ((len(by_class) + 4) // 5) * 140), "white")
    draw = ImageDraw.Draw(grid)
    entries = []
    for index, row in enumerate(by_class.values()):
        image = oriented_image(supervised_image_bytes(ROOT, row, "train"))
        record = results[row["photo_id"]]
        crop = image.crop(record["primary"]["crop_box"])
        image.thumbnail((125, 112))
        crop.thumbnail((125, 112))
        x, y = (index % 5) * 260, (index // 5) * 140
        grid.paste(image, (x, y))
        grid.paste(crop, (x + 130, y))
        draw.text((x + 2, y + 115), f'{row["common_name"]} {row["photo_id"]}', fill="black")
        entries.append({key: row[key] for key in ("photo_id", "class_id", "group", "common_name", "license")})
    grid.save(output / "audit.jpg")
    table(output / "audit_selection.csv", entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=10, help="Training photos per species, 0 for all")
    parser.add_argument("--device")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "outputs/cv_improvement"):
        raise ValueError("Use an ignored directory below outputs/cv_improvement")
    output.mkdir(parents=True, exist_ok=True)
    (output / "records").mkdir(exist_ok=True)
    # A single writer can resume after an interruption without competing for temporary files.
    import fcntl
    with (output / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = load_config(args.config)
        device = args.device or config["device"]
        rows, _, manifest_hash = supervised_selection(ROOT / "Code/configs", "train", args.samples or None)
        all_rows, _, _ = supervised_selection(ROOT / "Code/configs", "train")
        settings = {"schema": 1, "manifest_sha256": manifest_hash, "detector": config["detector"],
                    "identity": detector_identity(config["detector"]), "device": device,
                    "padding": 0.15, "minimum_confidence": 0.45}
        metadata = {"settings": settings, "digest": config_digest(settings)}
        metadata_path = output / "cache.json"
        if metadata_path.exists():
            if json.loads(metadata_path.read_text()) != metadata:
                raise ValueError("Use a new cache when changing detector or crop settings")
            read_cache(output, all_rows, manifest_hash)
        else:
            atomic_json(metadata_path, metadata)
        detector = make_detector(config["detector"], device)
        results, counts = {}, {}
        started = perf_counter()
        computed, errors = 0, 0
        for row in rows:
            photo = row["photo_id"]
            destination = cache_path(output, photo)
            if destination.exists():
                record = json.loads(destination.read_text())
            else:
                try:
                    source = oriented_image(supervised_image_bytes(ROOT, row, "train"))
                    primary, reason = crop_inventory(source, detector.detect_indexed(source),
                                                     padding=settings["padding"],
                                                     minimum_confidence=settings["minimum_confidence"])
                except Exception as exc:
                    print(f"{photo}: {exc}", file=sys.stderr)
                    errors += 1
                    continue
                computed += 1
                record = {"photo_id": photo, "split": "train", "class_id": int(row["class_id"]),
                          "source_sha256": row["file_sha256"], "source_path": row["local_path"],
                          "oriented_size": source.size, "primary": primary,
                          "crop_size": ([primary["crop_box"][2] - primary["crop_box"][0],
                                         primary["crop_box"][3] - primary["crop_box"][1]] if primary else None),
                          "eligible": reason is None, "exclusion_reason": reason,
                          "config_sha256": metadata["digest"]}
                atomic_json(destination, record)
            results[photo] = record
            counts.setdefault(row["scientific_name"], Counter())[record["exclusion_reason"] or "eligible"] += 1
        atomic_json(output / "summary.json", {
            "selected": len(rows), "computed": computed, "recorded": len(results), "runtime_errors": errors,
            "eligible": sum(r["eligible"] for r in results.values()), "elapsed_seconds": perf_counter() - started,
            "by_species": counts,
        })
        audit(output, [r for r in rows if r["photo_id"] in results], results)
        return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
