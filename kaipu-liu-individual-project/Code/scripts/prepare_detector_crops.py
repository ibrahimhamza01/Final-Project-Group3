#!/usr/bin/env python3
"""Generate cached MegaDetector crops for the frozen train split only."""

import argparse
import csv
import os
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Code/src"))

from wildquest.detection import (
    MegaDetector,
    box_area_ratio,
    box_iou,
    crop_animal,
    prepare_image,
)
from wildquest.detection.megadetector import MODEL_ID, read_model_bundle


def filter_detections(detections, size, *, min_area_ratio=0.005, nms_iou=0.50):
    """Filter tiny boxes and suppress overlapping duplicates."""
    kept_area = [
        det for det in detections
        if box_area_ratio(det.box, size) >= min_area_ratio
    ]
    kept = []
    for det in sorted(kept_area, key=lambda d: -d.confidence):
        if any(box_iou(prev.box, det.box) >= nms_iou for prev in kept):
            continue
        kept.append(det)
    return kept


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-bundle", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/detection/train_crops_p015")
    parser.add_argument("--threshold", type=float, default=0.20)
    parser.add_argument("--padding", type=float, default=0.15)
    parser.add_argument("--min-area-ratio", type=float, default=0.005)
    parser.add_argument("--nms-iou", type=float, default=0.50)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    bundle = args.model_bundle if args.model_bundle.is_absolute() else (ROOT / args.model_bundle)
    read_model_bundle(bundle)
    os.environ["SPARROW_ENGINE_MODEL_DIR"] = str(bundle.parent)
    os.environ["SPARROW_ENGINE_DEVICE"] = args.device

    import sparrow_engine
    sparrow_engine.init(device=args.device, model_dir=str(bundle.parent))
    detector = MegaDetector(confidence_threshold=args.threshold)

    manifest_path = ROOT / "Code/configs/dataset_manifest.csv"
    with manifest_path.open(newline="", encoding="utf-8") as file:
        train_rows = [row for row in csv.DictReader(file) if row["split"] == "train"]
    if args.limit is not None:
        train_rows = train_rows[:args.limit]

    out_dir = args.output_dir if args.output_dir.is_absolute() else (ROOT / args.output_dir)
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "train_crops.csv"

    records = []
    detected_count = 0
    for idx, row in enumerate(train_rows, start=1):
        local_path = row["local_path"]
        src_path = ROOT / local_path
        class_id = f"{int(row['class_id']):02d}"
        photo_id = row["photo_id"]
        crop_rel = Path("crops") / class_id / f"{photo_id}.jpg"
        crop_abs = out_dir / crop_rel

        if crop_abs.is_file():
            records.append(dict(
                local_path=local_path,
                crop_path=str(crop_abs.relative_to(ROOT)),
                detector_confidence="",
                box_area_ratio="",
            ))
            detected_count += 1
            continue

        source = prepare_image(src_path)
        detections = filter_detections(
            detector.detect(source),
            source.size,
            min_area_ratio=args.min_area_ratio,
            nms_iou=args.nms_iou,
        )
        if detections:
            best = detections[0]
            crop = crop_animal(source, best.box, padding=args.padding)
            if crop is not None and crop.width > 0 and crop.height > 0:
                crop_abs.parent.mkdir(parents=True, exist_ok=True)
                crop.save(crop_abs, format="JPEG", quality=95)
                records.append(dict(
                    local_path=local_path,
                    crop_path=str(crop_abs.relative_to(ROOT)),
                    detector_confidence=f"{best.confidence:.6f}",
                    box_area_ratio=f"{box_area_ratio(best.box, source.size):.6f}",
                ))
                detected_count += 1

        if idx % 200 == 0 or idx == len(train_rows):
            print(f"[{idx}/{len(train_rows)}] cached_crops={detected_count}", flush=True)

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=("local_path", "crop_path", "detector_confidence", "box_area_ratio"),
        )
        writer.writeheader()
        writer.writerows(records)
    print(f"Wrote {len(records)} crop records to {csv_path} (model={MODEL_ID})", flush=True)


if __name__ == "__main__":
    main()
