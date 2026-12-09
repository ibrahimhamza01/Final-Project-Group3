import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE / "src"), str(CODE / "scripts")]

from train_improved_classifier import load_config, run_epoch, train
from wildquest.classifier.dataset import LEGACY_PREPROCESSING, LETTERBOX_PREPROCESSING, letterbox
from wildquest.classifier.mixed_dataset import FrozenViews, config_digest, crop_inventory, read_cache
from wildquest.classifier.model import build_model
from wildquest.detection import Detection
from wildquest.evaluation.improvement import valid_cached_detections
from wildquest.evaluation.pipeline_validation import REQUIRED_FIELDS
from wildquest.inference.classifier import EfficientNetClassifier


class ImprovementTrainingTests(unittest.TestCase):
    def test_letterbox_keeps_edges_and_centers_neutral_fill(self):
        image = Image.new("RGB", (80, 20), (255, 0, 0))
        result = letterbox(image)
        self.assertEqual(result.size, (224, 224))
        self.assertEqual(result.getpixel((0, 110)), (255, 0, 0))
        self.assertEqual(result.getpixel((0, 0)), (124, 116, 104))

    def test_crop_eligibility_rejects_ambiguous_and_tiny(self):
        source = Image.new("RGB", (200, 160))
        box = Detection("animal", .7, (10, 20, 110, 120))
        self.assertIsNone(crop_inventory(source, [(0, box)])[1])
        self.assertEqual(crop_inventory(source, [(0, box), (1, box)])[1], "ambiguous_multiple_detections")
        tiny = Detection("animal", .7, (10, 20, 30, 50))
        self.assertEqual(crop_inventory(source, [(0, tiny)])[1], "insufficient_crop_geometry")

    def test_validation_views_reject_training_cache(self):
        row = {"split": "val"}
        with self.assertRaisesRegex(ValueError, "only be loaded for the training"):
            FrozenViews(Path("."), [row], "val", LEGACY_PREPROCESSING, crops={})
        with self.assertRaises(ValueError):
            FrozenViews(Path("."), [row], "train", LEGACY_PREPROCESSING)

    def test_crop_cache_rejects_mismatched_inventory(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            settings = {"manifest_sha256": "test", "padding": 0.15}
            (path / "cache.json").write_text(json.dumps({"settings": settings, "digest": config_digest(settings)}))
            (path / "records").mkdir()
            (path / "records" / "9.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Stale or invalid"):
                read_cache(path, [], "test")
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                read_cache(path, [], "different")

    def test_validation_detection_cache_rejects_orientation_and_duplicate_index(self):
        detail = {"index": 8, "box": [0, 0, 4, 4], "confidence": .4, "valid": True}
        record = {"oriented_size": [10, 10], "detections": [detail], "detection_count": 1}
        self.assertEqual(valid_cached_detections(record, (10, 10)), [(8, Detection("animal", .4, (0, 0, 4, 4)))])
        with self.assertRaisesRegex(ValueError, "orientations"):
            valid_cached_detections(record, (10, 9))
        with self.assertRaisesRegex(ValueError, "Invalid cached detection"):
            valid_cached_detections({**record, "detections": [detail, detail], "detection_count": 2}, (10, 10))

    def test_synthetic_checkpoint_continuation_and_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = root / "Code/configs"
            settings.mkdir(parents=True)
            mapping = (CODE / "configs/class_mapping.json").read_text()
            species = json.loads(mapping)["id_to_label"]["0"]
            (settings / "class_mapping.json").write_text(mapping)
            rows = []
            for i, split in enumerate(("train", "train", "val", "val", "test"), 1):
                local = f"data/raw/images/{split}/00/{i}.png"
                image = root / local
                image.parent.mkdir(parents=True, exist_ok=True)
                if split != "test":
                    Image.new("RGB", (96, 88), (i * 25, 1, 2)).save(image)
                checksum = hashlib.sha256(image.read_bytes()).hexdigest() if split != "test" else "0" * 64
                rows.append(dict.fromkeys(REQUIRED_FIELDS, "") | {
                    "split": split, "class_id": "0", "scientific_name": species, "common_name": "Mallard",
                    "group": "Bird", "local_path": local, "extension": "png", "photo_id": str(i),
                    "file_sha256": checksum,
                })
            manifest = settings / "dataset_manifest.csv"
            with manifest.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=sorted(REQUIRED_FIELDS))
                writer.writeheader()
                writer.writerows(rows)
            digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
            (settings / "dataset_manifest.sha256").write_text(f"{digest}  dataset_manifest.csv\n")
            torch.set_num_threads(2)
            initial = build_model(pretrained=False)
            checkpoint = root / "initial.pt"
            torch.save({"model_state_dict": initial.state_dict(), "manifest_sha256": digest,
                        "class_mapping": json.loads(mapping)}, checkpoint)
            config = load_config(CODE / "configs/classifier_improvement.json")
            config.update(initial_checkpoint=str(checkpoint), epochs=2, num_workers=0,
                          preprocessing=LETTERBOX_PREPROCESSING)
            with patch("train_improved_classifier.ROOT", root), patch(
                    "wildquest.inference.classifier._CONFIG_DIR", settings), patch(
                    "train_improved_classifier.partition", return_value="development"):
                calls = 0
                def interrupted_epoch(*args, **kwargs):
                    nonlocal calls
                    calls += 1
                    if calls == 3:
                        raise KeyboardInterrupt
                    return run_epoch(*args, **kwargs)

                with patch("train_improved_classifier.run_epoch", side_effect=interrupted_epoch):
                    with self.assertRaises(KeyboardInterrupt):
                        train(config, root / "run", device_name="cpu")
                train(config, root / "run", device_name="cpu", resume=True)
                train(config, root / "reference", device_name="cpu")
                actual = torch.load(root / "run/last.pt", weights_only=True)["model_state_dict"]
                expected = torch.load(root / "reference/last.pt", weights_only=True)["model_state_dict"]
                for name in actual:
                    torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)
                adapter = EfficientNetClassifier(root / "run/best.pt")
                self.assertEqual(adapter.preprocessing, LETTERBOX_PREPROCESSING)
                self.assertFalse(torch.equal(initial.classifier[1].weight, adapter._model.classifier[1].weight))
                torch.testing.assert_close(initial.features[0][1].running_mean, adapter._model.features[0][1].running_mean)
                with self.assertRaisesRegex(ValueError, "class mapping"):
                    changed = dict(json.loads(mapping))
                    changed["label_to_id"] = {}
                    torch.save({"model_state_dict": initial.state_dict(), "manifest_sha256": digest,
                                "class_mapping": changed}, checkpoint)
                    EfficientNetClassifier(checkpoint)
            self.assertEqual(json.loads((root / "run/metadata.json").read_text())["epochs_completed"], 2)
