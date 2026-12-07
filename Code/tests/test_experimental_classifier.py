"""Synthetic unit tests for Issue #32 experimental classifier."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "Code" / "experiments" / "classifier_improvement"
SRC_DIR = ROOT / "Code" / "src"
for _p in (str(ROOT / "Code"), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.classifier_improvement.evaluate import compute_ece, fit_temperature
from experiments.classifier_improvement.model.architecture import build_experimental_model, split_param_groups
from experiments.classifier_improvement.model.artifacts import FROZEN_TRAINING, RECIPE
from experiments.classifier_improvement.model.dataset import WildQuestImageDataset, frozen_species
from experiments.classifier_improvement.model.transforms import apply_mixup_cutmix, build_eval_transform, build_train_transform
from experiments.classifier_improvement.predict import ExperimentalClassifier
from experiments.classifier_improvement.train import (
    finish_checkpoint_write, restore_rng, rng_state, run_training, save_checkpoint_pair, validate_config,
)
from wildquest.detection import Detection
from wildquest.evaluation.pipeline_validation import sha256
from wildquest.inference.adaptive import AdaptivePipeline, AdaptivePolicy, calibrated_result, rank_probabilities


class ExperimentalClassifierTests(unittest.TestCase):
    def test_build_models_and_param_groups(self) -> None:
        for arch in ("convnext_tiny", "efficientnet_v2_s", "swin_s"):
            model, meta = build_experimental_model(arch, num_classes=25, pretrained=False)
            self.assertEqual(meta["num_classes"], 25)
            x = torch.randn(2, 3, 64, 64)
            out = model(x)
            self.assertEqual(tuple(out.shape), (2, 25))

        conv_model, conv_meta = build_experimental_model("convnext_tiny", num_classes=25, pretrained=False)
        groups = split_param_groups(
            conv_model,
            head_lr=3e-4,
            backbone_lr=1e-4,
            weight_decay=0.05,
            head_prefix=conv_meta["head_prefix"].split(".")[0],
        )
        self.assertEqual(len(groups), 4)
        self.assertEqual({g["weight_decay"] for g in groups}, {0.0, 0.05})

    def test_transforms_and_mixup_cutmix(self) -> None:
        img = Image.new("RGB", (120, 90), color=(30, 120, 60))
        train_t = build_train_transform(64)(img)
        eval_t = build_eval_transform(64)(img)
        self.assertEqual(tuple(train_t.shape), (3, 64, 64))
        self.assertEqual(tuple(eval_t.shape), (3, 64, 64))

        batch = torch.randn(4, 3, 64, 64)
        targets = torch.tensor([0, 5, 12, 24])
        mixed_x, soft_y = apply_mixup_cutmix(
            batch, targets, num_classes=25, mixup_alpha=0.2, cutmix_alpha=0.5, mix_prob=1.0, label_smoothing=0.1
        )
        self.assertEqual(tuple(mixed_x.shape), (4, 3, 64, 64))
        self.assertEqual(tuple(soft_y.shape), (4, 25))
        self.assertTrue(torch.allclose(soft_y.sum(dim=1), torch.ones(4), atol=1e-5))

    @classmethod
    def setUpClass(cls):
        cls.species = frozen_species(ROOT / "Code/configs")
        cls.mini_config = {"arch": "efficientnet_b0", "num_classes": 25, "image_size": 64,
                           "eval_crop_pct": .875, "drop_path_rate": 0.0, "dropout": 0.0}
        model, _ = build_experimental_model("efficientnet_b0", pretrained=False)
        cls.payload = {**cls.mini_config, "config": cls.mini_config, "species": list(cls.species),
                       "dataset": FROZEN_TRAINING, "preprocessing": RECIPE,
                       "model_state_dict": model.state_dict()}

    def classifier(self, folder, **changes):
        path = Path(folder) / "best.pt"
        torch.save(self.payload | changes, path)
        return ExperimentalClassifier(path, device="cpu", temperature=2, checkpoint_sha256=sha256(path))

    def test_experimental_classifier_inference_and_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            clf = self.classifier(tmp)
            img = Image.new("RGB", (100, 80), color=(90, 70, 50))
            raw = clf.predict_probabilities(img)
            calibrated = clf.predict(img)
            self.assertEqual(len(raw.probabilities), 25)
            self.assertAlmostEqual(sum(raw.probabilities), 1.0, places=6)
            self.assertEqual(len(raw.classification.top3), 3)
            self.assertEqual(raw.classification.primary.scientific_name,
                             self.species[raw.classification.primary.class_id])
            expected = calibrated_result(raw, 2)
            np.testing.assert_allclose(calibrated.probabilities, expected.probabilities, atol=1e-7)
            for bad in (0, -1, float("inf"), float("nan"), True):
                with self.subTest(temperature=bad), self.assertRaisesRegex(ValueError, "finite positive"):
                    clf.predict(img, temperature=bad)

    def test_corrupt_checkpoint_and_wrong_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "best.pt"
            path.write_bytes(b"not a valid checkpoint")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                ExperimentalClassifier(path, checkpoint_sha256="0" * 64)
            with self.assertRaisesRegex(ValueError, "Cannot load experimental checkpoint"):
                ExperimentalClassifier(path, checkpoint_sha256=sha256(path))

    def test_wrong_species_class_count_metadata_and_state_fail_closed(self):
        invalid = (
            ("species order", {"species": list(reversed(self.species))}),
            ("25 classes", {"num_classes": 24, "config": self.mini_config | {"num_classes": 24}}),
            ("frozen dataset provenance", {"dataset": None}),
            ("preprocessing metadata", {"eval_crop_pct": .9}),
            ("Incompatible experimental model state", {"model_state_dict": {"bad": torch.zeros(25)}}),
        )
        with tempfile.TemporaryDirectory() as tmp:
            for error, change in invalid:
                with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                    self.classifier(tmp, **change)

    def test_verified_dataset_rejects_alteration_unsafe_paths_and_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            relative = "data/raw/images/val/00/12.jpg"
            image = root / relative
            image.parent.mkdir(parents=True)
            Image.new("RGB", (20, 20)).save(image)
            digest = sha256(image)
            row = {"split": "val", "local_path": relative, "file_sha256": digest,
                   "class_id": "0", "photo_id": "12", "extension": "jpg"}
            transform = build_eval_transform(16)
            self.assertEqual(WildQuestImageDataset(root, [row], transform)[0][1], 0)
            with self.assertRaisesRegex(ValueError, "split"):
                WildQuestImageDataset(root, [row | {"split": "test"}], transform)
            with self.assertRaisesRegex(ValueError, "[Uu]nsafe"):
                WildQuestImageDataset(root, [row | {"local_path": "/tmp/12.jpg"}], transform)[0]
            image.write_bytes(b"altered")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                WildQuestImageDataset(root, [row], transform)[0]
            target = root / "target.jpg"
            image.rename(target)
            image.symlink_to(target)
            with self.assertRaises(OSError):
                WildQuestImageDataset(root, [row], transform)[0]

    def test_v2_fusion_calibrates_only_once_and_preserves_verification(self):
        image = Image.new("RGB", (100, 80))
        full = rank_probabilities([.55, .30, .15] + [0.] * 22, self.species)
        crop = rank_probabilities([.10, .65, .25] + [0.] * 22, self.species)

        class Detector:
            items = [(5, Detection("animal", .8, (4, 4, 30, 48)))]

            def detect_indexed(self, pixels):
                return self.items

        with tempfile.TemporaryDirectory() as tmp:
            clf = self.classifier(tmp)
            detector = Detector()
            pipeline = AdaptivePipeline(clf, clf.species, detector, AdaptivePolicy(
                temperature_by_source={"full_image": 2, "crop": 3, "fusion": .75}))
            real = pipeline.predict(image).to_dict()
            self.assertFalse(real["errors"])
            with patch.object(clf, "predict_probabilities", side_effect=[full, crop]):
                result = pipeline.predict(image).to_dict()
            expected = rank_probabilities([(a + b) / 2 for a, b in zip(full.probabilities, crop.probabilities)],
                                          clf.species)
            expected = calibrated_result(expected, .75)
            localized = result["localized"][0]
            self.assertEqual(localized["source"], "fusion")
            np.testing.assert_allclose(localized["classification"]["probabilities"], expected.probabilities)

            detector.items.append((9, Detection("animal", .7, (40, 4, 70, 48))))
            with patch.object(clf, "predict_probabilities", side_effect=[full, crop, full]):
                multi = pipeline.predict(image).to_dict()
            self.assertEqual([(e["source"], e["detection_id"]) for e in multi["localized"]],
                             [("crop", "animal-5"), ("crop", "animal-9")])
            np.testing.assert_allclose(multi["localized"][0]["classification"]["probabilities"],
                                       calibrated_result(crop, 3).probabilities)
            detector.items.clear()
            with patch.object(clf, "predict_probabilities", return_value=full):
                zero = pipeline.predict(image).to_dict()
            self.assertEqual(zero["status"], "no_detection")
            self.assertFalse(zero["localized"])
            self.assertIsNone(zero["whole_image"]["detection_id"])
            for response in (real, result, multi, zero):
                for evidence in [response["whole_image"], *response["localized"]]:
                    self.assertEqual(evidence["verification_status"], "pending_review")
                    self.assertIs(evidence["automatic_xp_eligible"], False)

    def test_invalid_probability_vectors_and_logits(self):
        for vector in ([.04] * 24, [float("nan")] + [.04] * 24, [.1] * 25,
                       [-.1, .2, .9] + [0.] * 22):
            with self.subTest(vector=vector), self.assertRaisesRegex(ValueError, "probability vector"):
                rank_probabilities(vector, self.species)
        with tempfile.TemporaryDirectory() as tmp:
            clf = self.classifier(tmp)
            with patch.object(clf._model, "forward", return_value=torch.full((1, 25), float("nan"))):
                with self.assertRaisesRegex(ValueError, "finite batch"):
                    clf.predict_probabilities(Image.new("RGB", (64, 64)))

    def test_training_configuration_run_directory_and_rng_round_trip(self):
        config = json.loads((EXP_DIR / "configs/efficientnet_b0_224_recipe.json").read_text())
        validate_config(config)
        for change in ({"run_id": "../escape"}, {"seed": True}, {"mix_prob": float("nan")},
                       {"mixup_alpha": 0, "cutmix_alpha": 0}, {"epochs": 0}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_config(config | change)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileExistsError):
                run_training(config, Path(tmp), device_name="cpu")
            with self.assertRaisesRegex(ValueError, "requires a last.pt"):
                run_training(config, Path(tmp), device_name="cpu", resume=True)
        train_gen, val_gen = torch.Generator().manual_seed(1), torch.Generator().manual_seed(2)
        device = torch.device("cpu")
        state = rng_state(train_gen, val_gen, device)
        expected = torch.rand(4, generator=train_gen)
        restore_rng(state, train_gen, val_gen, device)
        torch.testing.assert_close(torch.rand(4, generator=train_gen), expected)

    def test_checkpoint_pair_recovers_interrupted_promotion(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            payload = {"epoch": 1, "optimizer_state_dict": {"test": torch.tensor(1)}}
            save_checkpoint_pair(folder, payload, is_best=True)
            with patch("experiments.classifier_improvement.train.finish_checkpoint_write",
                       side_effect=InterruptedError):
                with self.assertRaises(InterruptedError):
                    save_checkpoint_pair(folder, payload | {"epoch": 2}, is_best=True)
            self.assertEqual(torch.load(folder / "last.pt", weights_only=True)["epoch"], 1)
            (folder / "best.pending.pt").replace(folder / "best.pt")
            finish_checkpoint_write(folder)
            self.assertEqual(torch.load(folder / "last.pt", weights_only=True)["epoch"], 2)
            best = torch.load(folder / "best.pt", weights_only=True)
            self.assertEqual(best, {"epoch": 2})
            self.assertFalse((folder / "progress.pending.json").exists())
            self.assertEqual(json.loads((folder / "progress.json").read_text())["best_sha256"],
                             sha256(folder / "best.pt"))

    def test_calibration_statistics(self):
        logits = torch.tensor([[3.0, 0.1, -1.0], [0.2, 2.5, -0.5], [-1.0, 0.5, 2.2]], dtype=torch.float32)
        labels = torch.tensor([0, 1, 2], dtype=torch.long)
        temp = fit_temperature(logits, labels)
        self.assertGreaterEqual(temp, 0.5)
        ece, bins = compute_ece(torch.softmax(logits, dim=1).numpy(), np.array([0, 1, 2]))
        self.assertGreaterEqual(ece, 0.0)
        self.assertEqual(len(bins), 10)


if __name__ == "__main__":
    unittest.main()
