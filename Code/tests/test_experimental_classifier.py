"""Synthetic unit tests for Issue #32 experimental classifier."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "Code" / "experiments" / "classifier_improvement"
SRC_DIR = ROOT / "Code" / "src"
for _p in (str(EXP_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from evaluate import compute_ece, fit_temperature
from model.architecture import build_experimental_model, split_param_groups
from model.transforms import apply_mixup_cutmix, build_eval_transform, build_train_transform
from predict import ExperimentalClassifier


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

    def test_experimental_classifier_inference_and_calibration(self) -> None:
        model, _ = build_experimental_model("convnext_tiny", num_classes=25, pretrained=False)
        mapping = json.loads((ROOT / "Code/configs/class_mapping.json").read_text(encoding="utf-8"))
        species = [mapping["id_to_label"][str(i)] for i in range(25)]

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "best.pt"
            torch.save(
                {
                    "arch": "convnext_tiny",
                    "num_classes": 25,
                    "image_size": 64,
                    "eval_crop_pct": 0.875,
                    "species": species,
                    "config": {"arch": "convnext_tiny", "drop_path_rate": 0.0, "dropout": 0.0},
                    "model_state_dict": model.state_dict(),
                    "epoch": 1,
                    "best_val_top1": 0.5,
                },
                ckpt_path,
            )

            clf = ExperimentalClassifier(ckpt_path, device="cpu", temperature=1.25)
            img = Image.new("RGB", (100, 80), color=(90, 70, 50))
            res1 = clf.predict(img)
            res2 = clf.predict(img, temperature=2.0)

            self.assertEqual(len(res1.probabilities), 25)
            self.assertAlmostEqual(sum(res1.probabilities), 1.0, places=4)
            self.assertEqual(len(res1.classification.top3), 3)
            self.assertEqual(res1.classification.primary.scientific_name, species[res1.classification.primary.class_id])
            self.assertEqual(res1.classification.primary.class_id, res2.classification.primary.class_id)
            self.assertNotAlmostEqual(
                res1.classification.primary.confidence,
                res2.classification.primary.confidence,
                places=4,
            )

        logits = torch.tensor([[3.0, 0.1, -1.0], [0.2, 2.5, -0.5], [-1.0, 0.5, 2.2]], dtype=torch.float32)
        labels = torch.tensor([0, 1, 2], dtype=torch.long)
        temp = fit_temperature(logits, labels)
        self.assertGreaterEqual(temp, 0.5)
        ece, bins = compute_ece(torch.softmax(logits, dim=1).numpy(), np.array([0, 1, 2]))
        self.assertGreaterEqual(ece, 0.0)
        self.assertEqual(len(bins), 10)


if __name__ == "__main__":
    unittest.main()
