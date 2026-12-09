"""V2 production classifier integration with lightweight, local checkpoints."""

import copy
import hashlib
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE / "src"), str(CODE / "scripts")]

from wildquest.classifier.backbones import build_backbone
from wildquest.detection import Detection
from wildquest.inference.adaptive import AdaptivePipeline, AdaptivePolicy
from wildquest.inference.classifier import EfficientNetClassifier
from wildquest.inference.model_artifacts import frozen_species
from wildquest.inference.v2 import load_v2_classifier, load_v2_config, load_v2_detector

CONFIGS = CODE / "configs"
HANDOFF = CODE / "experiments/classifier_improvement/results/selected_policies.json"


class FixtureBackbone(torch.nn.Module):
    """A small image-dependent model for exercising inference without the model weights."""

    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.linspace(-2, 2, 25))

    def forward(self, batch):
        red = batch[:, :1].mean(dim=(2, 3))
        return self.bias + red * self.bias.flip(0)


def image_with_orientation():
    gray = np.arange(57 * 93, dtype=np.uint8).reshape(57, 93)
    image = Image.fromarray(gray)
    image.getexif()[274] = 6
    return image


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ProductionClassifierTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.checkpoint = Path(temporary.name) / "best.pt"
        self.provenance = self.checkpoint.with_name("provenance.json")
        self.config = load_v2_config(CONFIGS / "inference_v2.json")
        self.config["checkpoint"] = str(self.checkpoint)
        self.recipe = {
            "arch": "convnext_small", "image_size": 384, "eval_crop_pct": 0.875,
            "num_classes": 25, "drop_path_rate": 0.2, "dropout": 0.2,
            "run_id": self.config["classifier"]["candidate"],
        }
        self.species = frozen_species(CONFIGS)
        self.payload = {
            **self.recipe, "epoch": 7, "best_val_top1": .8123456789,
            "config": self.recipe, "species": self.species,
            "model_state_dict": FixtureBackbone().state_dict(),
        }

    def save_artifacts(self, **payload_updates):
        torch.save(self.payload | payload_updates, self.checkpoint)
        selected = self.config["classifier"]
        digest = sha256(self.checkpoint)
        self.provenance.write_text(json.dumps({
            "best_checkpoint_sha256": digest, "best_epoch": 7, "best_val_top1": .812346,
            "model": {"arch": "convnext_small", "num_classes": 25, "parameter_count": 25},
            "dataset": selected["dataset"],
        }))
        selected.update(checkpoint_sha256=digest, checkpoint_bytes=self.checkpoint.stat().st_size,
                        provenance_sha256=sha256(self.provenance))

    def fixture_classifier(self, device="cpu"):
        with patch("wildquest.inference.checkpoint_classifier.build_backbone",
                   return_value=(FixtureBackbone(), {"parameter_count": 25})) as builder:
            classifier = load_v2_classifier(self.config, device=device)
        builder.assert_called_once_with("convnext_small", num_classes=25, pretrained=False,
                                        drop_path_rate=0.2, dropout=0.2)
        return classifier

    def test_configs_resolve_selected_artifact_and_exact_operating_points(self):
        selected = json.loads(HANDOFF.read_text())
        for filename, mode in (("identification_v2.json", "full_image"), ("inference_v2.json", "adaptive")):
            config = load_v2_config(CONFIGS / filename)
            self.assertEqual(config["checkpoint"], selected[mode]["checkpoint"])
            for key, value in config["classifier"].items():
                self.assertEqual(value, selected[mode][key])
            self.assertEqual(config["classifier"]["checkpoint_sha256"],
                             "110f4846f6faf33284fb344cc4d7f390d80c450135b15301414e8a3c48a74e6f")
            self.assertEqual(config["policy"], selected[mode]["target_95_accuracy_policy"])
        self.assertNotIn("detector", load_v2_config(CONFIGS / "identification_v2.json"))
        self.assertEqual(self.config["detector"]["onnx_sha256"], selected["adaptive"]["detector"]["onnx_sha256"])
        self.assertEqual(self.config["detector"]["threshold"], .20)

    def test_real_convnext_backbone_has_validated_head_and_parameter_count(self):
        with torch.device("meta"):
            model, metadata = build_backbone("convnext_small", pretrained=False)
        self.assertEqual(tuple(model.state_dict()["classifier.2.1.weight"].shape), (25, 768))
        self.assertEqual(metadata["parameter_count"], 49_473_913)

    def test_loads_pinned_checkpoint_and_matches_exact_exif_preprocessing(self):
        self.save_artifacts()
        classifier = self.fixture_classifier()
        source = image_with_orientation()
        oriented_rgb = source.transpose(Image.Transpose.ROTATE_270).convert("RGB")
        reference = transforms.Compose([
            transforms.Resize(439, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop((384, 384)),
            transforms.ToTensor(),
            transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
        ])(oriented_rgb)
        with patch.object(classifier, "forward_logits", wraps=classifier.forward_logits) as forward:
            raw = classifier.predict_probabilities(source)
        torch.testing.assert_close(forward.call_args.args[0][0], reference, rtol=0, atol=0)
        self.assertEqual(classifier.metadata["checkpoint_sha256"], sha256(self.checkpoint))
        self.assertEqual(classifier.metadata["provenance_sha256"], sha256(self.provenance))
        self.assertEqual(classifier.metadata["resize_short_edge"], 439)
        self.assertEqual(classifier.species, self.species)
        self.assertEqual(len(raw.probabilities), 25)
        self.assertTrue(all(math.isfinite(p) and 0 <= p <= 1 for p in raw.probabilities))
        self.assertAlmostEqual(sum(raw.probabilities), 1, places=6)
        bias = torch.linspace(-2, 2, 25)
        logits = bias + reference[0].mean() * bias.flip(0)
        np.testing.assert_array_equal(raw.probabilities, logits.softmax(dim=0).tolist())
        top3 = sorted(range(25), key=lambda i: (-raw.probabilities[i], i))[:3]
        self.assertEqual([p.class_id for p in raw.classification.top3], top3)
        self.assertEqual(raw.classification.primary, raw.classification.top3[0])

    def test_rejects_missing_and_tampered_checkpoint_and_provenance(self):
        with self.assertRaisesRegex(FileNotFoundError, "Classifier checkpoint not found"):
            load_v2_classifier(self.config, device="cpu")
        self.save_artifacts()
        with self.checkpoint.open("ab") as stream:
            stream.write(b"tampering")
        with (patch("wildquest.inference.model_artifacts.torch.load") as deserialize,
              self.assertRaisesRegex(ValueError, "Checkpoint SHA-256 mismatch")):
            load_v2_classifier(self.config, device="cpu")
        deserialize.assert_not_called()
        self.save_artifacts()
        self.provenance.unlink()
        with self.assertRaisesRegex(ValueError, "Missing received checkpoint provenance"):
            load_v2_classifier(self.config, device="cpu")
        self.provenance.write_text("{}")
        with self.assertRaisesRegex(ValueError, "provenance SHA-256 mismatch"):
            load_v2_classifier(self.config, device="cpu")

    def test_rejects_incompatible_metadata_and_state(self):
        for update, error in (
            ({"species": self.species[::-1]}, "species order"),
            ({"arch": "efficientnet_b0"}, "architecture and preprocessing metadata"),
            ({"image_size": 224, "config": self.recipe | {"image_size": 224}}, "image_size differs"),
            ({"model_state_dict": {"wrong": torch.zeros(25)}}, "Incompatible experimental model state"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                self.save_artifacts(**update)
                self.fixture_classifier()
        self.save_artifacts()
        for key, value in (("arch", "efficientnet_b0"), ("resize_short_edge", 440),
                           ("preprocessing", "bilinear")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, f"Checkpoint {key} differs"):
                override = copy.deepcopy(self.config)
                override["classifier"][key] = value
                load_v2_classifier(override, device="cpu")

    def test_reuses_model_and_calibrates_raw_fusion_once(self):
        self.save_artifacts()
        classifier = self.fixture_classifier()
        photo = Image.new("RGB", (110, 90), "black")
        photo.paste((255, 255, 255), (10, 10, 40, 40))

        class Detector:
            detections = [(7, Detection("animal", .9, (10, 10, 40, 40)))]

            def detect_indexed(self, image):
                return self.detections

        def scaled(scores, temperature):
            scores = np.asarray(scores, dtype=np.float64) ** (1 / temperature)
            return scores / scores.sum()

        detector = Detector()
        full_config = load_v2_config(CONFIGS / "identification_v2.json")
        standalone = AdaptivePipeline(classifier, classifier.species, policy=AdaptivePolicy(**full_config["policy"]))
        adaptive = AdaptivePipeline(classifier, classifier.species, detector, AdaptivePolicy(**self.config["policy"]))
        raw = np.array(classifier.predict_probabilities(photo).probabilities)
        whole = standalone.predict(photo, mode="full_image").whole_image
        np.testing.assert_allclose(whole.classification.probabilities, scaled(raw, .85), atol=1e-15)
        self.assertEqual(whole.raw_confidence, max(raw))
        result = adaptive.predict(photo)
        local = result.localized[0]
        crop = np.array(classifier.predict_probabilities(photo.crop(local.crop_box)).probabilities)
        fused = (raw + crop) / 2
        self.assertEqual((local.detection_id, local.source, local.calibration_temperature), ("animal-7", "fusion", .75))
        self.assertEqual(local.raw_confidence, max(fused))
        np.testing.assert_allclose(local.classification.probabilities, scaled(fused, .75), atol=1e-15)
        np.testing.assert_array_equal(result.whole_image.classification.probabilities, whole.classification.probabilities)
        detector.detections = [*detector.detections, (9, Detection("animal", .8, (60, 15, 90, 45)))]
        multi = adaptive.predict(photo)
        self.assertEqual([entry.source for entry in multi.localized], ["crop", "crop"])
        np.testing.assert_allclose(multi.localized[0].classification.probabilities, scaled(crop, 1), atol=1e-15)
        detector.detections = []
        zero = adaptive.predict(photo)
        self.assertEqual((zero.status, zero.localized), ("no_detection", ()))
        self.assertEqual(zero.whole_image.classification, whole.classification)

    def test_legacy_configs_select_existing_efficientnet_adapter(self):
        for filename in ("identification_v2_efficientnet.json", "inference_v2_efficientnet.json"):
            config = load_v2_config(CONFIGS / filename)
            with patch("wildquest.inference.v2.EfficientNetClassifier", autospec=True) as legacy:
                self.assertIs(load_v2_classifier(config, device="cpu"), legacy.return_value)
                legacy.assert_called_once_with(CODE.parent / config["checkpoint"], device="cpu")
                self.assertIsInstance(legacy.return_value, EfficientNetClassifier)

    def test_selected_detector_verifies_manifest_labels_and_weights_before_initialization(self):
        bundle = self.checkpoint.parent / "MDV6-yolov10-e"
        bundle.mkdir()
        artifacts = {
            "manifest": (bundle / "manifest.toml", b'[model]\nid="MDV6-yolov10-e"\nformat="onnx"\nfile="model.onnx"'),
            "labels": (bundle / "labels.txt", b"animal,0\nperson,1\ncar,2"),
            "onnx": (bundle / "model.onnx", b"fixture weights"),
        }
        settings = self.config["detector"] | {"bundle": str(bundle)}
        for key, (path, contents) in artifacts.items():
            self.assertIn(f"{key}_sha256", settings)
            path.write_bytes(contents)
            settings[f"{key}_sha256"] = sha256(path)

        engine = Mock()
        engine.active_device.return_value = "cpu"
        with patch.dict(sys.modules, {"sparrow_engine": engine}):
            detector = load_v2_detector(settings, "cpu")
            engine.init.assert_called_once_with(device="cpu", model_dir=str(bundle.parent))
            self.assertEqual(detector.confidence_threshold, .20)
            engine.reset_mock()
            for label, (path, contents) in artifacts.items():
                with self.subTest(file=path.name):
                    path.write_bytes(contents + b"\n")
                    with self.assertRaisesRegex(ValueError, f"(?i)detector {label} SHA-256 mismatch"):
                        load_v2_detector(settings, "cpu")
                    path.write_bytes(contents)
            engine.init.assert_not_called()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device unavailable")
    def test_cuda_probability_parity(self):
        self.save_artifacts()
        cpu = self.fixture_classifier("cpu")
        cuda = self.fixture_classifier("cuda:0")
        source = image_with_orientation()
        np.testing.assert_allclose(cuda.predict_probabilities(source).probabilities,
                                   cpu.predict_probabilities(source).probabilities, rtol=1e-5)
