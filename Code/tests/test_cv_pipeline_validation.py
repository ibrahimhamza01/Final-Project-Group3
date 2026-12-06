"""Synthetic validation-only selection, pipeline, and report regression tests."""

import copy
import csv
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE / "src"), str(CODE / "scripts")]

import validate_cv_pipeline as cli
from compare_cv_benchmarks import INPUT_HASHES, matched_latency
from wildquest.detection import Detection, MegaDetector
from wildquest.evaluation import evaluate_predictions
from wildquest.evaluation import cv_validation_reports as reports
from wildquest.evaluation import pipeline_validation as cv
from wildquest.evaluation.predictions import load_species
from wildquest.inference.classifier import (ClassificationResult, EfficientNetClassifier,
                                           ProbabilityResult, SpeciesPrediction)

SPECIES = load_species()
A = cv.Experiment("full_image", None, 0)
B = cv.Experiment("crop_t020_p000", 0.2, 0)
C = cv.Experiment("crop_t010_p000", 0.1, 0)
E = cv.Experiment("crop_t020_p015", 0.2, 0.15)


def result(prediction=0):
    ids = [prediction, (prediction + 1) % 25, (prediction + 2) % 25]
    probs = [0.0] * 25
    for i, p in zip(ids, (0.75, 0.125, 0.125)):
        probs[i] = p
    ranked = tuple(SpeciesPrediction(i, SPECIES[i], probs[i]) for i in ids)
    return ProbabilityResult(ClassificationResult(ranked[0], ranked), tuple(probs))


class ValidationFixture(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config = self.root / "Code/configs"
        self.config.mkdir(parents=True)
        (self.config / "class_mapping.json").write_text(
            (CODE / "configs/class_mapping.json").read_text())
        self.rows = [self.make_row(photo, class_id) for class_id in range(2)
                     for photo in range(class_id * 10 + 1, class_id * 10 + 4)]
        self.write_manifest(self.rows)
        self.classifier = Mock()
        self.classifier.predict_probabilities.return_value = result()

    def make_row(self, photo, class_id):
        path = cv.VAL / f"{class_id:02d}" / f"{photo}.jpeg"
        buffer = io.BytesIO()
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (12, 8), "red").save(buffer, format="JPEG", exif=exif)
        destination = self.root / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(buffer.getvalue())
        return dict(split="val", class_id=str(class_id), scientific_name=SPECIES[class_id],
                    common_name=f"Species {class_id}", group="Bird", photo_id=str(photo),
                    observation_uuid=f"uuid-{class_id}-{photo % 2}", local_path=str(path),
                    extension="jpeg", file_sha256=hashlib.sha256(buffer.getvalue()).hexdigest(),
                    license="CC-BY", observer_id="1", photo_url="https://example.invalid/1",
                    source_snapshot="2026-01-01")

    def write_manifest(self, rows):
        path = self.config / "dataset_manifest.csv"
        with path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, list(self.rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (self.config / "dataset_manifest.sha256").write_text(
            f"{cv.sha256(path)}  dataset_manifest.csv\n")

    def attempts(self, *experiments, detectors=None):
        return list(cv.attempt_photo(self.root, self.rows[0], experiments, SPECIES, self.classifier,
                                     detectors or {}, "test"))


class SelectionTests(ValidationFixture):
    def test_validation_only_and_stable_sampling(self):
        self.write_manifest([*reversed(self.rows), {**self.rows[0], "split": "dmv_test",
                                                   "local_path": "/forbidden"}])
        selection, _, _ = cv.validation_selection(self.config, 2, 42)
        self.write_manifest(self.rows)
        self.assertEqual(selection, cv.validation_selection(self.config, 2, 42)[0])
        self.assertEqual(len({row["observation_uuid"] for row in selection}), 4)
        self.assertEqual(len(cv.validation_selection(self.config)[0]), 6)

    def test_rejects_wrong_split_path_traversal_and_unsafe_photo_ids(self):
        for path in ("data/raw/images/test/00/1.jpeg", "data/raw/images/val/00/../00/1.jpeg"):
            self.write_manifest([{**self.rows[0], "local_path": path}])
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "Unsafe"):
                cv.validation_selection(self.config)

    def test_rejects_wrong_labels_duplicates_and_bad_manifest_checksum(self):
        for row, message in [({**self.rows[0], "scientific_name": SPECIES[1]}, "mapping mismatch"),
                             (self.rows[0], "Duplicate")]:
            self.write_manifest([*self.rows, row])
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                cv.validation_selection(self.config)
        (self.config / "dataset_manifest.sha256").write_text("invalid")
        with self.assertRaisesRegex(ValueError, "checksum"):
            cv.validation_selection(self.config)

    def test_rejects_symlink_to_held_out_file(self):
        file = self.root / self.rows[0]["local_path"]
        target = self.root / "data/raw/images/test/00/1.jpeg"
        target.parent.mkdir(parents=True)
        target.write_bytes(file.read_bytes())
        file.unlink()
        file.symlink_to(target)
        self.assertEqual(self.attempts(A)[0]["status"], "integrity_failure")
        self.classifier.predict_probabilities.assert_not_called()

    def test_rejects_symlinked_class_directory(self):
        directory = self.root / cv.VAL / "00"
        backup = directory.with_name("backup")
        directory.rename(backup)
        directory.symlink_to(backup, target_is_directory=True)
        self.assertEqual(self.attempts(A)[0]["status"], "integrity_failure")

    def test_regular_validation_hard_link_is_verified_by_content(self):
        file = self.root / self.rows[0]["local_path"]
        file.with_name("replica.jpeg").hardlink_to(file)
        self.assertEqual(self.attempts(A)[0]["status"], "success")

    def test_missing_and_incorrect_hash_retains_all_attempts(self):
        file = self.root / self.rows[0]["local_path"]
        file.write_bytes(b"changed")
        self.assertIn("checksum mismatch", self.attempts(A)[0]["error"])
        file.unlink()
        self.assertEqual([r["status"] for r in self.attempts(A, B)], ["integrity_failure"] * 2)

    def test_verified_nonimage_preserves_decode_failure(self):
        file = self.root / self.rows[0]["local_path"]
        file.write_bytes(b"garbage")
        self.rows[0]["file_sha256"] = cv.sha256(file)
        record = self.attempts(A)[0]
        self.assertEqual(record["status"], "input_failure")
        self.assertIsNone(record["probabilities"])


class InferenceTests(ValidationFixture):
    def test_orientation_ties_invalid_boxes_multiple_and_reuse(self):
        d1, d2 = Mock(), Mock()
        d1.detect_indexed.return_value = [
            (8, Detection("animal", 0.99, (9, 0, 12, 8))),
            (5, Detection("animal", 0.8, (1, 1, 8, 12))),
            (7, Detection("animal", 0.8, (0, 2, 7, 9))),
            (6, Detection("animal", 0.8, (0, 2, 7, 9))),
        ]
        d2.detect_indexed.return_value = []
        full, cropped, missing, padded = self.attempts(A, B, C, E, detectors={0.2: d1, 0.1: d2})
        self.assertEqual(full["oriented_size"], (8, 12))
        self.assertEqual({r["photo_id"] for r in (full, cropped, missing, padded)}, {"1"})
        self.assertEqual(cropped["detection_count"], 4)
        self.assertFalse(cropped["detections"][0]["valid"])
        self.assertEqual(cropped["primary"]["index"], 6)
        self.assertEqual(cropped["primary"]["box"], (0, 2, 7, 9))
        self.assertEqual(padded["primary"]["crop_box"], (0, 0, 8, 11))
        self.assertEqual(missing["status"], "no_detection")
        self.assertTrue(padded["detector_reused"])
        self.assertEqual(padded["detector_ms"], cropped["detector_ms"])
        d1.detect_indexed.assert_called_once()
        d2.detect_indexed.assert_called_once()
        self.assertEqual([call.args[0].size for call in self.classifier.predict_probabilities.call_args_list],
                         [(8, 12), (7, 7), (8, 11)])

    def test_runtime_failures_and_no_retry_on_classification_failure(self):
        detector = Mock()
        detector.detect_indexed.side_effect = RuntimeError("detector")
        self.assertEqual(self.attempts(B, detectors={0.2: detector})[0]["status"], "detector_failure")
        detector.detect_indexed.side_effect = None
        detector.detect_indexed.return_value = [(1, Detection("animal", 0.8, (0, 0, 0, 1)))]
        self.assertEqual(self.attempts(B, detectors={0.2: detector})[0]["status"], "invalid_crop")
        detector.detect_indexed.return_value = [
            (i, Detection("animal", 0.8, (i, 0, i + 1, 1))) for i in range(2)]
        self.classifier.predict_probabilities.side_effect = RuntimeError("classifier")
        attempt = self.attempts(B, detectors={0.2: detector})[0]
        self.assertEqual(attempt["status"], "classifier_failure")
        self.assertIsNone(attempt["probabilities"])
        self.assertEqual(attempt["primary"]["index"], 0)
        self.classifier.predict_probabilities.assert_called_once()

    def test_sync_failure_is_accounted_as_a_classifier_failure(self):
        sync = Mock(side_effect=RuntimeError("CUDA sync failed"))
        record, = cv.attempt_photo(self.root, self.rows[0], [A], SPECIES,
                                   self.classifier, {}, "test", sync)
        self.assertEqual(record["status"], "classifier_failure")
        self.assertIn("CUDA sync failed", record["error"])
        self.classifier.predict_probabilities.assert_not_called()

    def test_rejects_bad_probability_or_prediction(self):
        for bad in [object(), ProbabilityResult(result().classification, (0.0,) * 25),
                    ProbabilityResult(result(1).classification, result().probabilities)]:
            self.classifier.predict_probabilities.return_value = bad
            self.assertEqual(self.attempts(A)[0]["status"], "classifier_failure")

    def test_production_and_probability_interfaces_match_with_ties(self):
        import torch

        classifier = EfficientNetClassifier.__new__(EfficientNetClassifier)
        classifier._device = torch.device("cpu")
        classifier._species = SPECIES
        classifier._transform = Mock(return_value=torch.zeros((3, 224, 224)))
        classifier._model = Mock(return_value=torch.zeros((1, 25)))
        image = Image.new("RGB", (10, 10))
        probability = classifier.predict_probabilities(image)
        classifier._model.assert_called_once()
        self.assertEqual(probability.classification, classifier.predict(image))
        self.assertEqual(probability.probabilities, tuple(torch.zeros(25).softmax(0).tolist()))
        cv.validate_prediction(probability, SPECIES)

    def test_detector_indices_refer_to_raw_backend_order(self):
        from types import SimpleNamespace as Box
        bbox = Box(x_min=0, y_min=0, x_max=1, y_max=1)
        raw = [Box(label="person"), Box(label="animal", confidence=0.9, bbox=bbox)]
        with patch("wildquest.detection.megadetector._sparrow_predictions", return_value=raw):
            detector = MegaDetector()
            image = Image.new("RGB", (8, 12))
            self.assertEqual(detector.detect_indexed(image), [(1, Detection("animal", 0.9, (0, 0, 8, 12)))])
            self.assertEqual(detector.detect(image), [Detection("animal", 0.9, (0, 0, 8, 12))])


class PreprocessingTests(unittest.TestCase):
    def test_legacy_validation_rejects_transform_that_differs_from_report_metadata(self):
        from wildquest.classifier.dataset import LETTERBOX_PREPROCESSING

        args = SimpleNamespace(torch_threads=2, classifier_device="cpu")
        classifier = SimpleNamespace(preprocessing=LETTERBOX_PREPROCESSING)
        with (patch("torch.set_num_threads"),
              patch.object(cli, "command_output", return_value=None),
              patch("wildquest.inference.classifier.EfficientNetClassifier", return_value=classifier),
              self.assertRaisesRegex(ValueError, "requires ImageNet center-crop preprocessing")):
            cli.initialize(args, Path("letterbox.pt"), None, [], {})


class ReportTests(ValidationFixture):
    def test_failure_aware_support_and_latency(self):
        aggregate, classes = reports.failure_aware([[1, 1], [0, 1]], [2, 0])
        self.assertEqual(classes[0]["support"], 4)
        self.assertEqual(classes[0]["precision"], 1)
        self.assertEqual(classes[0]["recall"], 0.25)
        self.assertAlmostEqual(aggregate["macro_f1"], (0.4 + 2 / 3) / 2)
        self.assertIsNone(reports.distribution([])["p95"])
        self.assertAlmostEqual(reports.distribution([1, 2, 3])["p95"], 2.9)

    def test_paired_all_outcomes_and_unavailable_denominators(self):
        base = self.attempts(A)[0]
        combinations = [(True, True), (True, False), (False, True), (False, False),
                        (True, None), (None, False), (None, None)]
        full, crop = {}, {}
        for i, (a, b) in enumerate(combinations):
            for target, outcome in ((full, a), (crop, b)):
                target[str(i)] = {**base, "status": "no_detection" if outcome is None else "success",
                                  "top1_correct": bool(outcome), "top3_correct": bool(outcome)}
        summary = reports.paired_counts(full, crop)
        self.assertEqual([summary[label] for label in reports.PAIRED_OUTCOMES], [1] * 7)
        self.assertEqual(summary["full_correct_on_no_detection"], 1)
        self.assertEqual(summary["crop_top1_all"], 2 / 7)
        self.assertEqual(summary["crop_top1_on_crop_subset"], 2 / 5)
        self.assertEqual(summary["full_top1_on_crop_subset"], 2 / 5)
        with self.assertRaises(ValueError):
            reports.align(self.rows[:1], [base, base])
        with self.assertRaises(ValueError):
            reports.align(self.rows[:1], [])
        crop["0"]["true_class_id"] = 4
        with self.assertRaises(ValueError):
            reports.paired_counts(full, crop)

    def test_configuration_validation(self):
        path = self.config / "cv_validation.json"
        for settings in [[{"id": "../x", "threshold": None, "padding": 0}],
                         [{"id": "x", "threshold": True, "padding": 0}],
                         [{"id": "x", "threshold": 0.1, "padding": -1}],
                         [{"id": name, "threshold": 0.1, "padding": 0} for name in ("x", "y")]]:
            path.write_text(json.dumps({"experiments": settings}))
            with self.assertRaises(ValueError):
                cv.load_experiments(path)
        with self.assertRaises(ValueError):
            cv.load_experiments(CODE / "configs/cv_validation.json", [A.id, A.id])

    def test_output_protection(self):
        with self.assertRaises(ValueError):
            cli.create_output(self.root, self.root / "elsewhere")
        path = self.root / "outputs/cv_validation/run"
        cli.create_output(self.root, path)
        with self.assertRaises(FileExistsError):
            cli.create_output(self.root, path)
        alias = path.with_name("alias")
        alias.symlink_to(self.root / "data")
        with self.assertRaises(ValueError):
            cli.create_output(self.root, alias)

    def test_mocked_end_to_end_and_zero_success(self):
        config = self.config / "cv_validation.json"
        config.write_text((CODE / "configs/cv_validation.json").read_text())
        checkpoint = self.root / "fake.pt"
        checkpoint.touch()
        bundle = self.root / "MDV6-yolov10-e"
        bundle.mkdir()
        (bundle / "manifest.toml").write_text(
            '[model]\nid="MDV6-yolov10-e"\nformat="onnx"\nfile="model.onnx"\n')
        (bundle / "model.onnx").touch()
        (bundle / "labels.txt").touch()
        output = self.root / "outputs/cv_validation/run"
        argv = ["--config", str(config), "--checkpoint", str(checkpoint), "--model-bundle", str(bundle),
                "--output-dir", str(output), "--experiment", A.id, "--experiment", B.id,
                "--sample-per-class", "1", "--examples", "2", "--warmup", "0"]
        detector = Mock()
        detector.detect_indexed.return_value = []
        runtime = Mock(return_value=(self.classifier, {0.2: detector}, lambda: None, lambda: None))
        self.assertEqual(cli.run(cli.arguments(argv), root=self.root, runtime=runtime), 0)
        summary = json.loads((output / "summary.json").read_text())
        self.assertEqual(summary[B.id]["attempted"], 2)
        self.assertEqual(summary[B.id]["classified"], 0)
        self.assertEqual(summary[B.id]["end_to_end_top1"], 0)
        self.assertIsNone(summary[B.id]["conditional_top1"])
        metadata = json.loads((output / "metadata.json").read_text())
        self.assertEqual(metadata["status"], "complete")
        self.assertTrue(metadata["hashes_unchanged"])
        self.assertEqual(evaluate_predictions(output / A.id / "predictions.csv").metrics["total"], 2)
        self.assertTrue((output / "figures/recognition.png").is_file())
        self.assertTrue((output / "audit/worksheet.csv").is_file())
        self.assertEqual([json.loads(row)["status"] for row in
                          (output / B.id / "attempts.jsonl").read_text().splitlines()], ["no_detection"] * 2)
        with (output / "wildlife_group_comparison.csv").open() as stream:
            bird = list(csv.DictReader(stream))[-1]
        self.assertEqual((bird["label"], bird["attempted"], bird["no_detection"]), ("Bird", "2", "2"))
        interrupted = output.with_name("interrupted")
        argv[argv.index(str(output))] = str(interrupted)
        runtime.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            cli.run(cli.arguments(argv), root=self.root, runtime=runtime)
        self.assertEqual(json.loads((interrupted / "metadata.json").read_text())["status"], "interrupted")

    def test_benchmark_comparison_requires_matched_population_and_devices(self):
        metadata = {
            "run_id": "cpu", "status": "complete", "hashes_unchanged": True, "split": "val",
            "experiments": [{"id": B.id, "threshold": 0.2, "padding": 0}],
            "selection": {"photo_ids": ["1"], "count": 1}, "warmup_passes": 3,
            "classifier": {"device": "cpu"}, "detector": {"active_device": "cpu"},
            "hardware": {"torch_threads": 2},
            "artifacts": {key: {"sha256": key} for key in INPUT_HASHES},
        }
        timings = [{"component": key, "configuration": B.id, "n": "1"}
                   for key in reports.TIMING_COLUMNS]
        gpu = copy.deepcopy(metadata)
        gpu.update(run_id="gpu", classifier={"device": "cuda:0"},
                   detector={"active_device": "cuda:0"})
        compared = matched_latency((metadata, timings), (gpu, timings))
        self.assertEqual({r["device"] for r in compared}, {"cpu", "cuda"})
        gpu["selection"]["photo_ids"] = ["2"]
        with self.assertRaisesRegex(ValueError, "differ"):
            matched_latency((metadata, timings), (gpu, timings))


if __name__ == "__main__":
    unittest.main()
