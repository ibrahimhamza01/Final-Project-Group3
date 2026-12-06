"""Tests for the final held-out evaluation framework (issue #21).

Only synthetic predictions, temporary manifests, mock models, and temporary images are used.
No held-out image is read: held-out loader tests use a temporary fake manifest.
"""

import csv
import importlib.util
import io
import json
import math
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))

from wildquest.evaluation.final_reporting import (  # noqa: E402
    bootstrap_intervals, compare_runs, compute_split_report, load_failures, load_records,
    reconcile_inventory, select_examples, threshold_report, write_comparison, write_split_reports,
)
from wildquest.evaluation.final_runner import (  # noqa: E402
    ARCHITECTURE, FAILURE_FIELDS, FORMAL_COUNTS, PIPELINE_FIELDS, PRIMARY_POLICY, PROB_COLUMNS,
    PROTOCOL_VERSION, FinalEvaluationConfig, FinalEvaluationError, HeldOutAccessError,
    ImageIntegrityError, Sample,
    SplitAuthorization, authorize_split, build_metadata, check_checkpoint_metadata,
    create_run_directory, failure_row, load_class_mapping, load_split_samples, pipeline_record,
    prediction_row, run_classifier, run_pipeline, select_primary_detection, sha256_file,
    synthetic_predictions, validate_formal_population, verified_image_bytes, verify_frozen_protocol,
    verify_images, verify_manifest, write_json, write_prediction_files, write_run_state,
)
from wildquest.evaluation import final_reporting, final_runner  # noqa: E402
from wildquest.evaluation.reporting import write_csv  # noqa: E402
from wildquest.evaluation.metrics import evaluate_predictions  # noqa: E402
from wildquest.evaluation.predictions import load_species  # noqa: E402


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, CODE / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


evaluate_cli = load_script("evaluate_final_model")
compare_cli = load_script("compare_final_evaluations")
HAS_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("torchvision") is not None
HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None
MAPPING_PATH = CODE / "configs/class_mapping.json"
MAPPING = json.loads(MAPPING_PATH.read_text(encoding="utf-8"))
SPECIES = load_species()
SHA = "a" * 64


def onehot(class_id, confidence=0.9):
    rest = (1 - confidence) / 24
    return [confidence if i == class_id else rest for i in range(25)]


def sample(k, true_id, split="val"):
    return Sample(sample_id=f"s{k:04d}", split=split, local_path=f"x/{k}.jpg",
                  true_class_id=true_id, photo_id=str(k), observer_id="7", license="CC0",
                  image_width="640", image_height="480")


def fixture_protocol(mode="classifier", checkpoint=SHA, **changes):
    protocol = {
        "version": PROTOCOL_VERSION, "mode": mode, "architecture": ARCHITECTURE,
        "checkpoint_sha256": checkpoint, "manifest_sha256": SHA,
        "class_mapping_sha256": sha256_file(MAPPING_PATH),
        "preprocessing": {"source": "fixture", "weights": "fixture", "resize_size": [256],
                          "crop_size": [224], "interpolation": "bicubic", "antialias": True,
                          "mean": [0.5] * 3, "std": [0.5] * 3, "input_orientation": "fixture"},
        "confidence_policy": {"review_threshold": None, "high_confidence_cutoff": 0.9},
        "primary_detection_policy": None,
        "detector": None,
        "runtime": {"device": "cpu", "batch_size": 64 if mode == "classifier" else 1,
                    "num_workers": 2 if mode == "classifier" else 0, "seed": 42, "numeric_precision": "float32",
                    "float32_matmul_precision": "highest", "threads": 2, "interop_threads": 2,
                    "deterministic": False, "cudnn_benchmark": False, "cudnn_deterministic": False,
                    "cudnn_allow_tf32": False, "cuda_matmul_allow_tf32": False, "packages": {},
                    "python": "fixture", "processor": "fixture", "cpu_model": "fixture",
                    "environment_variables": {}},
        "bootstrap": {"resamples": 5, "seed": 42},
    }
    if mode == "pipeline":
        protocol["primary_detection_policy"] = PRIMARY_POLICY
        protocol["detector"] = {
            "model_id": "MDV6-fixture", "version": "fixture",
            "detector_device": "cpu", "detector_threshold": 0.2,
            "category": "animal", "crop": "fixture", "bundle_manifest_sha256": SHA,
            "onnx_sha256": SHA, "labels_sha256": SHA,
        }
    return {**protocol, **changes}


def frozen_config(**changes):
    base = FinalEvaluationConfig(run_id="final-2026", final_model_selected=True,
                                 checkpoint_sha256=SHA, device="cpu",
                                 frozen_protocol=fixture_protocol())
    return replace(base, **changes)


class TempDirTestCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)
        for module in (evaluate_cli, compare_cli):
            patcher = patch.object(module, "ROOT", self.tmp)
            patcher.start()
            self.addCleanup(patcher.stop)

    def write_rows(self, specs, split="val", failures=(), name=None):
        """specs: (true_id, probabilities) pairs -> run dir with predictions + failures."""
        self._runs = getattr(self, "_runs", 0) + 1
        run_dir = self.tmp / (name or f"run{self._runs}")
        run_dir.mkdir()
        rows = [prediction_row(sample(k, t, split), p, latency_ms=5.0 + k)
                for k, (t, p) in enumerate(specs)]
        fails = [failure_row(sample(1000 + k, t, split), "input", OSError("unreadable"))
                 for k, t in enumerate(failures)]
        write_prediction_files(run_dir, rows, fails, split)
        return run_dir


class HeldOutProtectionTests(TempDirTestCase):
    def test_validation_needs_no_confirmation(self):
        auth = authorize_split("val", FinalEvaluationConfig(), confirmation=None, checkpoint_sha256=None)
        self.assertFalse(auth.held_out)
        self.assertTrue(auth.run_id.startswith("dev-"))

    def test_held_out_refused_without_confirmation(self):
        for split in ("test", "dmv_test"):
            with self.subTest(split=split), self.assertRaisesRegex(HeldOutAccessError, "--confirm-held-out"):
                authorize_split(split, frozen_config(), confirmation=None, checkpoint_sha256=SHA)

    def test_confirmation_must_name_the_split(self):
        with self.assertRaises(HeldOutAccessError):
            authorize_split("dmv_test", frozen_config(), confirmation="test", checkpoint_sha256=SHA)

    def test_confirmation_rejected_for_development_split(self):
        with self.assertRaises(FinalEvaluationError):
            authorize_split("val", frozen_config(), confirmation="val", checkpoint_sha256=SHA)

    def test_frozen_configuration_required(self):
        cases = {
            "final_model_selected": frozen_config(final_model_selected=False),
            "run_id": frozen_config(run_id=None),
            "checkpoint_sha256 must be recorded": frozen_config(checkpoint_sha256=None),
            "does not match": frozen_config(checkpoint_sha256="b" * 64),
        }
        for message, config in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(HeldOutAccessError, message):
                authorize_split("test", config, confirmation="test", checkpoint_sha256=SHA)

    def test_command_line_overrides_of_frozen_fields_refused(self):
        with self.assertRaisesRegex(HeldOutAccessError, "checkpoint"):
            authorize_split("test", frozen_config(), confirmation="test", checkpoint_sha256=SHA,
                            cli_overrides=["checkpoint", "batch_size"])
        for field in ("batch_size", "device", "mode", "num_workers", "review_threshold"):
            with self.subTest(field=field), self.assertRaisesRegex(HeldOutAccessError, field):
                authorize_split("test", frozen_config(), confirmation="test", checkpoint_sha256=SHA,
                                cli_overrides=[field])
        auth = authorize_split("test", frozen_config(), confirmation="test", checkpoint_sha256=SHA,
                               cli_overrides=["output_root"])
        self.assertTrue(auth.held_out and auth.confirmed)
        self.assertEqual(auth.run_id, "final-2026")

    def test_authorization_cannot_be_forged(self):
        with self.assertRaises(HeldOutAccessError):
            SplitAuthorization("test", True, "x", True)

    def test_synthetic_split_only_in_report_mode(self):
        with self.assertRaises(FinalEvaluationError):
            authorize_split("synthetic", FinalEvaluationConfig(), confirmation=None, checkpoint_sha256=None)
        authorize_split("synthetic", FinalEvaluationConfig(), confirmation=None,
                        checkpoint_sha256=None, report_only=True)

    def fake_manifest(self):
        path = self.tmp / "manifest.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["class_id", "split", "photo_id", "scientific_name", "local_path",
                             "observer_id", "license", "downloaded_width", "downloaded_height",
                             "extension", "file_sha256"])
            for k, split in enumerate(["train", "val", "val", "test", "dmv_test"]):
                writer.writerow([3, split, 100 + k, SPECIES[3],
                                 f"data/raw/images/{split}/03/{100 + k}.jpg",
                                 1, "CC0", 640, 480, "jpg", SHA])
        path.with_suffix(".sha256").write_text(f"{sha256_file(path)}  {path.name}\n")
        return path

    def test_loader_returns_only_the_authorized_split(self):
        manifest = self.fake_manifest()
        val = authorize_split("val", FinalEvaluationConfig(), confirmation=None, checkpoint_sha256=None)
        samples = load_split_samples(manifest, "val", val)
        self.assertEqual([s.sample_id for s in samples], ["101", "102"])
        self.assertEqual({s.split for s in samples}, {"val"})
        self.assertEqual(len(load_split_samples(manifest, "val", val, limit=1)), 1)
        with self.assertRaises(HeldOutAccessError):
            load_split_samples(manifest, "test", val)  # val authorization cannot read test
        test = authorize_split("test", frozen_config(), confirmation="test", checkpoint_sha256=SHA)
        with self.assertRaisesRegex(FinalEvaluationError, "canonical frozen manifest"):
            load_split_samples(manifest, "test", test)
        with self.assertRaises(FinalEvaluationError):
            load_split_samples(manifest, "test", test, limit=1)  # no --limit on held-out data

    def test_cli_refuses_held_out_without_confirmation_and_writes_nothing(self):
        out = self.tmp / "outputs"
        stderr = io.StringIO()
        with redirect_stderr(stderr), redirect_stdout(io.StringIO()):
            code = evaluate_cli.main(["--split", "test", "--output-root", str(out)])
        self.assertEqual(code, 2)
        self.assertFalse(out.exists())


class IntegrityTests(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self.auth = authorize_split("val", FinalEvaluationConfig(), confirmation=None,
                                    checkpoint_sha256=None)

    def image(self, contents=b"generated fixture", photo="123"):
        relative = f"data/raw/images/val/00/{photo}.jpg"
        path = self.tmp / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
        return Sample(photo, "val", relative, 0, file_sha256=sha256_file(path))

    def manifest(self, *samples):
        path = self.tmp / "fixture.csv"
        fields = ("class_id", "split", "photo_id", "scientific_name", "local_path", "extension",
                  "file_sha256")
        write_csv(path, fields, ({"class_id": s.true_class_id, "split": s.split, "photo_id": s.sample_id,
                                  "scientific_name": SPECIES[s.true_class_id], "local_path": s.local_path,
                                  "extension": "jpg", "file_sha256": s.file_sha256} for s in samples))
        path.with_suffix(".sha256").write_text(f"{sha256_file(path)}  {path.name}\n")
        return path

    def test_manifest_checksum_missing_and_malformed(self):
        manifest = self.tmp / "fixture.csv"
        manifest.write_text("abc")
        record = manifest.with_suffix(".sha256")
        with self.assertRaisesRegex(FinalEvaluationError, "Missing manifest checksum"):
            verify_manifest(manifest)
        digest = sha256_file(manifest)
        for value in ("", f"short  {manifest.name}", digest, f"{digest}  wrong.csv",
                      f"{digest.upper()}  {manifest.name}", f"{digest}  {manifest.name}\n{digest}"):
            record.write_text(value)
            with self.subTest(value=value), self.assertRaisesRegex(FinalEvaluationError, "Malformed"):
                verify_manifest(manifest)

    def test_image_hash_mismatch_and_legitimate_hard_link(self):
        first = self.image()
        path = self.tmp / first.local_path
        os.link(path, path.with_name("copy.jpg"))
        self.assertEqual(verified_image_bytes(self.tmp, first, self.auth), b"generated fixture")
        path.write_bytes(b"changed fixture")
        other = self.image(photo="456")
        report = verify_images([first, other], self.tmp, self.auth)
        self.assertEqual((report["status"], report["selected"], report["verified"]), ("failed", 2, 1))
        self.assertEqual(report["failures"][0]["sample_id"], "123")
        self.assertIn("checksum mismatch", report["failures"][0]["error_message"])

    def test_symlinked_file_or_directory_cannot_redirect_a_validation_image(self):
        first = self.image()
        path = self.tmp / first.local_path
        fake_held_out = self.tmp / "data/raw/images/test/00"
        fake_held_out.mkdir(parents=True)
        fake_photo = fake_held_out / path.name
        fake_photo.write_bytes(b"generated fixture")
        path.unlink()
        path.symlink_to(fake_photo)
        with self.assertRaisesRegex(ImageIntegrityError, "Cannot safely open"):
            verified_image_bytes(self.tmp, first, self.auth)
        path.unlink()
        path.parent.rmdir()
        path.parent.symlink_to(fake_held_out, target_is_directory=True)
        with self.assertRaisesRegex(ImageIntegrityError, "Cannot safely open"):
            verified_image_bytes(self.tmp, first, self.auth)

    def test_unexpected_path_empty_and_duplicate_ids_checked_even_with_limit(self):
        first = self.image()
        for second, message in (
                (first, "Duplicate"),
                (replace(first, sample_id=""), "Invalid photo ID"),
                (replace(first, sample_id="777", local_path="data/raw/images/test/00/777.jpg"), "Unsafe"),
                (replace(first, sample_id="777", local_path="data//raw/images/val/00/777.jpg"), "Unsafe")):
            manifest = self.manifest(first, second)
            with self.subTest(message=message), self.assertRaisesRegex(FinalEvaluationError, message):
                load_split_samples(manifest, "val", self.auth, limit=1)

    def test_formal_population_counts_classes_and_exact_selected_ids(self):
        for split, count in FORMAL_COUNTS.items():
            canonical = [sample(i, i % 25, split) for i in range(count)]
            validate_formal_population(split, canonical, canonical)
            for selected in (canonical[:-1], canonical[:-1] + [sample(count, 24, split)],
                             canonical[:-1] + [replace(canonical[-1], true_class_id=23)]):
                with self.subTest(split=split), self.assertRaisesRegex(FinalEvaluationError, "complete canonical"):
                    validate_formal_population(split, selected, canonical)

    def test_no_held_out_image_io_without_verified_protocol(self):
        fake = replace(self.image(), split="test", local_path="data/raw/images/test/00/123.jpg")
        config = frozen_config()
        authorization = authorize_split("test", config, confirmation="test", checkpoint_sha256=SHA)
        with patch.object(final_runner.os, "open") as open_image:
            for token in (self.auth, authorization, None):
                with self.subTest(token=token), self.assertRaises(HeldOutAccessError):
                    verified_image_bytes(self.tmp, fake, token)
            with self.assertRaisesRegex(HeldOutAccessError, "preprocessing"):
                verify_frozen_protocol(authorization, config, fixture_protocol(preprocessing={
                    **fixture_protocol()["preprocessing"], "crop_size": [225]}))
            with redirect_stderr(io.StringIO()):
                self.assertEqual(evaluate_cli.main(["--split", "test", "--confirm-held-out", "test"]), 2)
            open_image.assert_not_called()

    def test_only_dataset_authorization_can_enable_fixture_held_out_image_access(self):
        fixture = self.image()
        fixture = replace(fixture, split="test", local_path="data/raw/images/test/00/123.jpg")
        path = self.tmp / fixture.local_path
        path.parent.mkdir(parents=True)
        path.write_bytes(b"generated fixture")
        config = frozen_config()
        authorized = authorize_split("test", config, confirmation="test", checkpoint_sha256=SHA)
        verified = verify_frozen_protocol(authorized, config, fixture_protocol())
        self.assertEqual(verified_image_bytes(self.tmp, fixture, verified), b"generated fixture")
        imported = authorize_split("test", config, confirmation="test",
                                   checkpoint_sha256=None, report_only=True)
        with self.assertRaisesRegex(HeldOutAccessError, "Report-only"):
            verify_frozen_protocol(imported, config, fixture_protocol())

    def test_integrity_abort_records_selection_and_prevents_inference(self):
        member = self.image()
        manifest = self.manifest(member)
        (self.tmp / member.local_path).write_bytes(b"changed after freezing")
        checkpoint = self.tmp / "mock.pt"
        checkpoint.write_bytes(b"placeholder")
        out = self.tmp / "outputs"
        with (patch.object(final_runner, "load_classifier", return_value=(object(), {})),
              patch.object(final_runner, "resolve_device", return_value="cpu"),
              patch.object(final_runner, "scientific_protocol", return_value=fixture_protocol()),
              patch.object(final_runner, "run_classifier") as inference,
              redirect_stderr(io.StringIO())):
            code = evaluate_cli.main(["--manifest", str(manifest), "--checkpoint", str(checkpoint),
                                      "--run-id", "integrity", "--output-root", str(out)])
        self.assertEqual(code, 2)
        inference.assert_not_called()
        run = out / "integrity/val"
        report = json.loads((run / "integrity_report.json").read_text())
        self.assertEqual((report["status"], report["verified"]), ("failed", 0))
        self.assertTrue((run / "selected_samples.csv").is_file())
        self.assertEqual(json.loads((run / "run_status.json").read_text())["status"], "failed")
        self.assertEqual(json.loads((run / "evaluation_metadata.json").read_text())["counts"]["attempted"], 0)

    def test_interruption_preserves_recorded_batch_and_marks_run(self):
        first, second = self.image(photo="123"), self.image(photo="456")
        manifest = self.manifest(first, second)
        checkpoint = self.tmp / "mock.pt"
        checkpoint.write_bytes(b"placeholder")
        out = self.tmp / "outputs"

        def interrupted(samples, *_args, on_batch, **_kwargs):
            on_batch([], [failure_row(samples[0], "input", OSError("fixture error"))])
            raise KeyboardInterrupt

        with (patch.object(final_runner, "load_classifier", return_value=(object(), {})),
              patch.object(final_runner, "resolve_device", return_value="cpu"),
              patch.object(final_runner, "scientific_protocol", return_value=fixture_protocol()),
              patch.object(final_runner, "run_classifier", side_effect=interrupted),
              redirect_stderr(io.StringIO())):
            code = evaluate_cli.main(["--manifest", str(manifest), "--checkpoint", str(checkpoint),
                                      "--run-id", "interrupted", "--output-root", str(out)])
        self.assertEqual(code, 130)
        run = out / "interrupted/val"
        self.assertEqual(load_failures(run / "failed_samples.csv")[0]["sample_id"], "123")
        counts = json.loads((run / "evaluation_metadata.json").read_text())["counts"]
        self.assertEqual((counts["selected"], counts["attempted"], counts["failed"]), (2, 1, 1))
        self.assertEqual(json.loads((run / "run_status.json").read_text())["status"], "interrupted")
        self.assertTrue((run / "RUN_INTERRUPTED.txt").is_file())

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_pipeline_cli_preserves_all_detector_errors_and_no_detection_outcomes(self):
        import torch
        from PIL import Image
        from wildquest import inference

        image = io.BytesIO()
        Image.new("RGB", (32, 32)).save(image, format="JPEG")
        members = [self.image(image.getvalue(), photo=str(i)) for i in range(1, 3)]
        manifest = self.manifest(*members)
        checkpoint = self.tmp / "mock.pt"
        torch.save({"model_state_dict": {}, "class_mapping": MAPPING,
                    "manifest_sha256": sha256_file(manifest)}, checkpoint)
        protocol = fixture_protocol("pipeline")
        out = self.tmp / "outputs"
        for kind in ("detector", "no_detection"):
            detector = SimpleNamespace(detect=lambda _: [])
            if kind == "detector":
                def detect(_):
                    raise RuntimeError("fixture detector failed")
                detector.detect = detect
            with (patch.object(inference, "EfficientNetClassifier"),
                  patch.object(final_runner, "build_megadetector", return_value=detector),
                  patch.object(final_runner, "inspect_megadetector", return_value=protocol["detector"]),
                  redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO())):
                code = evaluate_cli.main(["--mode", "pipeline", "--manifest", str(manifest),
                                          "--checkpoint", str(checkpoint), "--run-id", kind,
                                          "--no-figures", "--output-root", str(out)])
            self.assertEqual(code, 3)
            directory = out / kind / "val"
            failures = load_failures(directory / "failed_samples.csv", "val")
            self.assertEqual([f["error_stage"] for f in failures], [kind, kind])
            self.assertTrue((directory / "pipeline_outcomes.csv").is_file())
            status = json.loads((directory / "run_status.json").read_text())["status"]
            self.assertEqual(status, "failed" if kind == "detector" else "completed_without_predictions")


class CompatibilityTests(TempDirTestCase):
    def test_class_mapping_must_match_frozen_mapping(self):
        self.assertEqual(load_class_mapping(MAPPING_PATH), MAPPING)
        changed = json.loads(json.dumps(MAPPING))
        changed["id_to_label"]["0"], changed["id_to_label"]["1"] = (
            changed["id_to_label"]["1"], changed["id_to_label"]["0"])
        path = self.tmp / "mapping.json"
        path.write_text(json.dumps(changed), encoding="utf-8")
        with self.assertRaises(FinalEvaluationError):
            load_class_mapping(path)

    def test_manifest_hash_record_is_checked(self):
        manifest = self.tmp / "dataset_manifest.csv"
        manifest.write_text("a,b\n1,2\n", encoding="utf-8")
        (self.tmp / "dataset_manifest.sha256").write_text(f"{sha256_file(manifest)}  {manifest.name}\n")
        self.assertEqual(verify_manifest(manifest), sha256_file(manifest))
        (self.tmp / "dataset_manifest.sha256").write_text("0" * 64 + f"  {manifest.name}\n")
        with self.assertRaises(FinalEvaluationError):
            verify_manifest(manifest)

    def test_checkpoint_metadata_validation(self):
        good = {"model_state_dict": {}, "class_mapping": MAPPING, "manifest_sha256": SHA,
                "epoch": 11, "val_accuracy": 0.82}
        meta = check_checkpoint_metadata(good, MAPPING, SHA)
        self.assertEqual((meta["epoch"], meta["val_accuracy"]), (11, 0.82))
        for broken, message in (({**good, "manifest_sha256": "b" * 64}, "manifest"),
                                ({**good, "class_mapping": {}}, "class mapping"),
                                ({k: v for k, v in good.items() if k != "class_mapping"}, "missing")):
            with self.subTest(message=message), self.assertRaisesRegex(FinalEvaluationError, message):
                check_checkpoint_metadata(broken, MAPPING, SHA)

    def test_current_protocol_rejects_incompatible_checkpoint_preprocessing(self):
        from wildquest.classifier.dataset import LEGACY_PREPROCESSING, LETTERBOX_PREPROCESSING

        checkpoint = {"model_state_dict": {}, "class_mapping": MAPPING, "manifest_sha256": SHA}
        check_checkpoint_metadata({**checkpoint, "preprocessing": LEGACY_PREPROCESSING}, MAPPING, SHA)
        with self.assertRaisesRegex(FinalEvaluationError, "requires ImageNet center-crop preprocessing"):
            check_checkpoint_metadata({**checkpoint, "preprocessing": LETTERBOX_PREPROCESSING}, MAPPING, SHA)

    def test_config_validation(self):
        self.assertEqual(FinalEvaluationConfig.load(CODE / "configs/final_evaluation.json").batch_size, 64)
        for bad in ({"batch_size": 0}, {"review_threshold": 1.5}, {"device": "tpu"},
                    {"run_id": "../escape"}, {"checkpoint_sha256": "XYZ"}, {"unknown": 1}):
            with self.subTest(bad=bad), self.assertRaises(FinalEvaluationError):
                FinalEvaluationConfig.from_dict(bad)


class PredictionExportTests(TempDirTestCase):
    def test_row_keeps_probability_order_and_contract(self):
        probs = [i + 1 for i in range(25)]
        probs = [p / sum(probs) for p in probs]
        row = prediction_row(sample(0, 3), probs, cross_entropy=1.5)
        self.assertEqual([float(row[c]) for c in PROB_COLUMNS], [float(format(p, ".9g")) for p in probs])
        self.assertEqual(row["pred_class_id"], 24)
        self.assertEqual(row["confidence"], row["prob_24"])
        run = self.write_rows([(3, probs), (24, onehot(24))])
        result = evaluate_predictions(run / "predictions.csv")  # existing contract accepts it
        self.assertEqual(result.metrics["total"], 2)
        self.assertIn("top3_accuracy", result.metrics)

    def test_ties_choose_lowest_class_id(self):
        probs = [0.0] * 25
        probs[4] = probs[9] = 0.5
        self.assertEqual(prediction_row(sample(0, 9), probs)["pred_class_id"], 4)

    def test_invalid_probability_vectors_rejected(self):
        for probs, message in (([0.04] * 24, "expected 25"), ([1 / 25] * 24 + [math.nan], "finite"),
                               ([0.5] * 25, "sum"), ([-0.1, 1.1] + [0.0] * 23, r"\[0, 1\]")):
            with self.subTest(message=message), self.assertRaisesRegex(FinalEvaluationError, message):
                prediction_row(sample(0, 0), probs)

    def test_duplicates_and_mixed_splits_rejected(self):
        row = prediction_row(sample(1, 1), onehot(1))
        with self.assertRaisesRegex(FinalEvaluationError, "Duplicate"):
            write_prediction_files(self.tmp, [row, row], [], "val")
        other = prediction_row(sample(2, 1, split="test"), onehot(1))
        with self.assertRaisesRegex(FinalEvaluationError, "other splits"):
            write_prediction_files(self.tmp, [row, other], [], "val")

    def test_prediction_files_are_never_overwritten(self):
        row = prediction_row(sample(1, 1), onehot(1))
        write_prediction_files(self.tmp, [row], [], "val")
        with self.assertRaises(FileExistsError):
            write_prediction_files(self.tmp, [row], [], "val")

    def test_run_directory_is_never_reused(self):
        create_run_directory(self.tmp, "run1", "val")
        with self.assertRaisesRegex(FinalEvaluationError, "never overwritten"):
            create_run_directory(self.tmp, "run1", "val")

    def test_final_reports_require_ids_and_one_split(self):
        path = self.tmp / "p.csv"
        path.write_text("true_class_id,pred_class_id\n1,1\n", encoding="utf-8")
        with self.assertRaisesRegex(FinalEvaluationError, "sample_id"):
            load_records(path)
        run = self.write_rows([(1, onehot(1))])
        with self.assertRaisesRegex(FinalEvaluationError, "split"):
            load_records(run / "predictions.csv", expected_split="test")


class FailureRecordTests(TempDirTestCase):
    def test_missing_required_failure_file_or_columns(self):
        path = self.tmp / "failures.csv"
        self.assertEqual(load_failures(None), [])
        with self.assertRaisesRegex(FinalEvaluationError, "does not exist"):
            load_failures(path, "val")
        path.write_text("sample_id,split\ns, val\n")
        with self.assertRaisesRegex(FinalEvaluationError, "columns"):
            load_failures(path, "val")

    def test_invalid_failure_ids_classes_split_status_and_stage(self):
        path = self.tmp / "failures.csv"
        record = failure_row(sample(4, 0), "input", ValueError("fixture"))
        for rows, message in (
                ([record, record], "duplicate"),
                ([{**record, "sample_id": " "}], "empty"),
                ([{**record, "true_class_id": 25}], "class ID"),
                ([{**record, "split": "test"}], "split"),
                ([{**record, "status": "ok"}], "status"),
                ([{**record, "error_stage": ""}], "stage"),
                ([{**record, "error_type": ""}], "stage")):
            write_csv(path, FAILURE_FIELDS, rows)
            with self.subTest(message=message), self.assertRaisesRegex(FinalEvaluationError, message):
                load_failures(path, "val")
        write_csv(path, FAILURE_FIELDS, [record])
        with self.assertRaisesRegex(FinalEvaluationError, "overlaps"):
            load_failures(path, "val", successful_ids=[record["sample_id"]])

    def test_missing_unexpected_or_mislabeled_attempts_are_rejected(self):
        member, other = sample(0, 0), sample(1, 1)
        run = self.write_rows([(0, onehot(0))])
        rows = load_records(run / "predictions.csv", "val")
        for inventory, message in (([member, other], "Missing"),
                                   ([other], "unexpected"),
                                   ([replace(member, true_class_id=2)], "mismatched")):
            with self.subTest(message=message), self.assertRaisesRegex(FinalEvaluationError, message):
                reconcile_inventory(inventory, rows, [], "val")

    def test_cli_all_input_failures_preserves_artifacts_and_exit_status(self):
        run = self.write_rows([], failures=(0, 1, 2))
        out = self.tmp / "outputs"
        with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            result = evaluate_cli.main(["--from-predictions", str(run / "predictions.csv"),
                                        "--failures", str(run / "failed_samples.csv"),
                                        "--output-root", str(out), "--run-id", "all-failed",
                                        "--review-threshold", "0.8"])
        self.assertEqual(result, 3)
        directory = out / "all-failed/val"
        self.assertEqual(len((directory / "predictions.csv").read_text().splitlines()), 1)
        self.assertEqual(len(load_failures(directory / "failed_samples.csv")), 3)
        self.assertEqual(len((directory / "selected_samples.csv").read_text().splitlines()), 4)
        self.assertFalse((directory / "confidence_histogram.png").exists())
        self.assertFalse((directory / "confusion_matrix.png").exists())
        status = json.loads((directory / "run_status.json").read_text())
        meta = json.loads((directory / "evaluation_metadata.json").read_text())
        summary = json.loads((directory / "summary.json").read_text())
        self.assertEqual((status["status"], meta["status"], summary["status"]), ("failed",) * 3)
        self.assertFalse(meta["formal_result"])
        self.assertEqual(summary["counts"]["evaluated"], 0)
        self.assertEqual(summary["metrics"]["all_attempt_top1_recognition_accuracy"], 0)
        self.assertEqual(summary["metrics"]["all_attempt_top3_recognition_accuracy"], 0)
        self.assertEqual(summary["metrics"]["all_attempt_macro_f1"], 0)
        self.assertIsNone(summary["metrics"]["conditional_top1_accuracy"])
        self.assertIsNone(summary["metrics"]["conditional_top3_accuracy"])
        self.assertIsNone(summary["metrics"]["conditional_macro_f1"])
        self.assertIsNone(summary["bootstrap_95ci"])
        self.assertIsNone(summary["threshold_report"])


class MetricTests(TempDirTestCase):
    # true -> predicted: 0->0, 0->0, 0->1, 1->1, 2->3, 2->3, 4->3  (as in test_evaluation.py)
    SPECS = [(0, onehot(0)), (0, onehot(0)), (0, onehot(1, 0.6)), (1, onehot(1)),
             (2, onehot(3, 0.95)), (2, onehot(3, 0.7)), (4, onehot(3, 0.5))]

    def report(self, failures=(), threshold=None):
        run = self.write_rows(self.SPECS, failures=failures)
        fails = [failure_row(sample(1000 + k, t), "input", "x") for k, t in enumerate(failures)]
        return compute_split_report(run / "predictions.csv", split="val", failures=fails,
                                    review_threshold=threshold, high_confidence=0.9)

    def test_core_metrics_and_denominators(self):
        report = self.report(failures=(0, 1, 2))
        m, counts = report["summary"]["metrics"], report["summary"]["counts"]
        self.assertEqual((counts["attempted"], counts["evaluated"], counts["failed"]), (10, 7, 3))
        self.assertAlmostEqual(m["top1_accuracy"], 3 / 7)
        self.assertAlmostEqual(m["accuracy_over_attempted"], 3 / 10)
        per_class = {r["class_id"]: r for r in report["per_class"]}
        self.assertAlmostEqual(per_class[0]["precision"], 1.0)
        self.assertAlmostEqual(per_class[0]["recall"], 2 / 3)
        self.assertAlmostEqual(per_class[1]["precision"], 0.5)
        self.assertEqual(per_class[3]["false_positives"], 3)
        self.assertEqual(per_class[2]["false_negatives"], 2)
        self.assertEqual(per_class[2]["most_confused_as"], SPECIES[3])
        self.assertEqual(per_class[3]["most_common_false_positive_source"], SPECIES[2])
        f1 = {0: 0.8, 1: 2 / 3}
        self.assertAlmostEqual(m["macro_f1"], sum(f1.values()) / 25)  # 25-class macro average
        self.assertAlmostEqual(m["weighted_f1"], (3 * 0.8 + 1 * 2 / 3) / 7)
        self.assertEqual(report["confusion"][2][3], 2)  # rows = true, columns = predicted

    def test_failure_aware_top_k_macro_and_per_class_metrics(self):
        report = self.report(failures=(0, 1, 2))
        summary, rows = report["summary"], report["all_attempt_per_class"]
        metrics = summary["metrics"]
        self.assertAlmostEqual(metrics["all_attempt_top1_recognition_accuracy"], 3 / 10)
        self.assertAlmostEqual(metrics["conditional_top3_accuracy"], 4 / 7)
        self.assertAlmostEqual(metrics["all_attempt_top3_recognition_accuracy"], 4 / 10)
        self.assertAlmostEqual(metrics["all_attempt_macro_f1"], (4 / 6 + 2 / 4) / 25)
        self.assertEqual((rows[0]["support"], rows[0]["false_negatives"], rows[0]["predicted_count"]),
                         (4, 2, 2))
        self.assertEqual(rows[0]["precision"], 1)
        self.assertEqual(rows[0]["recall"], 0.5)
        self.assertEqual(summary["counts"]["failed_by_class_and_stage"]["2"]["input"], 1)

    def test_synthetic_cross_entropy_and_latency_provenance(self):
        rows, failures = synthetic_predictions(per_class=1, failures=1)
        prediction_path, _ = write_prediction_files(self.tmp, rows, failures, "synthetic")
        summary = compute_split_report(prediction_path, split="synthetic", failures=failures)["summary"]
        self.assertEqual(summary["metrics"]["cross_entropy_source"], "synthetic fixture probabilities")
        self.assertEqual(summary["latency_ms"]["source"], "Synthetic fixture timings")

    def test_top3_and_cross_entropy(self):
        probs = [0.0] * 25
        probs[5], probs[6], probs[7], probs[8] = 0.4, 0.3, 0.2, 0.1
        run = self.write_rows([(7, probs), (8, probs)])
        m = compute_split_report(run / "predictions.csv", split="val")["summary"]["metrics"]
        self.assertAlmostEqual(m["top3_accuracy"], 0.5)
        self.assertAlmostEqual(m["cross_entropy"], (-math.log(0.2) - math.log(0.1)) / 2, places=6)
        self.assertEqual(m["cross_entropy_source"], "probabilities (clamped at 1e-12)")

    def test_threshold_report_is_optional(self):
        self.assertIsNone(self.report()["summary"]["threshold_report"])
        t = self.report(threshold=0.9)["summary"]["threshold_report"]
        # confidences: 0.9, 0.9, 0.6, 0.9, 0.95, 0.7, 0.5 -> accepted 4 (3 correct)
        self.assertEqual((t["accepted"], t["uncertain"], t["high_confidence_incorrect"]), (4, 3, 1))
        self.assertAlmostEqual(t["accepted_accuracy"], 0.75)
        self.assertAlmostEqual(t["coverage"], 4 / 7)
        self.assertAlmostEqual(t["overall_accuracy_before_filtering"], 3 / 7)
        self.assertAlmostEqual(t["uncertain_accuracy"], 0.0)

    def test_threshold_report_needs_confidence(self):
        with self.assertRaises(FinalEvaluationError):
            threshold_report([{"confidence": None, "correct": True}], 0.5, 1)

    def test_error_analysis_and_examples_are_deterministic(self):
        report = self.report()
        s = report["summary"]
        self.assertEqual(s["top_confusions"][0]["count"], 2)
        self.assertEqual(s["high_confidence_errors"], 1)
        self.assertEqual(s["strongest_classes"][0]["class_id"], 0)
        first = select_examples(report["records"], "incorrect", 3, SPECIES)
        self.assertEqual(first, select_examples(report["records"], "incorrect", 3, SPECIES))
        self.assertEqual(first[0]["confidence"], 0.95)
        self.assertEqual(len({(e["true_species"], e["predicted_species"]) for e in first[:2]}), 2)
        correct = select_examples(report["records"], "correct", 2, SPECIES)
        self.assertEqual([e["true_species"] for e in correct], [SPECIES[0], SPECIES[1]])
        self.assertIn("CC0", correct[0]["attribution"])

    def test_bootstrap_is_reproducible(self):
        records = self.report()["records"]
        a = bootstrap_intervals(records, 50, seed=3)
        self.assertEqual(a, bootstrap_intervals(records, 50, seed=3))
        self.assertLessEqual(a["top1_accuracy"][0], a["top1_accuracy"][1])


class ReportFileTests(TempDirTestCase):
    def test_split_reports_and_labeled_confusion_matrix(self):
        rows, failures = synthetic_predictions(per_class=4, seed=1)
        run = self.tmp / "run"
        run.mkdir()
        write_prediction_files(run, rows, failures, "synthetic")
        report = compute_split_report(run / "predictions.csv", split="synthetic",
                                      failures=failures, review_threshold=0.8)
        files = write_split_reports(run, report, figures=False)
        for name in ("summary.json", "per_class.csv", "confusion_matrix.csv",
                     "top_confusions.csv", "mistakes.csv", "high_confidence_errors.csv",
                     "condition_analysis.csv", "examples_correct.csv", "report.md"):
            self.assertIn(name, files)
            self.assertTrue((run / name).is_file(), name)
        self.assertFalse((run / "confusion_matrix.png").exists())
        with (run / "confusion_matrix.csv").open(encoding="utf-8") as stream:
            matrix = list(csv.reader(stream))
        self.assertEqual(matrix[0][1], f"00:{SPECIES[0]}")
        self.assertEqual(matrix[25][0], f"24:{SPECIES[24]}")
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["counts"]["failed"], 2)
        self.assertEqual(summary["threshold_report"]["threshold"], 0.8)
        self.assertIn("Synthetic fixture", (run / "report.md").read_text(encoding="utf-8"))

    @unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib not installed")
    def test_figures_are_written(self):
        rows, failures = synthetic_predictions(per_class=4, seed=2)
        run = self.tmp / "run"
        run.mkdir()
        write_prediction_files(run, rows, failures, "synthetic")
        report = compute_split_report(run / "predictions.csv", split="synthetic", failures=failures)
        history = self.tmp / "history.csv"
        history.write_text("epoch,stage,train_loss,train_accuracy,val_loss,val_accuracy\n"
                           "1,head,2.0,0.4,1.8,0.5\n2,fine_tune,1.0,0.7,1.1,0.7\n", encoding="utf-8")
        files = write_split_reports(run, report, figures=True, training_history=history)
        for name in ("per_class_metrics.png", "strongest_weakest.png", "top_confusions.png",
                     "confidence_histogram.png", "latency_histogram.png", "training_curves.png"):
            self.assertIn(name, files)
            self.assertGreater((run / name).stat().st_size, 10_000)

    def test_metadata_records_reproducibility_fields(self):
        auth = authorize_split("val", FinalEvaluationConfig(run_id="dev-x"), confirmation=None,
                               checkpoint_sha256=None)
        meta = build_metadata(authorization=auth, config=FinalEvaluationConfig(run_id="dev-x"),
                              mode="classifier", counts={"attempted": 3}, command=["evaluate"],
                              checkpoint_sha256=SHA, manifest_sha256=SHA, mapping=MAPPING,
                              training_metadata={"epoch": 11})
        json.dumps(meta, allow_nan=False, default=str)
        for key in ("git", "evaluation_date_utc", "classifier", "dataset", "environment",
                    "preprocessing", "batch_size", "seed", "evaluation_config", "command"):
            self.assertIn(key, meta)
        self.assertEqual((meta["split"], meta["held_out"], meta["run_id"]), ("val", False, "dev-x"))
        self.assertEqual(meta["classifier"]["checkpoint_sha256"], SHA)
        self.assertEqual(meta["dataset"]["class_mapping"], MAPPING)
        self.assertIn("python", meta["environment"])


class ComparisonTests(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self.populations = {}
        counts = {"test": 50, "dmv_test": 25}
        for module, attr, value in (
                (final_reporting, "FORMAL_COUNTS", counts),
                (final_reporting, "canonical_population", lambda split: (self.populations[split], SHA))):
            patcher = patch.object(module, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def make_run(self, name, split, seed=1, protocol=None, specs=None):
        mode = "classifier" if protocol is None else protocol["mode"]
        if specs is None:
            size = 50 if split == "test" else 25
            specs = [(i % 25, (i + (seed if i % 4 == 0 else 0)) % 25) for i in range(size)]
        samples = [sample(i, true, split) for i, (true, _) in enumerate(specs)]
        run = self.tmp / name / split
        run.mkdir(parents=True)
        pipeline_rows = None
        if mode == "pipeline":
            pipeline_rows = [
                pipeline_record(member, SimpleNamespace(status="ok", errors=(),
                                predictions=(PipelineTests.animal(pred, 0.8, 0.5, (0, 0, 4, 4)),)), 1.0)
                for member, (_, pred) in zip(samples, specs)]
            write_csv(run / "pipeline_outcomes.csv", PIPELINE_FIELDS, pipeline_rows)
            write_prediction_files(run, pipeline_rows, [], split, columns=PIPELINE_FIELDS)
        else:
            rows = [prediction_row(member, onehot(pred)) for member, (_, pred) in zip(samples, specs)]
            write_prediction_files(run, rows, [], split)
        evaluate_cli._write_inventory(run, samples)
        origin = "dataset" if protocol else ("synthetic" if split == "synthetic" else "imported")
        kwargs = {}
        if protocol:
            self.populations.setdefault(split, samples)
            confidence = protocol["confidence_policy"]
            config = frozen_config(mode=mode, frozen_protocol=protocol, run_id=name,
                                   checkpoint_sha256=protocol["checkpoint_sha256"],
                                   review_threshold=confidence["review_threshold"],
                                   high_confidence=confidence["high_confidence_cutoff"],
                                   bootstrap_resamples=protocol["bootstrap"]["resamples"])
            if mode == "pipeline":
                config = replace(config, pipeline=replace(
                    config.pipeline, detector_threshold=protocol["detector"]["detector_threshold"]))
            auth = authorize_split(split, config, confirmation=split,
                                   checkpoint_sha256=protocol["checkpoint_sha256"])
            auth = verify_frozen_protocol(auth, config, protocol)
            kwargs = {"checkpoint_sha256": protocol["checkpoint_sha256"],
                      "manifest_sha256": SHA, "mapping": MAPPING, "protocol": protocol,
                      "mapping_sha256": protocol["class_mapping_sha256"],
                      "predictions_source": "manifest", "detector": protocol["detector"]}
            write_json(run / "integrity_report.json", {
                "status": "verified", "failures": [], "split": split, "selected": len(samples),
                "verified": len(samples), **{k: protocol[k] for k in
                                             ("manifest_sha256", "class_mapping_sha256", "checkpoint_sha256")}})
        else:
            config = FinalEvaluationConfig(run_id=name)
            auth = authorize_split(split, config, confirmation=split if split in FORMAL_COUNTS else None,
                                   checkpoint_sha256=None, report_only=True)
        report = compute_split_report(run / "predictions.csv", split=split, mode=mode, origin=origin,
                                      pipeline_records=pipeline_rows)
        summary = report["summary"]
        summary["counts"]["selected"] = len(samples)
        write_split_reports(run, report, figures=False)
        evaluate_cli._finish(run, origin, {"authorization": auth, "config": config, "mode": mode,
                                           "counts": summary["counts"], **kwargs}, "completed")
        return run, summary

    def test_general_vs_dmv_comparison(self):
        general, sg = self.make_run("r", "test", protocol=fixture_protocol())
        dmv, sd = self.make_run("r", "dmv_test", seed=2, protocol=fixture_protocol())
        comparison = compare_runs(general, dmv, bootstrap_resamples=20, seed=0)
        overall = {r["metric"]: r for r in comparison["overall"]}
        self.assertAlmostEqual(overall["conditional_top1_accuracy"]["difference"],
                               sd["metrics"]["top1_accuracy"] - sg["metrics"]["top1_accuracy"])
        self.assertEqual((comparison["first"]["label"], comparison["second"]["label"]),
                         ("General test", "DMV test"))
        self.assertIsNone(comparison["pooled_headline"])
        self.assertFalse(comparison["development_fixture"])
        self.assertEqual(len(comparison["per_class"]), 25)
        self.assertEqual(comparison["difference_bootstrap_95ci"]["resamples"], 5)
        self.assertTrue(comparison["observations"])
        out = self.tmp / "cmp"
        self.assertIn("comparison.md", write_comparison(comparison, out, figures=HAS_MATPLOTLIB))
        with self.assertRaises(FinalEvaluationError):
            write_comparison(comparison, out, figures=False)

    def test_formal_comparison_rejects_wrong_order_and_modes(self):
        general, _ = self.make_run("a", "test", protocol=fixture_protocol())
        dmv, _ = self.make_run("b", "dmv_test", protocol=fixture_protocol())
        with self.assertRaisesRegex(FinalEvaluationError, "General test first"):
            compare_runs(dmv, general)
        same, _ = self.make_run("same", "test", protocol=fixture_protocol())
        with self.assertRaisesRegex(FinalEvaluationError, "General test first"):
            compare_runs(general, same)
        pipe, _ = self.make_run("pipe", "dmv_test", protocol=fixture_protocol("pipeline"))
        with self.assertRaisesRegex(FinalEvaluationError, "Incompatible.*mode"):
            compare_runs(general, pipe)

    def test_formal_comparison_rejects_scientific_setting_mismatches(self):
        protocol = fixture_protocol()
        general, _ = self.make_run("classifier", "test", protocol=protocol)
        for label, changed in (
                ("checkpoint_sha256", fixture_protocol(checkpoint="b" * 64)),
                ("preprocessing", fixture_protocol(preprocessing={**protocol["preprocessing"], "crop_size": [225]})),
                ("confidence_policy", fixture_protocol(confidence_policy={"review_threshold": 0.7,
                                                                           "high_confidence_cutoff": 0.9})),
                ("runtime", fixture_protocol(runtime={**protocol["runtime"], "threads": 4}))):
            dmv, _ = self.make_run(label, "dmv_test", protocol=changed)
            with self.subTest(label=label), self.assertRaisesRegex(FinalEvaluationError, label):
                compare_runs(general, dmv, allow_different_models=True)

    def test_formal_comparison_rejects_detector_settings_and_model_hash(self):
        protocol = fixture_protocol("pipeline")
        general, _ = self.make_run("detector", "test", protocol=protocol)
        dmv, _ = self.make_run("matching", "dmv_test", protocol=protocol)
        self.assertFalse(compare_runs(general, dmv)["development_fixture"])
        for key, value in (("detector_threshold", 0.3), ("onnx_sha256", "b" * 64),
                           ("bundle_manifest_sha256", "c" * 64), ("version", "v7")):
            changed = {**protocol, "detector": {**protocol["detector"], key: value}}
            dmv, _ = self.make_run(key, "dmv_test", protocol=changed)
            with self.subTest(key=key), self.assertRaisesRegex(FinalEvaluationError, "Incompatible.*detector"):
                compare_runs(general, dmv)

    def test_formal_comparison_rejects_missing_metadata_and_imported_splits(self):
        general, _ = self.make_run("a", "test", protocol=fixture_protocol())
        dmv, _ = self.make_run("b", "dmv_test")
        with self.assertRaisesRegex(FinalEvaluationError, "authorized dataset inference"):
            compare_runs(general, dmv, allow_different_models=True)
        missing, _ = self.make_run("no-metadata", "dmv_test", protocol=fixture_protocol())
        (missing / "evaluation_metadata.json").unlink()
        with self.assertRaisesRegex(FinalEvaluationError, "metadata"):
            compare_runs(general, missing)
        missing_field, _ = self.make_run("missing-field", "dmv_test", protocol=fixture_protocol())
        meta = missing_field / "evaluation_metadata.json"
        document = json.loads(meta.read_text())
        del document["preprocessing"]
        meta.write_text(json.dumps(document))
        with self.assertRaisesRegex(FinalEvaluationError, "preprocessing"):
            compare_runs(general, missing_field)

    def test_formal_comparison_rejects_incomplete_mislabeled_and_truncated_results(self):
        general, _ = self.make_run("a", "test", protocol=fixture_protocol())
        dmv, _ = self.make_run("b", "dmv_test", protocol=fixture_protocol())
        for marker in ("RUN_FAILED.txt", "RUN_INTERRUPTED.txt", "RUN_INCOMPLETE.txt"):
            path = dmv / marker
            path.touch()
            with self.subTest(marker=marker), self.assertRaisesRegex(FinalEvaluationError, "incomplete"):
                compare_runs(general, dmv)
            path.unlink()
        state_path = dmv / "run_status.json"
        state = state_path.read_text()
        state_path.write_text(json.dumps({"status": "running"}))
        with self.assertRaisesRegex(FinalEvaluationError, "not completed"):
            compare_runs(general, dmv)
        state_path.write_text(state)
        metadata_path = dmv / "evaluation_metadata.json"
        metadata = metadata_path.read_text()
        metadata_path.write_text(json.dumps({**json.loads(metadata), "split": "val"}))
        with self.assertRaisesRegex(FinalEvaluationError, "metadata disagree"):
            compare_runs(general, dmv)
        metadata_path.write_text(metadata)
        predictions = dmv / "predictions.csv"
        predictions.write_text("\n".join(predictions.read_text().splitlines()[:-1]) + "\n")
        with self.assertRaisesRegex(FinalEvaluationError, "Missing"):
            compare_runs(general, dmv)
        truncated, _ = self.make_run("subset", "dmv_test", protocol=fixture_protocol(),
                                     specs=[(0, 0), (1, 1)])
        with self.assertRaisesRegex(FinalEvaluationError, "noncanonical"):
            compare_runs(general, truncated)

    def test_comparison_uses_complete_confusion_counts(self):
        first, _ = self.make_run("a", "synthetic", specs=[(0, 24)] * 7)
        second, _ = self.make_run("b", "synthetic",
                                  specs=[(i, i + 1) for i in range(15) for _ in range(2)] + [(0, 24)])
        comparison = compare_runs(first, second)
        row = next(r for r in comparison["confusions"] if r["predicted_species"] == SPECIES[24])
        self.assertEqual((row["in_top_list"], row["count_first"], row["count_second"]), ("first only", 7, 1))
        self.assertAlmostEqual(row["share_second"], 1 / 3)

    def test_cli_end_to_end_with_synthetic_runs(self):
        out = self.tmp / "outputs"
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            for run_id in ("demo-a", "demo-b"):
                self.assertEqual(evaluate_cli.main(["--synthetic-demo", "--no-figures",
                                                    "--output-root", str(out), "--run-id", run_id]), 0)
            # Same run ID again: refused, nothing overwritten.
            self.assertEqual(evaluate_cli.main(["--synthetic-demo", "--no-figures",
                                                "--output-root", str(out), "--run-id", "demo-a"]), 2)
            self.assertEqual(compare_cli.main(["--general", str(out / "demo-a/synthetic"),
                                               "--dmv", str(out / "demo-b/synthetic"),
                                               "--output-dir", str(out / "cmp"),
                                               "--bootstrap-resamples", "0", "--no-figures"]), 0)
        meta = json.loads((out / "demo-a/synthetic/evaluation_metadata.json").read_text())
        self.assertEqual((meta["split"], meta["predictions_source"]), ("synthetic", "synthetic_predictions()"))
        cmp_summary = json.loads((out / "cmp/comparison_summary.json").read_text())
        self.assertTrue(cmp_summary["development_fixture"])
        self.assertNotEqual(cmp_summary["first"]["label"], cmp_summary["second"]["label"])

    def test_cli_rescores_existing_predictions(self):
        run = self.write_rows(MetricTests.SPECS, failures=(5,))
        out = self.tmp / "outputs"
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            code = evaluate_cli.main(["--split", "val", "--from-predictions", str(run / "predictions.csv"),
                                      "--failures", str(run / "failed_samples.csv"), "--no-figures",
                                      "--output-root", str(out), "--run-id", "rescore"])
        self.assertEqual(code, 0)
        summary = json.loads((out / "rescore/val/summary.json").read_text())
        self.assertEqual([summary["counts"][k] for k in ("attempted", "evaluated", "failed")], [8, 7, 1])
        self.assertEqual(summary["origin"], "imported")
        metadata = json.loads((out / "rescore/val/evaluation_metadata.json").read_text())
        self.assertEqual(metadata["population_provenance"], "supplied_outcomes_only")
        self.assertFalse(metadata["formal_result"])


class PipelineTests(TempDirTestCase):
    @staticmethod
    def animal(class_id, conf, det_conf, box):
        ranks = [class_id] + [i for i in (1, 2, 4) if i != class_id][:2]
        top3 = tuple(SimpleNamespace(class_id=c, confidence=p)
                     for c, p in zip(ranks, (conf, (1-conf)/2, (1-conf)/4)))
        return SimpleNamespace(detection=SimpleNamespace(confidence=det_conf, box=box),
                               classification=SimpleNamespace(primary=top3[0], top3=top3))

    def test_primary_detection_ignores_ground_truth(self):
        animals = [self.animal(5, 0.9, 0.6, (0, 0, 10, 10)),
                   self.animal(7, 0.8, 0.9, (0, 0, 5, 5)),
                   self.animal(9, 0.8, 0.9, (0, 0, 20, 20))]
        self.assertEqual(select_primary_detection(animals), 2)  # same confidence -> larger box
        self.assertIsNone(select_primary_detection([]))

    def test_pipeline_outcomes(self):
        s = sample(0, 9)
        ok = SimpleNamespace(status="ok", errors=(), predictions=(self.animal(9, 0.9, 0.8, (0, 0, 4, 4)),))
        self.assertEqual(pipeline_record(s, ok, 12.0)["outcome"], "recognized")
        wrong = SimpleNamespace(status="ok", errors=(), predictions=(self.animal(4, 0.9, 0.8, (0, 0, 4, 4)),))
        record = pipeline_record(s, wrong, 12.0)
        self.assertEqual((record["outcome"], record["top3_correct"]), ("misidentified", 0))
        none = SimpleNamespace(status="no_detection", errors=(), predictions=())
        self.assertEqual(pipeline_record(s, none, 3.0)["outcome"], "no_detection")
        crop_fail = SimpleNamespace(status="error", predictions=(),
                                    errors=(SimpleNamespace(stage="crop", detection_index=0),))
        record = pipeline_record(s, crop_fail, 3.0)
        self.assertEqual((record["outcome"], record["detections"]), ("crop_or_classifier_error", 1))
        bad_input = SimpleNamespace(status="error", predictions=(),
                                    errors=(SimpleNamespace(stage="input", detection_index=None),))
        self.assertEqual(pipeline_record(s, bad_input, 1.0)["outcome"], "input_error")

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_all_detector_failures_and_all_no_detections_are_distinct(self):
        from wildquest.inference.pipeline import InferenceError, PhotoInferenceResult

        for kind in ("detector", "no_detection"):
            with self.subTest(kind=kind):
                directory = self.tmp / kind
                directory.mkdir()
                result = (PhotoInferenceResult("no_detection") if kind == "no_detection" else
                          PhotoInferenceResult("error", errors=(
                              InferenceError("detector", "RuntimeError", "fixture detector failed"),)))
                pipeline = SimpleNamespace(predict=lambda _: result)
                records = run_pipeline([sample(1, 0), sample(2, 1)], pipeline, root=self.tmp)
                failures = [{key: r[key] for key in FAILURE_FIELDS} for r in records]
                path, failures_path = write_prediction_files(directory, [], failures, "val",
                                                             columns=PIPELINE_FIELDS)
                failures = load_failures(failures_path, "val")
                summary = compute_split_report(path, split="val", mode="pipeline",
                                               pipeline_records=records, failures=failures)["summary"]
                self.assertEqual(summary["counts"]["attempted"], 2)
                self.assertEqual(summary["metrics"]["all_attempt_top3_recognition_accuracy"], 0)
                self.assertIsNone(summary["pipeline"]["conditional_classification_accuracy"])
                if kind == "no_detection":
                    self.assertEqual(summary["status"], "completed_without_predictions")
                    self.assertEqual(summary["counts"]["error_samples"], 0)
                else:
                    self.assertEqual(summary["status"], "failed")
                    self.assertEqual(summary["counts"]["error_samples"], 2)
                    self.assertEqual(failures[0]["error_message"], "fixture detector failed")

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_original_detection_index_skips_failed_higher_ranked_detection(self):
        from wildquest.inference.pipeline import InferenceError, PhotoInferenceResult

        chosen = self.animal(3, 0.8, 0.7, (0, 0, 10, 10))
        error = InferenceError("classifier", "RuntimeError", "classification failed", 0)
        result = PhotoInferenceResult("partial", predictions=(chosen,), errors=(error,))
        record = pipeline_record(sample(0, 5), result, 1.0)
        self.assertEqual((record["primary_detection_index"], record["primary_classified_index"]), (1, 0))
        self.assertEqual(json.loads(record["stage_errors"])[0]["message"], "classification failed")
        incomplete = SimpleNamespace(status="partial", predictions=(chosen,), errors=(error,))
        self.assertEqual(pipeline_record(sample(0, 5), incomplete, 1.0)["primary_detection_index"], "")

    def test_pipeline_end_to_end_denominators(self):
        from wildquest.evaluation.final_runner import PIPELINE_FIELDS, run_pipeline

        outcomes = {0: SimpleNamespace(status="ok", errors=(), predictions=(self.animal(0, 0.9, 0.8, (0, 0, 4, 4)),)),
                    1: SimpleNamespace(status="ok", errors=(), predictions=(self.animal(3, 0.7, 0.8, (0, 0, 4, 4)),)),
                    2: SimpleNamespace(status="no_detection", errors=(), predictions=()),
                    3: SimpleNamespace(status="ok", errors=(), predictions=(self.animal(3, 0.8, 0.8, (0, 0, 4, 4)),))}
        samples = [sample(k, t) for k, t in enumerate((0, 1, 2, 3))]
        fake = SimpleNamespace(predict=lambda path: outcomes[int(Path(path).stem)])
        records = run_pipeline(samples, fake, root=self.tmp)
        ok = [r for r in records if r["status"] == "ok"]
        failures = [{k: records[2][k] for k in FAILURE_FIELDS}]
        write_prediction_files(self.tmp, ok, failures, "val", columns=PIPELINE_FIELDS)
        report = compute_split_report(self.tmp / "predictions.csv", split="val", failures=failures,
                                      mode="pipeline", pipeline_records=records)
        p, m = report["summary"]["pipeline"], report["summary"]["metrics"]
        self.assertEqual(p["outcomes"]["recognized"], 2)
        self.assertAlmostEqual(p["end_to_end_recognition_accuracy"], 2 / 4)
        self.assertAlmostEqual(p["detection_coverage"], 3 / 4)
        self.assertAlmostEqual(p["conditional_classification_accuracy"], 2 / 3)
        self.assertAlmostEqual(m["accuracy_over_attempted"], 2 / 4)
        # The mock top-3 is (prediction, 1, 2): sample 1 (true class 1) is a top-3 hit.
        self.assertAlmostEqual(m["top3_accuracy"], 3 / 3)
        self.assertAlmostEqual(p["end_to_end_top3_accuracy"], 3 / 4)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class ClassifierRunnerTests(TempDirTestCase):
    def test_all_classifier_failures_are_preserved(self):
        import torch
        from PIL import Image

        class Broken(torch.nn.Module):
            def forward(self, _):
                raise RuntimeError("fixture classifier failure")

        members = [sample(i, i) for i in range(3)]
        for member in members:
            path = self.tmp / member.local_path
            path.parent.mkdir(exist_ok=True)
            Image.new("RGB", (32, 32)).save(path)
        rows, failures = run_classifier(members, Broken(), torch.device("cpu"), batch_size=2,
                                        num_workers=0, seed=2, root=self.tmp)
        self.assertFalse(rows)
        path, failed_path = write_prediction_files(self.tmp, rows, failures, "val")
        failures = load_failures(failed_path, "val")
        report = compute_split_report(path, split="val", failures=failures, inventory=members)
        self.assertEqual(report["summary"]["counts"]["failed_by_stage"], {"classifier": 3})
        self.assertEqual(failures[2]["error_message"], "fixture classifier failure")
        self.assertIsNone(report["summary"]["metrics"]["conditional_top1_accuracy"])

    def test_mock_model_predictions_and_failed_images(self):
        import torch
        from PIL import Image

        from wildquest.evaluation.final_runner import run_classifier

        for k in range(3):
            Image.new("RGB", (300, 260), (20 * k, 100, 50)).save(self.tmp / f"{k}.jpg")
        (self.tmp / "3.jpg").write_bytes(b"not an image")
        samples = [Sample(f"id{k}", "val", f"{k}.jpg", k) for k in range(4)]

        class Mock(torch.nn.Module):
            def forward(self, x):  # always predicts class 1 with a fixed margin
                logits = torch.zeros(x.shape[0], 25)
                logits[:, 1] = 5.0
                return logits

        rows, failures = run_classifier(samples, Mock().eval(), torch.device("cpu"),
                                        batch_size=2, num_workers=0, seed=0, root=self.tmp)
        self.assertEqual([r["sample_id"] for r in rows], ["id0", "id1", "id2"])
        self.assertEqual([(f["sample_id"], f["error_stage"]) for f in failures], [("id3", "input")])
        self.assertEqual({r["pred_class_id"] for r in rows}, {1})
        expected_loss = math.log(math.exp(5) + 24)  # -log softmax of class 0
        self.assertAlmostEqual(float(rows[0]["cross_entropy"]), expected_loss, places=4)
        self.assertTrue(all(float(r["latency_ms"]) >= 0 for r in rows))
        write_prediction_files(self.tmp, rows, failures, "val")
        report = compute_split_report(self.tmp / "predictions.csv", split="val", failures=failures)
        self.assertEqual(report["summary"]["counts"]["failed"], 1)
        self.assertAlmostEqual(report["summary"]["metrics"]["top1_accuracy"], 1 / 3)

    def test_load_classifier_validates_checkpoint(self):
        import torch

        from wildquest.classifier.model import build_model
        from wildquest.evaluation.final_runner import load_classifier

        path = self.tmp / "best.pt"
        torch.save({"model_state_dict": build_model(pretrained=False).state_dict(),
                    "class_mapping": MAPPING, "manifest_sha256": SHA, "epoch": 3}, path)
        model, training = load_classifier(path, MAPPING, SHA, torch.device("cpu"))
        self.assertEqual(training["epoch"], 3)
        self.assertFalse(model.training)
        with self.assertRaisesRegex(FinalEvaluationError, "manifest"):
            load_classifier(path, MAPPING, "b" * 64, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
