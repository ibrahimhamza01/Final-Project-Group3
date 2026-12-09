"""Exercise the V2 formal entry points with generated images and mock production models."""

import csv
import hashlib
import importlib.util
import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))

from wildquest.evaluation import final_reporting, final_runner, final_v2
from wildquest.evaluation.final_reporting import (
    compare_runs, compute_split_report, load_failures, load_run, write_split_reports,
)
from wildquest.evaluation.final_runner import (
    FinalEvaluationConfig, FinalEvaluationError, HeldOutAccessError, ImageIntegrityError,
    authorize_split, load_split_samples, verified_image_bytes, verify_frozen_protocol,
)
from wildquest.evaluation.final_v2_fixtures import synthetic_v2
from wildquest.evaluation.final_v2_reporting import (
    add_v2_report, calibration, cluster_intervals, reconcile_evidence, v2_statistics,
)

SPEC = importlib.util.spec_from_file_location("evaluate_final_model_v2_tests", CODE / "scripts/evaluate_final_model.py")
CLI = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CLI)


def config_path(mode):
    return CODE / "configs" / f"final_evaluation_{mode}_v1.json"


class FormalV2Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = FinalEvaluationConfig.load(config_path("v2_standalone"))
        self.adaptive = FinalEvaluationConfig.load(config_path("v2_adaptive"))

    def synthetic_run(self, config):
        args = CLI.parse_args(["--config", str(config_path(config.mode)), "--synthetic-demo", "--no-figures"])
        resolve = FinalEvaluationConfig.resolve

        def fixture_output(obj, path):
            return self.root / path if path == obj.output_root else resolve(obj, path)

        with patch.object(CLI, "ROOT", self.root), patch.object(
                FinalEvaluationConfig, "resolve", autospec=True,
                side_effect=fixture_output), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return CLI.run(args)

    def fixture_protocol(self):
        settings = final_v2.load_production_settings(self.config)
        return final_v2.v2_protocol(self.config, settings, final_v2.MANIFEST_SHA256, final_v2.MAPPING_SHA256,
                                    torch.device("cpu"))

    def test_unapproved_configs_and_wrong_confirmation_stop_before_image_or_checkpoint(self):
        for config in (self.config, self.adaptive):
            unapproved = self.root / f"{config.mode}-unapproved.json"
            unapproved.write_text(json.dumps(replace(config, final_model_selected=False).to_dict()))
            for split in ("test", "dmv_test"):
                for args in ([], ["--confirm-held-out", split], ["--confirm-held-out", "val"]):
                    with self.subTest(mode=config.mode, split=split, args=args):
                        path = unapproved if args == ["--confirm-held-out", split] else config_path(config.mode)
                        parsed = CLI.parse_args(["--config", str(path), "--split", split, *args])
                        with patch.object(CLI, "sha256_file") as checkpoint_hash, patch.object(
                                CLI, "read_verified_manifest") as manifest, patch.object(
                                final_v2, "verified_image_bytes") as image:
                            with self.assertRaises(HeldOutAccessError):
                                CLI.run(parsed)
                            checkpoint_hash.assert_not_called()
                            manifest.assert_not_called()
                            image.assert_not_called()

    def test_frozen_mismatch_subset_override_duplicate_and_checksum(self):
        protocol = self.fixture_protocol()
        config = replace(self.config, final_model_selected=True, frozen_protocol=protocol, device="cpu")
        for flags in (["--limit", "2"], ["--device", "cpu"], ["--output-root", "outputs/elsewhere"]):
            path = self.root / "frozen.json"
            path.write_text(json.dumps(config.to_dict()))
            args = CLI.parse_args(["--config", str(path), "--split", "test", "--confirm-held-out", "test", *flags])
            with patch.object(CLI, "sha256_file") as digest, self.assertRaises(HeldOutAccessError):
                CLI.run(args)
            digest.assert_not_called()
        auth = authorize_split("test", config, confirmation="test", checkpoint_sha256=config.checkpoint_sha256)
        other = authorize_split("dmv_test", config, confirmation="dmv_test",
                                checkpoint_sha256=config.checkpoint_sha256)
        self.assertNotEqual(auth.run_id, other.run_id)
        photo = b"synthetic jpg bytes"
        samples, _, _ = synthetic_v2(self.config)
        sample = replace(samples[0], sample_id="99", photo_id="99", split="test",
                         local_path="data/raw/images/test/00/99.jpg", file_sha256=hashlib.sha256(photo).hexdigest())
        target = self.root / sample.local_path
        target.parent.mkdir(parents=True)
        target.write_bytes(photo)
        with self.assertRaises(HeldOutAccessError):
            verified_image_bytes(self.root, sample, auth)
        with self.assertRaisesRegex(HeldOutAccessError, "confidence_policy"):
            verify_frozen_protocol(auth, config, {**protocol, "confidence_policy": {}})
        verified = verify_frozen_protocol(auth, config, protocol)
        self.assertEqual(verified_image_bytes(self.root, sample, verified), photo)
        target.write_bytes(b"corrupted")
        with self.assertRaisesRegex(ImageIntegrityError, "checksum mismatch"):
            verified_image_bytes(self.root, sample, verified)
        target.unlink()
        target.symlink_to(self.root / "synthetic.jpg")
        with self.assertRaises(ImageIntegrityError):
            verified_image_bytes(self.root, sample, verified)
        directory = final_runner.create_run_directory(self.root / "outputs", auth.run_id, auth.split)
        (directory / "run_status.json").write_text('{"status":"completed"}')
        with self.assertRaisesRegex(FinalEvaluationError, "already exists"):
            final_runner.create_run_directory(self.root / "outputs", auth.run_id, auth.split)

    def test_fake_canonical_population_rejects_reordered_manifest_bytes_and_missing_photos(self):
        protocol = self.fixture_protocol()
        config = replace(self.config, final_model_selected=True, frozen_protocol=protocol, device="cpu")
        auth = authorize_split("test", config, confirmation="test", checkpoint_sha256=config.checkpoint_sha256)
        names = final_v2.load_species()
        header = "class_id,split,photo_id,scientific_name,local_path,file_sha256,extension,group\n"
        lines = [f"{i},test,{i},{name},data/raw/images/test/{i:02d}/{i}.jpg,{'a' * 64},jpg,bird\n"
                 for i, name in enumerate(names)]
        manifest = self.root / "manifest.csv"
        canonical = (header + "".join(lines)).encode()
        digest = hashlib.sha256(canonical).hexdigest()
        manifest.write_bytes(canonical)
        manifest.with_suffix(".sha256").write_text(f"{digest}  {manifest.name}\n")
        with patch.object(final_runner, "CANONICAL_MANIFEST", manifest), patch.dict(final_runner.FORMAL_COUNTS, test=25):
            self.assertEqual(len(load_split_samples(manifest, "test", auth)), 25)
            changed = (header + "".join(lines[::-1])).encode()
            with self.assertRaisesRegex(FinalEvaluationError, "canonical frozen manifest hash"):
                load_split_samples(manifest, "test", auth, verified_manifest=(changed, hashlib.sha256(changed).hexdigest()))
            with self.assertRaisesRegex(FinalEvaluationError, "complete canonical population"):
                load_split_samples(manifest, "test", auth, verified_manifest=(canonical[:-len(lines[-1])], digest))

    def test_detector_is_only_constructed_for_adaptive_and_checks_pinned_config(self):
        with patch.object(final_v2, "load_v2_classifier") as classifier, patch.object(
                final_v2, "load_v2_detector") as detector:
            classifier.return_value.species = final_v2.load_species()
            final_v2.load_pipeline(final_v2.load_production_settings(self.config), torch.device("cpu"))
            detector.assert_not_called()
            final_v2.load_pipeline(final_v2.load_production_settings(self.adaptive), torch.device("cpu"))
            self.assertEqual(detector.call_args.args[0]["threshold"], .20)
        with patch.object(final_v2, "sha256_file", return_value="0" * 64):
            with self.assertRaisesRegex(FinalEvaluationError, "selected policies changed"):
                final_v2.load_production_settings(self.adaptive)

    def test_adaptive_metrics_routes_and_denominators_against_hand_count(self):
        run = self.synthetic_run(self.adaptive)
        data = load_run(run)
        metrics = data["summary"]["metrics"]
        # Available IDs: 0,1,2,3,4,5,8. Correct: 0,4,8. Abstains: 8.
        self.assertEqual(metrics["all_attempt_top1_recognition_accuracy"], 3 / 11)
        self.assertEqual(metrics["conditional_top1_accuracy"], 3 / 7)
        self.assertEqual(metrics["all_attempt_top3_recognition_accuracy"], 7 / 11)
        self.assertEqual(metrics["abstention_aware_top1"], 2 / 11)
        self.assertEqual(metrics["abstention_aware_top3"], 6 / 11)
        self.assertEqual(metrics["accepted_accuracy"], 2 / 6)
        self.assertEqual(metrics["acceptance_coverage"], 6 / 11)
        self.assertEqual(metrics["localization_coverage"], 5 / 11)
        self.assertEqual(metrics["detection_coverage"], 7 / 11)
        self.assertEqual(metrics["runtime_failure_images"], 7)
        self.assertEqual(metrics["partial_failure_images"], 4)
        # 6 true class-0 photos, 6 predicted class-0 photos and 3 true positives.
        self.assertAlmostEqual(metrics["all_attempt_macro_f1"], 0.5 / 25)
        self.assertAlmostEqual(metrics["all_attempt_weighted_f1"], 0.5 * 6 / 11)
        attempts = data["attempts"]
        self.assertEqual([a["prediction_source"] for a in attempts],
                         ["full_image", "fusion", "full_image", "full_image", "full_image",
                          "crop", None, None, "fusion", None, None])
        self.assertTrue(attempts[6]["localized"] and not attempts[6]["selected_evidence"])
        self.assertEqual(attempts[4]["detections"][0]["index"], 4)
        self.assertEqual(attempts[4]["detections"][0]["crop_box"], [4, 4, 34, 34])
        self.assertEqual(attempts[4]["errors"][0]["detection_index"], 4)
        self.assertEqual(attempts[9]["errors"][0]["stage"], "classifier")
        self.assertEqual(attempts[10]["errors"][0]["stage"], "input")
        # Independently count ECE with calibration bins; probabilities are exported losslessly.
        by_bin = {}
        true_probabilities = []
        for row in data["records"]:
            index = min(int(row["confidence"] * 15), 14)
            by_bin[index] = by_bin.get(index, 0) + row["confidence"] - int(row["correct"])
            true_probabilities.append(row["probs"][row["true"]])
        self.assertAlmostEqual(metrics["expected_calibration_error"], sum(map(abs, by_bin.values())) / 7)
        self.assertAlmostEqual(metrics["negative_log_likelihood"], -sum(map(math.log, true_probabilities)) / 7)
        with (run / "reliability_bins.csv").open(newline="") as stream:
            self.assertEqual(sum(int(b["count"]) for b in csv.DictReader(stream)), 7)
        # Relabeling after inference cannot influence the selected evidence.
        self.assertEqual(final_v2.select_image_evidence({**attempts[2], "true_class_id": 1}),
                         attempts[2]["whole_image"])

    def test_pairing_and_artifact_tamper_detection(self):
        first = self.synthetic_run(self.config)
        second = self.synthetic_run(self.adaptive)
        result = compare_runs(first, second, paired=True, bootstrap_resamples=10)
        self.assertEqual(sum(result["paired_top1"].values()), 11)
        self.assertEqual(result["difference_bootstrap_95ci"]["unit"], "observation")
        self.assertEqual(result["difference_bootstrap_95ci"]["clusters_first"], 6)
        self.assertTrue(result["difference_bootstrap_95ci"]["paired"])
        with self.assertRaises(FinalEvaluationError):
            compare_runs(second, first, paired=True)
        with self.assertRaisesRegex(FinalEvaluationError, "require a matched"):
            compare_runs(first, second)
        path = second / "evidence.jsonl"
        path.write_text(path.read_text().replace('"accepted": true', '"accepted": false', 1))
        with self.assertRaisesRegex(FinalEvaluationError, "hash mismatch"):
            load_run(second)

    def test_both_modes_all_fail_produce_zero_population_and_undefined_conditional_metrics(self):
        for config in (self.config, self.adaptive):
            with self.subTest(config=config.mode), tempfile.TemporaryDirectory() as temp:
                samples, pipeline, _ = synthetic_v2(config)
                output = Path(temp)
                counts = {"attempted": 0, "evaluated": 0, "failed": 0}
                final_v2.write_attempts(output, samples, pipeline, final_runner.V2_MODES[config.mode],
                                        lambda _: b"invalid", counts)
                failures = load_failures(output / "failed_samples.csv", "synthetic")
                report = compute_split_report(output / "predictions.csv", split="synthetic", failures=failures,
                                              inventory=samples, mode=config.mode)
                metrics, *_ = v2_statistics(report, reconcile_evidence(output, samples),
                                             replace(config, bootstrap_resamples=5))
                self.assertEqual(report["summary"]["metrics"]["all_attempt_top3_recognition_accuracy"], 0)
                self.assertIsNone(report["summary"]["metrics"]["conditional_top1_accuracy"])
                self.assertEqual(metrics["runtime_failure_rate"], 1)
                self.assertEqual(metrics["unavailable_rate"], 1)
                self.assertIsNone(metrics["accepted_accuracy"])
                self.assertIsNone(metrics["expected_calibration_error"])
                self.assertIsNone(metrics["negative_log_likelihood"])
                self.assertEqual(report["summary"]["status"], "failed")
                self.assertEqual(counts, {"attempted": 11, "evaluated": 0, "failed": 11})

    def test_cluster_bootstrap_keeps_pairs_and_rejects_overlap_as_independent(self):
        attempts = load_run(self.synthetic_run(self.adaptive))["attempts"]
        ci = cluster_intervals(attempts, 20, 42, second=attempts, paired=True)
        self.assertEqual(ci["top1_accuracy_difference"], [0, 0])
        self.assertEqual(ci["macro_f1_difference"], [0, 0])
        with self.assertRaisesRegex(FinalEvaluationError, "disjoint observations"):
            cluster_intervals(attempts, 20, 42, second=attempts)

    def test_calibration_boundaries_and_clipped_zero_true_probability(self):
        records = [{"confidence": p, "correct": False} for p in (0, 1 / 15, 1)]
        bins, ece = calibration(records)
        self.assertEqual([bins[i]["count"] for i in (0, 1, 14)], [1, 1, 1])
        self.assertAlmostEqual(ece, (1 + 1 / 15) / 3)
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            samples, pipeline, read_image = synthetic_v2(self.config)
            one_hot = [1.0, *([0.0] * 24)]
            from wildquest.inference.adaptive import rank_probabilities

            with patch.object(pipeline.classifier, "predict_probabilities",
                              return_value=rank_probabilities(one_hot, pipeline.species)):
                final_v2.write_attempts(output, [samples[1]], pipeline, "full_image", read_image,
                                        {"attempted": 0, "evaluated": 0, "failed": 0})
            report = compute_split_report(output / "predictions.csv", split="synthetic", mode=self.config.mode)
            self.assertAlmostEqual(report["summary"]["metrics"]["cross_entropy"], 12 * math.log(10))

    def test_regional_and_matched_formal_reports_with_mock_populations(self):
        expected = {}
        directories = {}
        mapping = final_runner.load_class_mapping(final_v2.MAPPING_PATH)
        for config in (self.config, self.adaptive):
            config = replace(config, device="cpu", bootstrap_resamples=8)
            settings = final_v2.load_production_settings(config)
            with patch.object(final_v2, "read_model_bundle", return_value=(None, {"version": "v6"}, None)):
                protocol = final_v2.v2_protocol(config, settings, final_v2.MANIFEST_SHA256,
                                                final_v2.MAPPING_SHA256, torch.device("cpu"))
            config = replace(config, final_model_selected=True, frozen_protocol=protocol)
            for split in ("test", "dmv_test"):
                auth = authorize_split(split, config, confirmation=split, checkpoint_sha256=config.checkpoint_sha256)
                auth = verify_frozen_protocol(auth, config, protocol)
                out = final_runner.create_run_directory(self.root / "outputs", auth.run_id, split)
                directories[config.mode, split] = out
                samples, pipeline, read_image = synthetic_v2(config)
                samples = [replace(s, split=split, observation_uuid=f"{split}-{s.observation_uuid}") for s in samples]
                expected[split] = samples
                CLI._write_inventory(out, samples)
                counts = {"attempted": 0, "evaluated": 0, "failed": 0}
                final_v2.write_attempts(out, samples, pipeline, settings["mode"], read_image, counts)
                hashes = {k: protocol[k] for k in ("checkpoint_sha256", "manifest_sha256", "class_mapping_sha256")}
                final_runner.write_json(out / "integrity_report.json", {
                    **hashes, "status": "verified", "split": split,
                    "failures": [], "selected": len(samples), "verified": len(samples),
                })
                failures = load_failures(out / "failed_samples.csv", split)
                report = compute_split_report(out / "predictions.csv", split=split, failures=failures,
                                              origin="dataset", mode=config.mode, inventory=samples)
                add_v2_report(out, report, samples, config, figures=False)
                summary = report["summary"]
                summary["counts"]["selected"] = len(samples)
                write_split_reports(out, report, figures=False)
                CLI._finish(out, "dataset", {
                    "authorization": auth, "config": config, "mode": config.mode, "counts": summary["counts"],
                    "training_metadata": settings["classifier"], "mapping": mapping, "protocol": protocol,
                    "detector": protocol["detector"], "predictions_source": "manifest",
                    "checkpoint_sha256": hashes["checkpoint_sha256"], "manifest_sha256": hashes["manifest_sha256"],
                    "mapping_sha256": hashes["class_mapping_sha256"],
                }, "completed")

        with patch.object(final_reporting, "canonical_population",
                          side_effect=lambda split: (expected[split], final_v2.MANIFEST_SHA256)), patch.dict(
                              final_runner.FORMAL_COUNTS, test=11, dmv_test=11):
            regional = compare_runs(directories["v2_adaptive", "test"], directories["v2_adaptive", "dmv_test"])
            self.assertEqual(regional["comparison_type"], "formal_general_vs_dmv")
            self.assertFalse(regional["difference_bootstrap_95ci"]["paired"])
            self.assertEqual(regional["difference_bootstrap_95ci"]["resamples"], 8)
            matched = compare_runs(directories["v2_standalone", "test"], directories["v2_adaptive", "test"],
                                   paired=True)
            self.assertEqual(matched["comparison_type"], "formal_matched_modes")
            self.assertTrue(matched["difference_bootstrap_95ci"]["paired"])
            self.assertEqual(sum(matched["paired_top1"].values()), 11)

    def test_interruption_keeps_marker_and_never_qualifies_for_comparison(self):
        with patch.object(CLI, "_evaluate", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.synthetic_run(self.config)
        run_dir = self.root / "outputs/final_evaluation" / self.config.run_id / "synthetic"
        self.assertTrue((run_dir / "RUN_INTERRUPTED.txt").exists())
        self.assertEqual(json.loads((run_dir / "run_status.json").read_text())["status"], "interrupted")
        with self.assertRaises(FinalEvaluationError):
            load_run(run_dir)
