"""Tests for the final held-out evaluation framework (issue #21).

Only synthetic predictions, temporary manifests, mock models, and temporary images are used.
No held-out image is read: held-out loader tests use a temporary fake manifest.
"""

import csv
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
from types import SimpleNamespace

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))

from wildquest.evaluation.final_reporting import (  # noqa: E402
    bootstrap_intervals, compare_runs, compute_split_report, load_records, select_examples,
    threshold_report, write_comparison, write_split_reports,
)
from wildquest.evaluation.final_runner import (  # noqa: E402
    PROB_COLUMNS, FinalEvaluationConfig, FinalEvaluationError, HeldOutAccessError, Sample,
    SplitAuthorization, authorize_split, build_metadata, check_checkpoint_metadata,
    create_run_directory, failure_row, load_class_mapping, load_split_samples, pipeline_record,
    prediction_row, select_primary_detection, sha256_file, synthetic_predictions,
    verify_manifest, write_prediction_files,
)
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


def frozen_config(**changes):
    base = FinalEvaluationConfig(run_id="final-2026", final_model_selected=True,
                                 checkpoint_sha256=SHA)
    return replace(base, **changes)


class TempDirTestCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)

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
        auth = authorize_split("test", frozen_config(), confirmation="test", checkpoint_sha256=SHA,
                               cli_overrides=["batch_size", "device"])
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
                             "observer_id", "license", "downloaded_width", "downloaded_height"])
            for k, split in enumerate(["train", "val", "val", "test", "dmv_test"]):
                writer.writerow([3, split, 100 + k, SPECIES[3],
                                 f"data/raw/images/{split}/03/{100 + k}.jpg", 1, "CC0", 640, 480])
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
        self.assertEqual([s.sample_id for s in load_split_samples(manifest, "test", test)], ["103"])
        with self.assertRaises(FinalEvaluationError):
            load_split_samples(manifest, "test", test, limit=1)  # no --limit on held-out data

    def test_cli_refuses_held_out_without_confirmation_and_writes_nothing(self):
        out = self.tmp / "out"
        stderr = io.StringIO()
        with redirect_stderr(stderr), redirect_stdout(io.StringIO()):
            code = evaluate_cli.main(["--split", "test", "--output-root", str(out)])
        self.assertEqual(code, 2)
        self.assertFalse(out.exists())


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
        (self.tmp / "dataset_manifest.sha256").write_text(f"{sha256_file(manifest)}  x\n")
        self.assertEqual(verify_manifest(manifest), sha256_file(manifest))
        (self.tmp / "dataset_manifest.sha256").write_text("0" * 64 + "  x\n")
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
        for name in ("summary.json", "per_class.csv", "confusion_matrix.csv", "confusion_matrix.png",
                     "top_confusions.csv", "mistakes.csv", "high_confidence_errors.csv",
                     "condition_analysis.csv", "examples_correct.csv", "report.md"):
            self.assertIn(name, files)
            self.assertTrue((run / name).is_file(), name)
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
    def make_run(self, name, split, seed, checkpoint=SHA):
        rows, failures = synthetic_predictions(per_class=6, seed=seed, split="synthetic")
        rows = [{**r, "split": split} for r in rows]
        failures = [{**f, "split": split} for f in failures]
        run = self.tmp / name / split
        run.mkdir(parents=True)
        write_prediction_files(run, rows, failures, split)
        report = compute_split_report(run / "predictions.csv", split=split, failures=failures)
        write_split_reports(run, report, figures=False)
        (run / "evaluation_metadata.json").write_text(json.dumps({
            "run_id": name, "classifier": {"checkpoint_sha256": checkpoint},
            "dataset": {"manifest_sha256": SHA}}), encoding="utf-8")
        return run, report["summary"]

    def test_general_vs_dmv_comparison(self):
        general, sg = self.make_run("r", "test", seed=1)
        dmv, sd = self.make_run("r", "dmv_test", seed=2)
        comparison = compare_runs(general, dmv, bootstrap_resamples=20, seed=0)
        overall = {r["metric"]: r for r in comparison["overall"]}
        self.assertAlmostEqual(overall["top1_accuracy"]["difference"],
                               sd["metrics"]["top1_accuracy"] - sg["metrics"]["top1_accuracy"])
        self.assertAlmostEqual(overall["macro_f1"]["difference"],
                               sd["metrics"]["macro_f1"] - sg["metrics"]["macro_f1"])
        self.assertEqual((comparison["first"]["label"], comparison["second"]["label"]),
                         ("General test", "DMV test"))
        self.assertIsNone(comparison["pooled_headline"])
        self.assertFalse(comparison["development_fixture"])
        self.assertEqual(len(comparison["per_class"]), 25)
        self.assertIn("top1_accuracy_difference", comparison["difference_bootstrap_95ci"])
        self.assertTrue(comparison["observations"])
        out = self.tmp / "cmp"
        files = write_comparison(comparison, out, figures=HAS_MATPLOTLIB)
        self.assertIn("comparison.md", files)
        with self.assertRaises(FinalEvaluationError):
            write_comparison(comparison, out, figures=False)  # never overwritten

    def test_comparison_refusals(self):
        general, _ = self.make_run("a", "test", seed=1)
        same, _ = self.make_run("b", "test", seed=2)
        with self.assertRaisesRegex(FinalEvaluationError, "Both results"):
            compare_runs(general, same)
        other_model, _ = self.make_run("c", "dmv_test", seed=3, checkpoint="b" * 64)
        with self.assertRaisesRegex(FinalEvaluationError, "different models"):
            compare_runs(general, other_model)
        self.assertTrue(compare_runs(general, other_model, allow_different_models=True)["warnings"])

    def test_cli_end_to_end_with_synthetic_runs(self):
        out = self.tmp / "out"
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
        out = self.tmp / "out"
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            code = evaluate_cli.main(["--split", "val", "--from-predictions", str(run / "predictions.csv"),
                                      "--failures", str(run / "failed_samples.csv"), "--no-figures",
                                      "--output-root", str(out), "--run-id", "rescore"])
        self.assertEqual(code, 0)
        summary = json.loads((out / "rescore/val/summary.json").read_text())
        self.assertEqual(summary["counts"], {"attempted": 8, "evaluated": 7, "failed": 1,
                                             "failed_by_stage": {"input": 1}})


class PipelineTests(TempDirTestCase):
    @staticmethod
    def animal(class_id, conf, det_conf, box):
        top3 = tuple(SimpleNamespace(class_id=c, confidence=conf) for c in (class_id, 1, 2))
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
        failures = [failure_row(samples[2], "no_detection", "no animal")]
        write_prediction_files(self.tmp, ok, failures, "val", columns=PIPELINE_FIELDS)
        report = compute_split_report(self.tmp / "predictions.csv", split="val", failures=failures,
                                      mode="pipeline", pipeline_records=records)
        p, m = report["summary"]["pipeline"], report["summary"]["metrics"]
        self.assertEqual(p["outcomes"]["recognized"], 2)
        self.assertAlmostEqual(p["end_to_end_recognition_accuracy"], 2 / 4)
        self.assertAlmostEqual(p["detection_coverage"], 3 / 4)
        self.assertAlmostEqual(p["classification_accuracy_given_detection"], 2 / 3)
        self.assertAlmostEqual(m["accuracy_over_attempted"], 2 / 4)
        # The mock top-3 is (prediction, 1, 2): sample 1 (true class 1) is a top-3 hit.
        self.assertAlmostEqual(m["top3_accuracy"], 3 / 3)
        self.assertAlmostEqual(p["end_to_end_top3_accuracy"], 3 / 4)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class ClassifierRunnerTests(TempDirTestCase):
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
