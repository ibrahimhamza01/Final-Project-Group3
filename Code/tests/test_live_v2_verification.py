import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE / "src"), str(CODE / "scripts")]

import predict_image_v2
import evaluate_live_v2
from evaluate_improved_pipeline import benchmark_modes
from evaluate_live_v2 import InferenceTrace, read_attempts
from wildquest.detection import Detection
from wildquest.evaluation.improvement import summarize
from wildquest.evaluation.live_v2 import audit_response, gate, operating_point, score_response
from wildquest.inference.adaptive import AdaptivePipeline, AdaptivePolicy, rank_probabilities

SPECIES = tuple(f"species-{i}" for i in range(25))
POLICY = json.loads((CODE / "configs/inference_v2.json").read_text())["policy"]
ROW = {"photo_id": "7", "class_id": "0", "local_path": "example.jpg", "scientific_name": SPECIES[0],
       "observation_uuid": "example", "group": "Bird"}


def prediction(class_id, confidence):
    probabilities = [(1 - confidence) / 24] * 25
    probabilities[class_id] = confidence
    return rank_probabilities(probabilities, SPECIES)


class LiveVerificationTests(unittest.TestCase):
    def attempt(self, detections, predictions):
        detector = Mock()
        detector.detect_indexed.return_value = detections
        classifier = Mock()
        classifier.predict_probabilities.side_effect = predictions
        trace = InferenceTrace(detector, classifier)
        pipeline = AdaptivePipeline(trace, SPECIES, trace, AdaptivePolicy(**POLICY))
        response = pipeline.predict(Image.new("RGB", (80, 80)))
        attempt = {"photo_id": ROW["photo_id"], "response": response.to_dict(), "trace": trace.to_dict()}
        return json.loads(json.dumps(attempt))

    def test_image_level_routing_does_not_pick_prediction_by_class_or_confidence(self):
        box = Detection("animal", .8, (10, 10, 50, 50))
        multi = self.attempt([(12, box), (19, box)], [
            prediction(0, .82), prediction(1, .98), prediction(2, .99),
        ])
        self.assertEqual(score_response(ROW, multi)["pred_class_id"], 0)
        self.assertEqual(score_response({**ROW, "class_id": 1}, multi)["pred_class_id"], 0)
        self.assertEqual(audit_response(multi, POLICY, SPECIES), [])

        single = self.attempt([(12, box)], [prediction(0, .24), prediction(1, .97)])
        self.assertEqual(score_response(ROW, single)["pred_class_id"], 1)
        self.assertEqual(score_response(ROW, single)["prediction_source"], "fusion")
        self.assertEqual(audit_response(single, POLICY, SPECIES), [])

    def test_audit_detects_changed_box_and_classification(self):
        box = Detection("animal", .8, (10, 10, 50, 50))
        single = self.attempt([(12, box)], [prediction(0, .4), prediction(1, .95)])
        local = single["response"]["localized"][0]
        local["crop_box"][0] += 1
        local["detection_index"] = 99
        findings = audit_response(single, POLICY, SPECIES)
        self.assertIn("wrong_padding", findings)
        self.assertIn("wrong_detection_association", findings)

    def test_operating_point_separates_raw_abstention_review_and_unavailable(self):
        accepted = score_response(ROW, self.attempt([], [prediction(0, .99)]))
        review = score_response(ROW, self.attempt([], [prediction(0, .35)]))
        unavailable = score_response(ROW, self.attempt([], [RuntimeError("classifier unavailable")]))
        records = [accepted, review, unavailable]
        metrics = operating_point(records)
        self.assertEqual((metrics["accepted"], metrics["review"], metrics["unavailable"]), (1, 1, 1))
        self.assertEqual(metrics["accepted_accuracy"], 1)
        self.assertAlmostEqual(summarize(records)["end_to_end_top1"], 2 / 3)
        self.assertAlmostEqual(summarize([gate(r) for r in records])["end_to_end_top1"], 1 / 3)
        self.assertEqual(metrics["localization_coverage"], 0)

    def test_resumption_uses_only_expected_photo_prefix(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "attempts.jsonl"
            path.write_bytes(b'{"photo_id":"one"}\n{"photo_id":')
            with self.assertRaises(json.JSONDecodeError):
                read_attempts(path, ["one", "two"])
            self.assertEqual(read_attempts(path, ["one", "two"], repair_tail=True), [{"photo_id": "one"}])
            self.assertEqual(path.read_bytes(), b'{"photo_id":"one"}\n')
            with self.assertRaisesRegex(ValueError, "validation prefix"):
                read_attempts(path, ["two", "one"])

    def test_identification_config_defaults_to_detector_free_benchmark(self):
        self.assertEqual(benchmark_modes({"mode": "full_image"}, None), ["full_image"])
        with self.assertRaisesRegex(ValueError, "detector configuration"):
            benchmark_modes({"mode": "full_image"}, ["adaptive"])

    def test_invalid_policy_is_reported_before_model_initialization(self):
        stream = io.StringIO()
        config = {"mode": "adaptive", "device": "cpu", "policy": {"padding": -1}}
        with patch.object(predict_image_v2, "load_config", return_value=config), patch.object(
                predict_image_v2, "_image_path", return_value=Path("test.jpg")), patch.object(
                predict_image_v2, "EfficientNetClassifier") as classifier:
            result = predict_image_v2.main(["--image", "test.jpg"], stream=stream)
        self.assertEqual(result, 1)
        self.assertEqual(json.loads(stream.getvalue())["errors"][0]["stage"], "input")
        classifier.assert_not_called()

    def test_default_full_image_cli_uses_c1_without_initializing_a_detector(self):
        stream = io.StringIO()
        photo = Image.new("RGB", (80, 80))
        model = Mock(species=SPECIES)
        model.predict_probabilities.return_value = prediction(0, .99)
        with (patch.object(predict_image_v2, "_image_path", return_value=photo),
              patch.object(predict_image_v2, "EfficientNetClassifier", return_value=model) as classifier,
              patch.object(predict_image_v2, "make_detector") as detector):
            code = predict_image_v2.main(["--image", "photo.jpg", "--mode", "full_image", "--device", "cpu"],
                                         stream=stream)
        self.assertEqual(code, 0)
        classifier.assert_called_once_with(predict_image_v2.ROOT / "outputs/cv_improvement/c1/best.pt", device="cpu")
        detector.assert_not_called()
        response = json.loads(stream.getvalue())
        self.assertEqual((response["detector_calls"], response["classifier_calls"]), (0, 1))
        self.assertEqual(response["whole_image"]["calibration_temperature"], 1.50)

    def test_adaptive_cli_detector_setup_failure_keeps_unlocalized_pending_suggestion(self):
        stream = io.StringIO()
        model = Mock(species=SPECIES)
        model.predict_probabilities.return_value = prediction(0, .99)
        with (patch.object(predict_image_v2, "_image_path", return_value=Image.new("RGB", (80, 80))),
              patch.object(predict_image_v2, "EfficientNetClassifier", return_value=model),
              patch.object(predict_image_v2, "make_detector", side_effect=FileNotFoundError("Missing bundle"))):
            code = predict_image_v2.main(["--image", "photo.jpg", "--device", "cpu"], stream=stream)
        self.assertEqual(code, 3)
        response = json.loads(stream.getvalue())
        self.assertEqual((response["status"], response["localization_status"]), ("partial", "error"))
        self.assertEqual((response["detector_calls"], response["classifier_calls"]), (0, 1))
        self.assertEqual(response["errors"][0]["stage"], "detector")
        self.assertEqual(response["errors"][0]["message"], "Missing bundle")
        self.assertIsNone(response["accepted_detections"])
        self.assertEqual(response["localized"], [])
        whole = response["whole_image"]
        self.assertEqual(whole["source"], "full_image")
        self.assertEqual(whole["identification_status"], "suggested")
        self.assertEqual(whole["verification_status"], "pending_review")
        self.assertIs(whole["automatic_xp_eligible"], False)
        for field in ("detection_id", "detection_index", "detection", "crop_box"):
            self.assertIsNone(whole[field])

    def test_live_validation_refuses_changed_calibration_before_reading_inventory(self):
        config = predict_image_v2.load_config(predict_image_v2.DEFAULT_CONFIG)
        config["policy"]["temperature_by_source"]["full_image"] = 1.6
        with (patch.object(evaluate_live_v2, "load_config", return_value=config),
              patch.object(evaluate_live_v2, "validation_selection") as selection,
              self.assertRaisesRegex(ValueError, "selected baseline checkpoint and adaptive policy")):
            evaluate_live_v2._run_locked(Path("config.json"), Path("output"), resume=False, report_only=False)
        selection.assert_not_called()
