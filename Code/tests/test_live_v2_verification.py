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
