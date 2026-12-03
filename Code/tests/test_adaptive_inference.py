import json
import math
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

from PIL import Image

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE / "src"), str(CODE / "scripts")]


from wildquest.detection import Detection
from wildquest.evaluation.improvement import partition, recognition_record, policy_record, summarize
from wildquest.inference.adaptive import AdaptivePipeline, AdaptivePolicy, calibrated_result, rank_probabilities
from wildquest.inference.classifier import ProbabilityResult

SPECIES = tuple(f"species-{i}" for i in range(25))


def scores(class_id, confidence=0.9):
    probabilities = [(1 - confidence) / 24] * 25
    probabilities[class_id] = confidence
    return rank_probabilities(probabilities, SPECIES)


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (100, 80))
        self.classifier = Mock()
        self.classifier.predict_probabilities.return_value = scores(0)
        self.detector = Mock()
        self.detector.detect_indexed.return_value = []
        self.pipeline = AdaptivePipeline(self.classifier, SPECIES, self.detector)
        self.box = Detection("animal", 0.47, (20, 20, 60, 60))

    def test_identification_runs_without_detector_or_box(self):
        result = self.pipeline.predict(self.image, mode="full_image").to_dict()
        self.detector.detect_indexed.assert_not_called()
        self.assertEqual(result["whole_image"]["scope"], "whole_image")
        self.assertIsNone(result["whole_image"]["detection"])
        self.assertFalse(result["whole_image"]["automatic_xp_eligible"])
        self.assertEqual(result["localization_status"], "not_requested")
        json.dumps(result, allow_nan=False)

    def test_crop_only_and_fallback_distinguish_no_detection(self):
        bare = self.pipeline.predict(self.image, mode="legacy_crop")
        self.assertEqual(bare.status, "no_detection")
        self.assertIsNone(bare.whole_image)
        fallback = self.pipeline.predict(self.image, mode="crop_fallback")
        self.assertEqual(fallback.localization_status, "no_qualifying_detection")
        self.assertFalse(fallback.whole_image.to_dict()["automatic_xp_eligible"])
        self.assertEqual((fallback.detector_calls, fallback.classifier_calls), (1, 1))

    def test_fusion_preserves_detector_confidence_and_original_box(self):
        self.detector.detect_indexed.return_value = [(7, self.box)]
        full, crop = scores(0, .7), scores(1, .9)
        self.classifier.predict_probabilities.side_effect = [full, crop]
        result = self.pipeline.predict(self.image)
        item, = result.localized
        self.assertEqual(item.detection.box, self.box.box)
        self.assertEqual(item.detection.confidence, 0.47)
        self.assertEqual(item.crop_box, (14, 14, 66, 66))
        self.assertEqual((item.detection_id, item.source, item.disagreement), ("animal-7", "fusion", True))
        self.assertEqual(result.whole_image.classification.classification.primary.class_id, 0)
        self.assertEqual(item.classification.classification.primary.class_id, 1)
        self.assertAlmostEqual(item.classification.probabilities[1],
                               (full.probabilities[1] + crop.probabilities[1]) / 2)

    def test_multiple_animals_use_own_crops(self):
        self.detector.detect_indexed.return_value = [(7, self.box), (4, Detection("animal", .2, (0, 0, 20, 20)))]
        self.classifier.predict_probabilities.side_effect = [scores(0), scores(2), scores(5)]
        result = self.pipeline.predict(self.image)
        self.assertEqual([p.detection_index for p in result.localized], [7, 4])
        self.assertEqual([p.classification.classification.primary.class_id for p in result.localized], [2, 5])
        self.assertEqual([p.source for p in result.localized], ["crop", "crop"])

    def test_invalid_probabilities_partial_and_error_stages(self):
        self.detector.detect_indexed.return_value = [(9, self.box), (6, self.box)]
        invalid = ProbabilityResult(scores(0).classification, (math.nan,) * 25)
        self.classifier.predict_probabilities.side_effect = [invalid, scores(0)]
        result = self.pipeline.predict(self.image, mode="padded_crop")
        self.assertEqual(result.status, "partial")
        self.assertEqual(result.errors[0].stage, "classifier")
        self.assertEqual(result.errors[0].detection_index, 9)
        self.assertEqual(result.localized[0].detection_index, 6)

    def test_detector_failure_is_partial_only_with_usable_evidence(self):
        self.detector.detect_indexed.side_effect = RuntimeError("runtime failure")
        result = self.pipeline.predict(self.image)
        self.assertEqual((result.status, result.localization_status), ("partial", "error"))
        self.assertEqual(result.errors[0].stage, "detector")
        self.assertIsNone(result.accepted_detections)
        self.assertEqual(self.pipeline.predict(self.image, mode="legacy_crop").status, "error")

    def test_abstention_keeps_probabilities_and_review_independent(self):
        pipeline = AdaptivePipeline(self.classifier, SPECIES, policy=AdaptivePolicy(confidence_threshold=.95))
        result = pipeline.predict(self.image, mode="full_image").to_dict()
        self.assertEqual(result["status"], "abstained")
        self.assertEqual(result["whole_image"]["verification_status"], "pending_review")
        self.assertEqual(result["whole_image"]["review_reasons"], ("low_confidence",))

    def test_invalid_geometry_preserves_valid_detection(self):
        self.detector.detect_indexed.return_value = [(0, Detection("animal", .4, (-1, 0, 8, 8))), (7, self.box)]
        result = self.pipeline.predict(self.image, mode="padded_crop")
        self.assertEqual(result.status, "partial")
        self.assertEqual(result.errors[0].stage, "crop")
        self.assertEqual(result.localized[0].detection_id, "animal-7")

    def test_partition_keeps_observation_together(self):
        row = {"observation_uuid": "fixed", "photo_id": "1"}
        self.assertEqual(partition(row), partition({**row, "photo_id": "2"}))


    def test_source_specific_thresholds_and_possible_unsupported_are_advisory(self):
        self.classifier.predict_probabilities.return_value = scores(3, .12)
        policy = AdaptivePolicy(confidence_by_source={"full_image": .8}, minimum_margin=.15)
        result = AdaptivePipeline(self.classifier, SPECIES, policy=policy).predict(self.image, mode="full_image")
        payload = result.whole_image.to_dict()
        self.assertEqual(payload["unsupported_species_status"], "possible")
        self.assertFalse(payload["automatic_xp_eligible"])
        self.assertEqual(payload["classification"]["primary"]["class_id"], 3)

    def test_temperature_preserves_operational_ranking(self):
        raw = scores(14, .85)
        calibrated = calibrated_result(raw, 1.35)
        self.assertEqual([p.class_id for p in calibrated.classification.top3],
                         [p.class_id for p in raw.classification.top3])
        self.assertLess(calibrated.classification.primary.confidence, raw.classification.primary.confidence)
        self.assertAlmostEqual(sum(calibrated.probabilities), 1.0)

    def test_policy_does_not_select_using_true_label(self):
        template = {"true_class_id": 0, "detection_count": 1}
        full = recognition_record(template, scores(0, .95))
        crop = recognition_record(template, scores(1, .65))
        fused = policy_record(full, crop, SPECIES, "fusion_050")
        changed = policy_record({**full, "true_class_id": 1}, {**crop, "true_class_id": 1},
                                SPECIES, "fusion_050")
        self.assertEqual(fused["probabilities"], changed["probabilities"])
        self.assertNotEqual(fused["top1_correct"], changed["top1_correct"])

    def test_unavailable_prediction_counts_only_in_end_to_end_denominator(self):
        success = recognition_record({"true_class_id": 0}, scores(0))
        missed = recognition_record({"true_class_id": 0}, None, status="no_detection")
        metrics = summarize([success, missed])
        self.assertEqual(metrics["end_to_end_top1"], .5)
        self.assertEqual(metrics["conditional_top1"], 1)

    def test_legacy_unpadded_view_uses_its_own_calibration_source(self):
        self.detector.detect_indexed.return_value = [(4, self.box)]
        policy = AdaptivePolicy(temperature_by_source={"crop": 1.6}, confidence_by_source={"crop": .99})
        pipeline = AdaptivePipeline(self.classifier, SPECIES, self.detector, policy)
        result = pipeline.predict(self.image, mode="legacy_crop")
        item, = result.localized
        self.assertEqual(item.source, "legacy_crop")
        self.assertEqual(item.crop_box, self.box.box)
        self.assertIsNone(item.calibration_temperature)
        self.assertEqual(result.status, "ok")

    def test_failed_middle_classification_preserves_both_successful_crop_associations(self):
        self.image = Image.new("RGB", (120, 40))
        self.image.paste((220, 0, 0), (0, 0, 40, 40))
        self.image.paste((0, 220, 0), (40, 0, 80, 40))
        self.image.paste((0, 0, 220), (80, 0, 120, 40))
        detections = [(18, Detection("animal", .9, (10, 10, 30, 30))),
                      (81, Detection("animal", .8, (50, 10, 70, 30))),
                      (42, Detection("animal", .7, (90, 10, 110, 30)))]
        self.detector.detect_indexed.return_value = detections

        def classify(image):
            if image.size == self.image.size:
                return scores(0)
            red, green, blue = image.getpixel((image.width // 2, image.height // 2))
            if green:
                raise RuntimeError("crop classification failed")
            return scores(2 if red else 5)

        self.classifier.predict_probabilities.side_effect = classify
        result = self.pipeline.predict(self.image)
        self.assertEqual(result.status, "partial")
        self.assertEqual(result.errors[0].detection_index, 81)
        self.assertEqual([(p.detection_index, p.detection, p.classification.classification.primary.class_id)
                          for p in result.localized], [(18, detections[0][1], 2), (42, detections[2][1], 5)])

    def test_duplicate_indices_cannot_share_an_error_and_successful_evidence(self):
        self.detector.detect_indexed.return_value = [
            (12, self.box), (12, Detection("animal", .8, (1, 1, 30, 30))), (9, self.box),
        ]
        result = self.pipeline.predict(self.image)
        self.assertEqual(result.status, "partial")
        self.assertEqual([(err.stage, err.detection_index) for err in result.errors], [("detector", 12)])
        self.assertEqual([item.detection_id for item in result.localized], ["animal-9"])
        self.assertEqual(result.classifier_calls, 2)
