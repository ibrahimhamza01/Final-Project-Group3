"""Tests for the app's response contract, mock inference and image rendering (#13, #19).

Integration with the real services and the UI states are in test_app_integration.py.
"""

import io
import sys
import unittest
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from app.contracts import ResponseError, associate_outcomes, parse_prediction  # noqa: E402
from app.mock_data import SCENARIOS, MockInferenceProvider, choose_scenario  # noqa: E402
from app.render import ImageLoadError, draw_boxes, load_image  # noqa: E402


def detection(predictions, box=(0.1, 0.1, 0.5, 0.5), detector_confidence=0.9):
    return {"box": list(box), "detector_confidence": detector_confidence,
            "predictions": [{"class_id": c, "confidence": p} for c, p in predictions]}


def photo_bytes(size=(64, 48), mode="RGB"):
    buffer = io.BytesIO()
    Image.new(mode, size, 128).save(buffer, format="PNG")
    return buffer.getvalue()


class TestParsePrediction(unittest.TestCase):
    def test_single_animal_sorted_top3_with_names(self):
        response = {"status": "ok", "detections": [
            detection([(9, 0.03), (17, 0.94), (12, 0.01), (20, 0.005)])]}
        result = parse_prediction(response)
        self.assertEqual(result.status, "ok")
        animal = result.animals[0]
        self.assertEqual([g.class_id for g in animal.top], [17, 9, 12])  # top 3, sorted
        self.assertEqual(animal.best.common_name, "Raccoon")
        self.assertEqual(animal.best.scientific_name, "Procyon lotor")

    def test_multiple_detections_kept_in_order(self):
        response = {"status": "ok", "detections": [detection([(0, 0.9)]),
                                                   detection([(2, 0.8)])]}
        self.assertEqual([a.best.class_id for a in parse_prediction(response).animals], [0, 2])

    def test_warnings_are_kept_and_validated(self):
        response = {"status": "ok", "detections": [detection([(0, 0.9)])],
                    "warnings": ["Animal 2 could not be classified"]}
        self.assertEqual(parse_prediction(response).warnings, ("Animal 2 could not be classified",))
        with self.assertRaises(ResponseError):
            parse_prediction({"status": "ok", "detections": [], "warnings": "oops"})

    def test_empty_ok_response_becomes_no_animal(self):
        self.assertEqual(parse_prediction({"status": "ok", "detections": []}).status,
                         "no_animal")

    def test_error_response_keeps_message(self):
        result = parse_prediction({"status": "error", "message": "Service down"})
        self.assertEqual((result.status, result.message), ("error", "Service down"))

    def test_malformed_responses_rejected(self):
        bad = [
            None,
            {"status": "maybe"},
            {"status": "error"},                                         # no message
            {"status": "ok", "detections": "lots"},
            {"status": "ok", "detections": [detection([(25, 0.9)])]},    # class_id out of range
            {"status": "ok", "detections": [detection([(1, 1.5)])]},     # confidence > 1
            {"status": "ok", "detections": [detection([(True, 0.9)])]},  # bool is not an ID
            {"status": "ok", "detections": [detection([])]},             # no predictions
            {"status": "ok", "detections": [detection([(1, 0.9)], box=(0.5, 0.5, 0.2, 0.9))]},
            {"status": "no_animal", "detections": [detection([(1, 0.9)])]},
        ]
        for response in bad:
            with self.subTest(response=response), self.assertRaises(ResponseError):
                parse_prediction(response)


class TestDurableAnimalContract(unittest.TestCase):
    def setUp(self):
        self.detections = [dict(detection([(17, 0.92)]), animal_id=f"animal-{i}",
                                request_id=f"request-{i}") for i in range(2)]
        self.response = {"status": "ok", "detections": self.detections}
        self.result = parse_prediction(self.response)

    def outcome(self, index, **overrides):
        return dict({"animal_id": f"animal-{index}", "request_id": f"request-{index}",
                     "observation_id": index + 1, "class_id": 17, "status": "VERIFIED",
                     "outcome": "DUPLICATE_REQUEST", "xp_awarded": 0, "new_species": False},
                    **overrides)

    def test_durable_ids_required_together_and_must_be_unique(self):
        for field in ("animal_id", "request_id"):
            for value in (None, "", self.detections[0][field]):
                detections = [self.detections[0], dict(self.detections[1], **{field: value})]
                with self.subTest(field=field, value=value), self.assertRaises(ResponseError):
                    parse_prediction(dict(self.response, detections=detections))

    def test_outcomes_follow_identity_even_when_reordered_or_missing(self):
        reordered = [self.outcome(1), self.outcome(0)]
        matched = associate_outcomes(self.result, reordered)
        self.assertEqual(matched["animal-0"]["observation_id"], 1)
        self.assertEqual(matched["animal-1"]["observation_id"], 2)
        self.assertNotIn("animal-0", associate_outcomes(self.result, reordered[:1]))

    def test_unrelated_and_conflicting_outcomes_are_rejected(self):
        for wrong in (self.outcome(1, animal_id="unknown"), self.outcome(1, request_id="request-0"),
                      self.outcome(1, class_id=0), self.outcome(1, observation_id=1),
                      self.outcome(1, xp_awarded=100), self.outcome(0)):
            with self.subTest(wrong=wrong), self.assertRaises(ResponseError):
                associate_outcomes(self.result, [self.outcome(0), wrong])


class TestMockProviders(unittest.TestCase):
    def test_every_mock_scenario_parses_and_is_labelled_mock(self):
        provider = MockInferenceProvider()
        expected = {"single": "ok", "multiple": "ok", "uncertain": "ok",
                    "no_animal": "no_animal", "error": "error"}
        for scenario in SCENARIOS:
            with self.subTest(scenario=scenario):
                result = parse_prediction(provider.predict(b"x", scenario=scenario))
                self.assertEqual(result.status, expected[scenario])
                self.assertTrue(result.is_mock)
        self.assertEqual(len(parse_prediction(provider.predict(b"", scenario="multiple"))
                             .animals), 2)
        self.assertLess(parse_prediction(provider.predict(b"", scenario="uncertain"))
                        .animals[0].best.confidence, 0.70)

    def test_scenario_choice_is_deterministic(self):
        data = photo_bytes()
        self.assertEqual(choose_scenario(data, "a.png"), choose_scenario(data, "a.png"))
        self.assertEqual(choose_scenario(data, "my_noanimal.jpg"), "no_animal")
        self.assertEqual(choose_scenario(data, "ERROR.png"), "error")

    def test_predict_returns_independent_copies(self):
        provider = MockInferenceProvider()
        first = provider.predict(b"", scenario="single")
        first["detections"].clear()
        self.assertEqual(len(provider.predict(b"", scenario="single")["detections"]), 1)


class TestRendering(unittest.TestCase):
    def test_load_image_converts_grayscale_to_rgb(self):
        self.assertEqual(load_image(photo_bytes(mode="L")).mode, "RGB")

    def test_load_image_rejects_non_images(self):
        with self.assertRaises(ImageLoadError):
            load_image(b"definitely not a photo")

    def test_draw_boxes_keeps_size_and_marks_image(self):
        image = load_image(photo_bytes(size=(200, 100)))
        animals = parse_prediction({"status": "ok", "detections": [
            detection([(0, 0.9)]), detection([(2, 0.8)], box=(0.6, 0.2, 0.9, 0.8))]}).animals
        boxed = draw_boxes(image, animals)
        self.assertEqual(boxed.size, image.size)
        self.assertNotEqual(boxed.tobytes(), image.tobytes())


if __name__ == "__main__":
    unittest.main()
