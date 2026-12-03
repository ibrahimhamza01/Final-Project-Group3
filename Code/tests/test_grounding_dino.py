import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wildquest.detection.grounding_dino import PROMPTS, GroundingDino


class GroundingDinoTests(unittest.TestCase):
    def setUp(self):
        self.adapter = GroundingDino.__new__(GroundingDino)
        self.adapter.device = torch.device("cpu")
        self.adapter.threshold, self.adapter.text_threshold, self.adapter.nms_iou = .35, .25, .5
        self.adapter.processor, self.adapter.model = Mock(), Mock()
        inputs = MagicMock()
        self.adapter.processor.return_value.to.return_value = inputs
        self.post = self.adapter.processor.post_process_grounded_object_detection
        self.image = Image.new("RGB", (100, 60))

    def outputs(self, boxes, scores, labels):
        self.post.return_value = [{"boxes": torch.tensor(boxes), "scores": torch.tensor(scores),
                                   "text_labels": labels}]

    def test_geometry_suppression_order_and_fixed_prompt_set(self):
        self.outputs([[-4, 2, 30, 33], [0, 2, 31, 33], [76, 50, 120, 63],
                      [4, 4, 4, 8], [0, 1, 40, 60], [10, 20, 30, 50]],
                     [.8, .9, .6, .9, float("nan"), 1.1],
                     ["animal", "frog", "turtle", "frog", "mammal", "animal"])
        detections = self.adapter.detect_indexed(self.image)
        self.assertEqual([i for i, _ in detections], [1, 2])
        self.assertEqual(detections[1][1].box, (76, 50, 100, 60))
        self.assertAlmostEqual(detections[0][1].confidence, .9)
        self.assertEqual(detections[0][1].prompt, "frog")
        self.assertEqual(self.adapter.processor.call_args.kwargs["text"], [list(PROMPTS)])
        self.assertEqual(self.post.call_args.kwargs["target_sizes"], [(60, 100)])

    def test_exif_orientation_changes_target_geometry(self):
        self.image.getexif()[274] = 6
        self.outputs([[0, 0, 90, 90]], [.9], ["animal"])
        self.assertEqual(self.adapter.detect(self.image)[0].box, (0, 0, 60, 90))
        self.assertEqual(self.post.call_args.kwargs["target_sizes"], [(100, 60)])

    def test_no_detection_and_upstream_empty_decode(self):
        self.outputs([], [], [""])
        self.assertEqual(self.adapter.detect(self.image), [])

    def test_valid_box_label_cardinality_must_match(self):
        self.outputs([[1, 1, 10, 10]], [.6], [])
        with self.assertRaises(ValueError):
            self.adapter.detect(self.image)

    def test_detector_runtime_failure_propagates(self):
        self.adapter.model.side_effect = RuntimeError("model error")
        with self.assertRaisesRegex(RuntimeError, "model error"):
            self.adapter.detect_indexed(self.image)
