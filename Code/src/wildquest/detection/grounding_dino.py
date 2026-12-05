"""Optional fixed-prompt Grounding DINO Tiny detector."""

import hashlib
import json
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

from .crops import _clip_box, prepare_image
from .megadetector import Detection

REPOSITORY = "IDEA-Research/grounding-dino-tiny"
REVISION = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
TRANSFORMERS_VERSION = "5.14.1"
PROMPTS = ("animal", "mammal", "bird", "reptile", "amphibian", "frog", "turtle", "snake", "lizard")
MODEL_FILES = ("config.json", "model.safetensors", "preprocessor_config.json",
               "tokenizer.json", "tokenizer_config.json", "vocab.txt", "special_tokens_map.json",
               "added_tokens.json")


@dataclass(frozen=True)
class GroundedDetection(Detection):
    """Accepted animal detection with the detector's decoded grounding phrase."""

    prompt: str


def box_iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    total = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (total - intersection)


class GroundingDino:
    """Load the pinned upstream architecture from a locally provisioned safetensors snapshot."""

    def __init__(self, bundle, *, device, threshold=0.35, text_threshold=0.25, nms_iou=0.50):
        import torch
        from wildquest.inference.classifier import _resolve_device

        self.device = _resolve_device(device)
        for value in (threshold, text_threshold, nms_iou):
            if type(value) not in (int, float) or not 0 < value <= 1:
                raise ValueError("Detection thresholds and NMS IoU must be in (0, 1]")
        self.threshold, self.text_threshold, self.nms_iou = threshold, text_threshold, nms_iou
        if version("transformers") != TRANSFORMERS_VERSION:
            raise RuntimeError(f"Grounding DINO requires transformers=={TRANSFORMERS_VERSION}")
        bundle = Path(bundle)
        if not all((bundle / name).is_file() for name in MODEL_FILES):
            raise FileNotFoundError(f"Incomplete Grounding DINO safetensors snapshot: {bundle}")
        self.provenance = json.loads((bundle / "provenance.json").read_text())
        if self.provenance["repository"] != REPOSITORY or self.provenance["revision"] != REVISION:
            raise ValueError("Grounding DINO bundle revision differs from the pinned snapshot")
        for name in MODEL_FILES:
            with (bundle / name).open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != self.provenance["sha256"][name]:
                raise ValueError(f"Grounding DINO model file checksum mismatch: {name}")
        from transformers import GroundingDinoForObjectDetection, GroundingDinoProcessor

        self.processor = GroundingDinoProcessor.from_pretrained(bundle, local_files_only=True)
        self.model = GroundingDinoForObjectDetection.from_pretrained(
            bundle, local_files_only=True, use_safetensors=True, dtype=torch.float32,
        ).to(self.device).eval()

    def detect(self, image):
        return [detection for _, detection in self.detect_indexed(image)]

    def detect_indexed(self, image):
        import torch

        source = prepare_image(image)
        inputs = self.processor(images=source, text=[list(PROMPTS)], return_tensors="pt").to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)
            records = self.processor.post_process_grounded_object_detection(
                outputs, input_ids=inputs.input_ids, threshold=self.threshold,
                text_threshold=self.text_threshold, target_sizes=[source.size[::-1]],
            )
        if len(records) != 1:
            raise RuntimeError("Grounding DINO must return one result for one image")
        record = records[0]
        boxes, scores = record["boxes"].tolist(), record["scores"].tolist()
        if not boxes and not scores:
            # Transformers batch_decode([]) can yield one empty string.
            return []
        entries = zip(boxes, scores, record["text_labels"], strict=True)
        candidates = []
        for index, (coordinates, score, label) in enumerate(entries):
            if type(score) not in (int, float) or not self.threshold <= score <= 1:
                continue
            box = _clip_box(coordinates, source.size)
            if box is not None and isinstance(label, str):
                candidates.append((index, GroundedDetection("animal", score, box, label)))
        candidates.sort(key=lambda item: (-item[1].confidence, item[1].box, item[1].prompt, item[0]))
        kept = []
        for index, item in candidates:
            if all(box_iou(item.box, prior.box) < self.nms_iou for _, prior in kept):
                kept.append((index, item))
        return kept
