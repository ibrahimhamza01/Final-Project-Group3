"""Deterministic synthetic inputs for the V2 evaluation CLI."""

import io

from PIL import Image

from wildquest.detection.megadetector import Detection
from wildquest.inference.adaptive import AdaptivePolicy, rank_probabilities

from .final_runner import CLASS_COUNT, Sample
from .final_v2 import EvaluationPipeline, load_production_settings
from .predictions import load_species


def synthetic_v2(config):
    settings = load_production_settings(config)
    species = load_species()

    class Classifier:
        def predict_probabilities(self, image):
            scenario = image.getpixel((0, 0))[0]
            cropped = image.size != (64, 64)
            if scenario == 7 or scenario == 4 and cropped or scenario in {5, 6} and not cropped:
                raise RuntimeError("Synthetic classifier failure")
            if scenario == 9:
                return {"probabilities": [float("nan")]}
            predicted = 1 if scenario == 2 and not cropped else 0
            confidence = 0.2 if scenario == 8 else 0.9
            tail = (1 - confidence) / (CLASS_COUNT - 1)
            return rank_probabilities([confidence if i == predicted else tail for i in range(CLASS_COUNT)],
                                      species)

    class Detector:
        def detect_indexed(self, image):
            scenario = image.getpixel((0, 0))[0]
            if scenario in {3, 7}:
                raise RuntimeError("Synthetic detector failure")
            if scenario == 0:
                return []
            if scenario == 9:
                return [(7, Detection("animal", 0.88, (-1, 0, 9, 9))), "malformed"]
            detections = [(4, Detection("animal", 0.88, (8, 8, 30, 30)))]
            if scenario in {2, 6}:
                detections.append((9, Detection("animal", 0.86, (30, 30, 55, 55))))
            return detections

    def read_image(sample):
        scenario = int(sample.sample_id)
        if scenario == 10:
            return b"invalid image bytes"
        with io.BytesIO() as stream:
            Image.new("RGB", (64, 64), (scenario, 0, 0)).save(stream, format="PNG")
            return stream.getvalue()

    samples = []
    for i in range(11):
        truth = i % 2
        samples.append(Sample(str(i), "synthetic", f"synthetic/{i}.png", truth,
                              photo_id=str(i), observation_uuid=f"observation-{i // 2}",
                              group="Synthetic wildlife", scientific_name=species[truth]))
    detector = Detector() if settings["mode"] == "adaptive" else None
    return samples, EvaluationPipeline(Classifier(), species, detector, AdaptivePolicy(**settings["policy"])), read_image
