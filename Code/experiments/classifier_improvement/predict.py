"""Raw probability adapter for V2 and explicit standalone calibration."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

_EXPERIMENT_DIR = Path(__file__).resolve().parent
_CODE = _EXPERIMENT_DIR.parents[1]
for _p in (str(_CODE), str(_CODE / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wildquest.detection.crops import prepare_image
from wildquest.inference.adaptive import rank_probabilities
from wildquest.inference.classifier import _resolve_device

from experiments.classifier_improvement.model.architecture import build_experimental_model
from experiments.classifier_improvement.model.artifacts import resolve_artifact
from experiments.classifier_improvement.model.dataset import frozen_species
from experiments.classifier_improvement.model.transforms import build_eval_transform


def validate_temperature(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("Temperature must be a finite positive number")
    return float(value)


class ExperimentalClassifier:
    """Keep one model loaded and return raw scores to any V2 caller."""

    def __init__(self, checkpoint_path, *, device="cpu", temperature=None, checkpoint_sha256=None):
        self.checkpoint_path = Path(checkpoint_path)
        self.temperature = validate_temperature(1.0 if temperature is None else temperature)
        self.species = frozen_species(_CODE / "configs")
        self.device = _resolve_device(device)
        payload, self.metadata = resolve_artifact(self.checkpoint_path, self.species, checkpoint_sha256)

        self.arch = self.metadata["arch"]
        self.image_size = self.metadata["image_size"]
        self.eval_crop_pct = self.metadata["eval_crop_pct"]
        self.num_classes = self.metadata["num_classes"]
        config = payload["config"]
        model, model_meta = build_experimental_model(
            self.arch, num_classes=self.num_classes, pretrained=False,
            drop_path_rate=config["drop_path_rate"], dropout=config["dropout"],
        )
        try:
            model.load_state_dict(payload["model_state_dict"], strict=True)
        except RuntimeError as exc:
            raise ValueError(f"Incompatible experimental model state: {self.checkpoint_path}") from exc
        author = self.metadata["author_provenance"]
        if author and author["model"]["parameter_count"] != model_meta["parameter_count"]:
            raise ValueError("Parameter count differs from received provenance")
        self._model = model.eval().to(self.device)
        self._transform = build_eval_transform(self.image_size, crop_pct=self.eval_crop_pct)
        self.metadata.update(device=str(self.device), parameter_count=model_meta["parameter_count"],
                             standalone_temperature=self.temperature)

    @torch.inference_mode()
    def forward_logits(self, tensors):
        """Run already transformed NCHW inputs using float32 inference."""
        logits = self._model(tensors.to(self.device, non_blocking=self.device.type == "cuda"))
        if (not isinstance(logits, torch.Tensor) or not logits.is_floating_point()
                or logits.shape != (len(tensors), self.num_classes) or not logits.isfinite().all()):
            raise ValueError("Expected a finite batch of 25-class logits")
        return logits.detach().float().cpu()

    def predict_logits(self, image):
        return self.forward_logits(self._transform(prepare_image(image)).unsqueeze(0))[0]

    def predict_probabilities(self, image):
        """V2 protocol. These probabilities always have temperature 1."""
        return rank_probabilities(self.predict_logits(image).softmax(dim=0).tolist(), self.species)

    def predict(self, image, *, temperature=None):
        """Standalone ranked prediction with an optional single temperature."""
        temp = self.temperature if temperature is None else validate_temperature(temperature)
        logits = self.predict_logits(image)
        # Center before scaling to avoid overflow for extreme positive temperatures.
        scores = ((logits.double() - logits.max()) / temp).softmax(dim=0)
        return rank_probabilities(scores.tolist(), self.species)
