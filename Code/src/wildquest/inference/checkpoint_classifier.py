"""Loaded classifier adapter for provenance-verified torchvision checkpoints."""

from __future__ import annotations

import math
from pathlib import Path

import torch

from wildquest.classifier.backbones import build_backbone
from wildquest.classifier.preprocessing import build_eval_transform
from wildquest.detection.crops import prepare_image

from .adaptive import rank_probabilities
from .classifier import _CONFIG_DIR, _resolve_device
from .model_artifacts import frozen_species, resolve_artifact


def validate_temperature(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("Temperature must be a finite positive number")
    return float(value)


class CheckpointClassifier:
    """Keep one model loaded and return raw scores to any V2 caller."""

    def __init__(self, checkpoint_path, *, device="cpu", temperature=None, checkpoint_sha256=None,
                 received=None, expected_metadata=None):
        self.checkpoint_path = Path(checkpoint_path)
        self.temperature = validate_temperature(1.0 if temperature is None else temperature)
        self.species = frozen_species(_CONFIG_DIR)
        self.device = _resolve_device(device)
        payload, self.metadata = resolve_artifact(
            self.checkpoint_path, self.species, checkpoint_sha256, received=received or {},
        )
        for key, expected in (expected_metadata or {}).items():
            if self.metadata[key] != expected:
                raise ValueError(f"Checkpoint {key} differs from the selected classifier: {self.checkpoint_path}")

        self.arch = self.metadata["arch"]
        self.image_size = self.metadata["image_size"]
        self.eval_crop_pct = self.metadata["eval_crop_pct"]
        self.num_classes = self.metadata["num_classes"]
        config = payload["config"]
        model, model_meta = build_backbone(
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
        source = prepare_image(image)
        if not source.width or not source.height:
            raise ValueError("Classifier image must have nonzero width and height")
        return self.forward_logits(self._transform(source).unsqueeze(0))[0]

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
