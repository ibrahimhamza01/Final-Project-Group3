"""Standalone inference interface for Issue #32 experimental classifiers."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

_EXPERIMENT_DIR = Path(__file__).resolve().parent
_CODE_SRC = _EXPERIMENT_DIR.parents[1] / "src"
for _p in (str(_EXPERIMENT_DIR), str(_CODE_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wildquest.detection.crops import ImageSource, prepare_image
from wildquest.inference.classifier import (
    ClassificationResult,
    ProbabilityResult,
    SpeciesPrediction,
    _resolve_device,
    _species_from_mapping,
)

from model.architecture import build_experimental_model
from model.transforms import build_eval_transform


class ExperimentalClassifier:
    """Reproducible, self-contained classifier interface for Issue #32."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        device: str | torch.device = "cpu",
        temperature: float | None = None,
        class_mapping_path: str | Path | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Experimental checkpoint not found: {self.checkpoint_path}")

        self.device = _resolve_device(device)
        payload = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or "model_state_dict" not in payload:
            raise ValueError(f"Invalid experimental checkpoint format: {self.checkpoint_path}")

        config = payload.get("config", {})
        self.arch = str(payload.get("arch") or config.get("arch") or "convnext_small")
        self.image_size = int(payload.get("image_size") or config.get("image_size") or 384)
        self.eval_crop_pct = float(payload.get("eval_crop_pct") or config.get("eval_crop_pct") or 0.875)
        self.num_classes = int(payload.get("num_classes") or config.get("num_classes") or 25)
        self.temperature = float(
            temperature if temperature is not None else payload.get("temperature", 1.0)
        )
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")

        if class_mapping_path is not None:
            mapping = json.loads(Path(class_mapping_path).read_text(encoding="utf-8"))
            self.species = _species_from_mapping(mapping, str(class_mapping_path))
        elif "species" in payload and len(payload["species"]) == self.num_classes:
            self.species = tuple(str(s) for s in payload["species"])
        else:
            default_mapping = _EXPERIMENT_DIR.parents[1] / "configs" / "class_mapping.json"
            mapping = json.loads(default_mapping.read_text(encoding="utf-8"))
            self.species = _species_from_mapping(mapping, str(default_mapping))

        model, model_meta = build_experimental_model(
            self.arch,
            num_classes=self.num_classes,
            pretrained=False,
            drop_path_rate=float(config.get("drop_path_rate", 0.0)),
            dropout=float(config.get("dropout", 0.0)),
        )
        model.load_state_dict(payload["model_state_dict"], strict=True)
        model.eval()
        model.to(self.device)

        self._model = model
        self._transform = build_eval_transform(self.image_size, crop_pct=self.eval_crop_pct)
        self.metadata: dict[str, Any] = {
            "checkpoint": str(self.checkpoint_path),
            "arch": self.arch,
            "image_size": self.image_size,
            "eval_crop_pct": self.eval_crop_pct,
            "num_classes": self.num_classes,
            "temperature": self.temperature,
            "device": str(self.device),
            "parameter_count": model_meta["parameter_count"],
            "epoch": payload.get("epoch"),
            "best_val_top1": payload.get("best_val_top1"),
        }

    @torch.inference_mode()
    def predict_logits(self, image: ImageSource) -> torch.Tensor:
        """Return raw 25-class logits on CPU for a single EXIF-oriented RGB image."""
        rgb = prepare_image(image)
        tensor = self._transform(rgb).unsqueeze(0).to(self.device)
        logits = self._model(tensor).squeeze(0).detach().float().cpu()
        return logits

    def predict(self, image: ImageSource, *, temperature: float | None = None) -> ProbabilityResult:
        """Return calibrated Top-1, Top-3, and full 25-class probability vector."""
        temp = float(temperature if temperature is not None else self.temperature)
        if temp <= 0:
            raise ValueError("temperature must be positive")
        logits = self.predict_logits(image)
        probs = F.softmax(logits / temp, dim=0)
        scores, indices = torch.topk(probs, k=min(3, self.num_classes))

        top3 = tuple(
            SpeciesPrediction(
                class_id=int(idx.item()),
                scientific_name=self.species[int(idx.item())],
                confidence=float(score.item()),
            )
            for score, idx in zip(scores, indices)
        )
        prob_tuple = tuple(float(p) for p in probs.tolist())
        return ProbabilityResult(
            classification=ClassificationResult(primary=top3[0], top3=top3),
            probabilities=prob_tuple,
        )
