"""Load the frozen EfficientNet-B0 classifier and predict species from animal crops."""

from __future__ import annotations

import hashlib
import json
import pickle
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

if TYPE_CHECKING:
    import torch

_CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs"
_CLASS_COUNT = 25
_CLASS_KEYS = tuple(str(class_id) for class_id in range(_CLASS_COUNT))


@dataclass(frozen=True)
class SpeciesPrediction:
    """A frozen class ID and scientific name with its softmax probability."""

    class_id: int
    scientific_name: str
    confidence: float


@dataclass(frozen=True)
class ClassificationResult:
    """One crop's best match and three descending predictions, including the best."""

    primary: SpeciesPrediction
    top3: tuple[SpeciesPrediction, ...]


@dataclass(frozen=True)
class ProbabilityResult:
    """Ranked predictions and unrounded softmax scores in frozen class order."""

    classification: ClassificationResult
    probabilities: tuple[float, ...]


def _resolve_device(device: str | torch.device) -> torch.device:
    import torch

    try:
        resolved = torch.device(device)
    except (TypeError, RuntimeError) as exc:
        raise ValueError(
            f"Invalid classifier device {device!r}. Use 'cpu', 'cuda', or 'cuda:N'."
        ) from exc
    if resolved.type not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported classifier device {resolved}. Use CPU or CUDA.")
    if resolved.type == "cuda":
        if isinstance(device, str) and device.startswith("cuda:") and str(resolved) != device:
            raise ValueError(f"CUDA device index in {device!r} is out of range")
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device {resolved} is unavailable. Use 'cpu' for inference.")
        if resolved.index is None:
            return torch.device("cuda", torch.cuda.current_device())
        if not 0 <= resolved.index < torch.cuda.device_count():
            raise RuntimeError(f"CUDA device {resolved} is unavailable. Its index is out of range.")
    return resolved


def _species_from_mapping(mapping: object, source: str) -> tuple[str, ...]:
    if not isinstance(mapping, dict) or mapping.keys() != {"id_to_label", "label_to_id"}:
        raise ValueError(f"{source} must contain id_to_label and label_to_id")

    id_to_label = mapping["id_to_label"]
    label_to_id = mapping["label_to_id"]
    if not isinstance(id_to_label, dict) or id_to_label.keys() != set(_CLASS_KEYS):
        raise ValueError(f"{source} must define contiguous class IDs 0 through {_CLASS_COUNT - 1}")
    names = tuple(id_to_label[key] for key in _CLASS_KEYS)
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError(f"{source} must define a scientific name for every class ID")
    expected_reverse = {name: class_id for class_id, name in enumerate(names)}
    if (len(expected_reverse) != _CLASS_COUNT or not isinstance(label_to_id, dict)
            or any(type(class_id) is not int for class_id in label_to_id.values())
            or label_to_id != expected_reverse):
        raise ValueError(f"{source} must map unique scientific names back to their class IDs")
    return names


def _load_checkpoint(path: Path) -> dict:
    import torch

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Classifier checkpoint not found: {path}") from exc
    except (OSError, EOFError, pickle.UnpicklingError, RuntimeError, ValueError, IndexError) as exc:
        raise ValueError(f"Cannot load classifier checkpoint {path}: {exc}") from exc
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Classifier checkpoint {path} must contain a metadata dictionary")

    for field in ("class_mapping", "manifest_sha256", "model_state_dict"):
        if field not in checkpoint:
            raise ValueError(f"Classifier checkpoint {path} is missing {field}")
    return checkpoint


class EfficientNetClassifier:
    """Load a local training checkpoint once and classify in-memory PIL crops."""

    def __init__(self, checkpoint_path: str | Path, *, device: str | torch.device = "cpu",
                 preprocessing_override: str | None = None):
        from wildquest.classifier.dataset import LEGACY_PREPROCESSING, configured_transform, image_transforms
        from wildquest.classifier.model import build_model

        self._device = _resolve_device(device)
        path = Path(checkpoint_path)
        checkpoint = _load_checkpoint(path)

        mapping_path = _CONFIG_DIR / "class_mapping.json"
        mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
        self._species = _species_from_mapping(mapping, f"Repository class mapping {mapping_path}")
        checkpoint_species = _species_from_mapping(
            checkpoint["class_mapping"], f"Checkpoint class mapping ({path})"
        )
        if checkpoint_species != self._species:
            raise ValueError(f"Checkpoint class mapping differs from repository mapping: {path}")

        manifest = _CONFIG_DIR / "dataset_manifest.csv"
        actual_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
        checkpoint_sha = checkpoint["manifest_sha256"]
        if not isinstance(checkpoint_sha, str) or checkpoint_sha != actual_sha:
            raise ValueError(f"Checkpoint manifest hash differs from frozen local manifest: {path}")

        state_dict = checkpoint["model_state_dict"]
        if not isinstance(state_dict, Mapping) or any(not isinstance(key, str) for key in state_dict):
            raise ValueError(
                f"Classifier checkpoint {path} must contain a model state dictionary with string keys"
            )
        model = build_model(num_classes=_CLASS_COUNT, pretrained=False)
        try:
            model.load_state_dict(state_dict, strict=True)
        except RuntimeError as exc:
            raise ValueError(f"Incompatible EfficientNet-B0 model state in {path}: {exc}") from exc
        self._model = model.to(self._device).eval()
        declared = checkpoint.get("preprocessing", LEGACY_PREPROCESSING)
        self.preprocessing = declared if preprocessing_override is None else preprocessing_override
        self._transform = (image_transforms("val") if self.preprocessing == LEGACY_PREPROCESSING
                           else configured_transform("val", self.preprocessing))
        self.training_metadata = {
            key: checkpoint[key]
            for key in ("epoch", "stage", "last_unfrozen_blocks", "val_accuracy",
                        "val_loss", "config", "pretrained_weights")
            if key in checkpoint
        }

    @property
    def species(self):
        return self._species

    def predict(self, crop: Image.Image) -> ClassificationResult:
        """Classify one already-extracted crop with the training validation transform."""
        return self._predict(crop, include_probabilities=False)

    def predict_probabilities(self, crop: Image.Image) -> ProbabilityResult:
        """Return full probabilities and the production Top-3 from one forward pass."""
        return self._predict(crop, include_probabilities=True)

    def predict_batch(self, images) -> list[ProbabilityResult]:
        """Evaluate a batch with the same preprocessing, class mapping and ranking."""
        return self._predict_batch(images, include_probabilities=True)

    def _input_tensor(self, crop):
        if not isinstance(crop, Image.Image):
            raise TypeError("Classifier crop must be a PIL image")
        if crop.width == 0 or crop.height == 0:
            raise ValueError("Classifier crop must have nonzero width and height")
        if crop.mode != "RGB":
            crop = crop.convert("RGB")
        return self._transform(crop)

    def _predict(self, crop, *, include_probabilities):
        return self._predict_batch((crop,), include_probabilities=include_probabilities)[0]

    def _predict_batch(self, images, *, include_probabilities):
        import torch

        tensors = [self._input_tensor(image) for image in images]
        if not tensors:
            return []
        batch = torch.stack(tensors).to(self._device)
        with torch.inference_mode():
            logits = self._model(batch)
            if (not isinstance(logits, torch.Tensor) or logits.shape != (len(tensors), _CLASS_COUNT)
                    or not logits.is_floating_point()):
                raise RuntimeError(
                    f"Classifier must return floating-point logits of shape ({len(tensors)}, {_CLASS_COUNT})"
                )
            if not torch.isfinite(logits).all():
                raise RuntimeError("Classifier returned non-finite logits")
            probabilities = logits.softmax(dim=1)
            confidences, class_ids = probabilities.topk(3, dim=1, sorted=True)
            scores = probabilities.tolist() if include_probabilities else [None] * len(tensors)
            predictions = []
            for ids, confidences_row, probabilities_row in zip(class_ids.tolist(), confidences.tolist(), scores):
                top3 = tuple(
                    SpeciesPrediction(class_id, self._species[class_id], confidence)
                    for class_id, confidence in zip(ids, confidences_row)
                )
                classification = ClassificationResult(primary=top3[0], top3=top3)
                predictions.append(ProbabilityResult(classification, tuple(probabilities_row))
                                   if include_probabilities else classification)
            return predictions
