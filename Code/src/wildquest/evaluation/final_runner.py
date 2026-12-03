"""Final held-out evaluation runner: configuration, test-set protection, and prediction export.

Importing this module does not import PyTorch; only ``run_classifier`` and the detector
builder do. That keeps protection, export validation, and reporting testable without a
model, a GPU, or any dataset images.

Splits
    val                 development split; no confirmation needed
    test, dmv_test      held-out splits; need an explicit confirmation plus a frozen config
    synthetic           development fixtures only (report mode); never read from the manifest
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import re
import shlex
import subprocess
import sys
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Iterable, Sequence

from .predictions import load_species

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CONFIG_PATH = ROOT / "Code/configs/final_evaluation.json"
CLASS_COUNT = 25

DEVELOPMENT_SPLITS = ("val",)
HELD_OUT_SPLITS = ("test", "dmv_test")
MANIFEST_SPLITS = DEVELOPMENT_SPLITS + HELD_OUT_SPLITS
SYNTHETIC_SPLIT = "synthetic"
SPLIT_LABELS = {
    "val": "Validation",
    "test": "General test",
    "dmv_test": "DMV test",
    SYNTHETIC_SPLIT: "Synthetic fixture",
}
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

PROB_COLUMNS = tuple(f"prob_{i}" for i in range(CLASS_COUNT))
PREDICTION_FIELDS = (
    "sample_id", "split", "local_path", "status", "true_class_id", "pred_class_id",
    "confidence", "cross_entropy", "latency_ms", "photo_id", "observer_id", "license",
    "image_width", "image_height", "mean_brightness", *PROB_COLUMNS,
)
FAILURE_FIELDS = ("sample_id", "split", "local_path", "status", "true_class_id",
                  "error_stage", "error_type", "error_message")
# Probabilities are written with 9 significant digits: an exact round trip for float32
# softmax output, so the written vector keeps its argmax and sums to 1 within 1e-6.
PROB_FORMAT = ".9g"
PROB_SUM_TOLERANCE = 1e-4


class HeldOutAccessError(PermissionError):
    """Raised when a held-out split is requested without the required safeguards."""


class FinalEvaluationError(ValueError):
    """Invalid configuration, inputs, or prediction records."""


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class PipelineSettings:
    detector_bundle: str | None = None
    detector_threshold: float = 0.2
    detector_device: str = "cpu"


@dataclass(frozen=True)
class FinalEvaluationConfig:
    """Frozen settings for a formal run. Paths are relative to the repository root."""

    run_id: str | None = None
    final_model_selected: bool = False
    checkpoint: str = "outputs/baselines/efficientnet_b0_v1/best.pt"
    checkpoint_sha256: str | None = None
    manifest: str = "Code/configs/dataset_manifest.csv"
    class_mapping: str = "Code/configs/class_mapping.json"
    output_root: str = "outputs/final_evaluation"
    batch_size: int = 64
    num_workers: int = 2
    device: str = "auto"
    seed: int = 42
    review_threshold: float | None = None
    high_confidence: float = 0.9
    examples_per_figure: int = 8
    bootstrap_resamples: int = 1000
    pipeline: PipelineSettings = field(default_factory=PipelineSettings)

    def __post_init__(self):
        def fail(name, why):
            raise FinalEvaluationError(f"Invalid final evaluation setting {name}: {why}")

        if self.run_id is not None and not RUN_ID_PATTERN.match(str(self.run_id)):
            fail("run_id", "use 1-64 letters, digits, '.', '_' or '-'")
        if not isinstance(self.final_model_selected, bool):
            fail("final_model_selected", "must be true or false")
        if self.checkpoint_sha256 is not None and not SHA256_PATTERN.match(str(self.checkpoint_sha256)):
            fail("checkpoint_sha256", "must be 64 lowercase hexadecimal characters")
        for name in ("batch_size", "examples_per_figure"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                fail(name, "must be a positive integer")
        for name in ("num_workers", "seed", "bootstrap_resamples"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                fail(name, "must be a non-negative integer")
        if self.device not in ("auto", "cpu") and not re.fullmatch(r"cuda(:\d+)?", str(self.device)):
            fail("device", "use auto, cpu, cuda or cuda:N")
        for name in ("review_threshold", "high_confidence"):
            value = getattr(self, name)
            if value is None and name == "review_threshold":
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
                fail(name, "must be a number in [0, 1]")
        if not isinstance(self.pipeline, PipelineSettings):
            fail("pipeline", "must be an object")
        if not 0 <= self.pipeline.detector_threshold <= 1:
            fail("pipeline.detector_threshold", "must be in [0, 1]")

    @classmethod
    def from_dict(cls, data: dict) -> "FinalEvaluationConfig":
        if not isinstance(data, dict):
            raise FinalEvaluationError("Final evaluation config must be a JSON object")
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise FinalEvaluationError(f"Unknown final evaluation setting(s): {', '.join(unknown)}")
        data = dict(data)
        pipeline = data.pop("pipeline", None) or {}
        pipeline_known = {f.name for f in fields(PipelineSettings)}
        if not isinstance(pipeline, dict) or set(pipeline) - pipeline_known:
            raise FinalEvaluationError(
                f"pipeline settings must be an object with keys {sorted(pipeline_known)}")
        return cls(**data, pipeline=PipelineSettings(**pipeline))

    @classmethod
    def load(cls, path=DEFAULT_CONFIG_PATH) -> "FinalEvaluationConfig":
        path = Path(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise FinalEvaluationError(f"Cannot read final evaluation config {path}: {exc}") from exc
        return cls.from_dict(data)

    def with_overrides(self, **overrides) -> "FinalEvaluationConfig":
        return replace(self, **{k: v for k, v in overrides.items() if v is not None})

    def resolve(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else ROOT / path

    def to_dict(self) -> dict:
        return asdict(self)


# Fields that define *what* is evaluated. A held-out run must take them from the frozen
# config file, never from command-line overrides.
FROZEN_FIELDS = ("run_id", "checkpoint", "checkpoint_sha256", "manifest", "class_mapping",
                 "review_threshold", "pipeline")


# --------------------------------------------------------------------------------------
# Held-out protection
# --------------------------------------------------------------------------------------

_AUTHORIZATION_TOKEN = object()


@dataclass(frozen=True)
class SplitAuthorization:
    """Proof that ``authorize_split`` accepted a split. Required to read held-out rows."""

    split: str
    held_out: bool
    run_id: str
    confirmed: bool
    _token: object = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if self._token is not _AUTHORIZATION_TOKEN:
            raise HeldOutAccessError("SplitAuthorization can only be created by authorize_split()")


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def default_run_id(now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    return "dev-" + now.strftime("%Y%m%dT%H%M%SZ")


def authorize_split(split: str, config: FinalEvaluationConfig, *, confirmation: str | None,
                    checkpoint_sha256: str | None, cli_overrides: Iterable[str] = (),
                    report_only: bool = False) -> SplitAuthorization:
    """Check every safeguard for ``split`` and return an authorization, or raise.

    Held-out splits need all of:
      * ``confirmation`` equal to the split name (``--confirm-held-out test``);
      * ``final_model_selected: true`` and a ``run_id`` in the frozen config;
      * ``checkpoint_sha256`` in the config matching the checkpoint being evaluated;
      * no command-line overrides of frozen fields.
    In report-only mode (re-scoring an existing predictions file) only the confirmation
    is required, because no model is run and no image is read.
    """
    allowed = MANIFEST_SPLITS + ((SYNTHETIC_SPLIT,) if report_only else ())
    if split not in allowed:
        raise FinalEvaluationError(f"Unknown split {split!r}; choose from {', '.join(allowed)}")
    if split not in HELD_OUT_SPLITS:
        if confirmation is not None:
            raise FinalEvaluationError(
                f"--confirm-held-out is only for the held-out splits {HELD_OUT_SPLITS}; "
                f"split {split!r} does not need it")
        return SplitAuthorization(split, False, config.run_id or default_run_id(), False,
                                  _AUTHORIZATION_TOKEN)

    if confirmation != split:
        raise HeldOutAccessError(
            f"Refusing to evaluate held-out split {split!r}. Formal runs require "
            f"'--confirm-held-out {split}' after the model and evaluation config are frozen. "
            "Use --split val for development.")
    if report_only:
        if not config.run_id:
            raise HeldOutAccessError("Set run_id in the final evaluation config for held-out reports")
        return SplitAuthorization(split, True, config.run_id, True, _AUTHORIZATION_TOKEN)

    problems = []
    overridden = sorted(set(cli_overrides) & set(FROZEN_FIELDS))
    if overridden:
        problems.append("command-line overrides of frozen settings are not allowed: "
                        + ", ".join(overridden))
    if config.final_model_selected is not True:
        problems.append("final_model_selected must be true in the frozen config")
    if not config.run_id:
        problems.append("run_id must be set in the frozen config")
    if not config.checkpoint_sha256:
        problems.append("checkpoint_sha256 must be recorded in the frozen config")
    elif checkpoint_sha256 != config.checkpoint_sha256:
        problems.append(f"checkpoint SHA-256 {checkpoint_sha256} does not match the frozen "
                        f"config ({config.checkpoint_sha256})")
    if problems:
        raise HeldOutAccessError(f"Held-out split {split!r} refused: " + "; ".join(problems))
    return SplitAuthorization(split, True, config.run_id, True, _AUTHORIZATION_TOKEN)


def create_run_directory(output_root, run_id: str, split: str) -> Path:
    """Create ``<output_root>/<run_id>/<split>``; refuse to reuse an existing directory."""
    if not RUN_ID_PATTERN.match(run_id):
        raise FinalEvaluationError(f"Invalid run_id {run_id!r}")
    run_dir = Path(output_root) / run_id / split
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise FinalEvaluationError(
            f"{run_dir} already exists. Results are never overwritten; choose a new run_id "
            "or move the old results.") from None
    return run_dir


# --------------------------------------------------------------------------------------
# Manifest, class mapping, and checkpoint compatibility
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Sample:
    sample_id: str
    split: str
    local_path: str
    true_class_id: int
    photo_id: str = ""
    observer_id: str = ""
    license: str = ""
    image_width: str = ""
    image_height: str = ""


def load_class_mapping(path) -> dict:
    mapping = json.loads(Path(path).read_text(encoding="utf-8"))
    labels = mapping.get("id_to_label") if isinstance(mapping, dict) else None
    if not isinstance(labels, dict) or set(labels) != {str(i) for i in range(CLASS_COUNT)}:
        raise FinalEvaluationError(f"{path} must define class IDs 0 through {CLASS_COUNT - 1}")
    if tuple(labels[str(i)] for i in range(CLASS_COUNT)) != load_species():
        raise FinalEvaluationError(f"{path} differs from the frozen repository class mapping")
    return mapping


def verify_manifest(manifest_path) -> str:
    """Return the manifest SHA-256 after checking it against dataset_manifest.sha256."""
    manifest_path = Path(manifest_path)
    actual = sha256_file(manifest_path)
    record = manifest_path.with_suffix(".sha256")
    if record.is_file():
        recorded = record.read_text(encoding="utf-8").split()[0].lower()
        if recorded != actual:
            raise FinalEvaluationError(
                f"{manifest_path} SHA-256 {actual} differs from the frozen record {recorded}")
    return actual


def load_split_samples(manifest_path, split: str, authorization: SplitAuthorization,
                       limit: int | None = None) -> list[Sample]:
    """Read exactly one split's rows from the frozen manifest.

    Held-out rows are returned only with a matching authorization. Rows of other splits are
    never returned, so validation, general test, and DMV test records cannot be mixed.
    """
    if not isinstance(authorization, SplitAuthorization) or authorization.split != split:
        raise HeldOutAccessError(f"No authorization for split {split!r}")
    if split not in MANIFEST_SPLITS:
        raise FinalEvaluationError(f"Split {split!r} is not a manifest split")
    if split in HELD_OUT_SPLITS and (not authorization.held_out or not authorization.confirmed):
        raise HeldOutAccessError(f"Held-out split {split!r} needs a confirmed authorization")
    if limit is not None and (authorization.held_out or limit < 1):
        raise FinalEvaluationError("--limit is only for development runs and must be >= 1")

    species = load_species()
    samples, seen = [], set()
    with Path(manifest_path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"class_id", "split", "photo_id", "scientific_name", "local_path"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise FinalEvaluationError(f"Manifest lacks columns: {', '.join(sorted(missing))}")
        for row in reader:
            if row["split"] != split:
                continue
            class_id = int(row["class_id"])
            if not 0 <= class_id < CLASS_COUNT or row["scientific_name"] != species[class_id]:
                raise FinalEvaluationError(f"Manifest/class mapping mismatch for photo {row['photo_id']}")
            relative = Path(row["local_path"])
            expected_parent = Path("data/raw/images") / split / f"{class_id:02d}"
            if relative.is_absolute() or ".." in relative.parts or relative.parent != expected_parent:
                raise FinalEvaluationError(f"Unsafe or unexpected image path: {relative}")
            sample_id = row["photo_id"]
            if sample_id in seen:
                raise FinalEvaluationError(f"Duplicate photo_id {sample_id} in split {split}")
            seen.add(sample_id)
            samples.append(Sample(
                sample_id=sample_id, split=split, local_path=relative.as_posix(),
                true_class_id=class_id, photo_id=sample_id,
                observer_id=row.get("observer_id", ""), license=row.get("license", ""),
                image_width=row.get("downloaded_width", ""),
                image_height=row.get("downloaded_height", "")))
            if limit is not None and len(samples) >= limit:
                break
    if not samples:
        raise FinalEvaluationError(f"No {split} rows in {manifest_path}")
    return samples


def check_checkpoint_metadata(checkpoint: dict, mapping: dict, manifest_sha256: str) -> dict:
    """Validate checkpoint/mapping/manifest compatibility; return training metadata."""
    if not isinstance(checkpoint, dict):
        raise FinalEvaluationError("Checkpoint must contain a metadata dictionary")
    for key in ("model_state_dict", "class_mapping", "manifest_sha256"):
        if key not in checkpoint:
            raise FinalEvaluationError(f"Checkpoint is missing {key}")
    if checkpoint["class_mapping"] != mapping:
        raise FinalEvaluationError("Checkpoint class mapping differs from the frozen class mapping")
    if checkpoint["manifest_sha256"] != manifest_sha256:
        raise FinalEvaluationError("Checkpoint manifest hash differs from the frozen manifest")
    keys = ("epoch", "stage", "last_unfrozen_blocks", "val_accuracy", "val_loss",
            "pretrained_weights", "config")
    return {key: checkpoint.get(key) for key in keys}


# --------------------------------------------------------------------------------------
# Prediction rows
# --------------------------------------------------------------------------------------

def _finite(value, name) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise FinalEvaluationError(f"{name} must be finite")
    return value


def prediction_row(sample: Sample, probabilities: Sequence[float], *,
                   cross_entropy: float | None = None, latency_ms: float | None = None,
                   mean_brightness: float | None = None) -> dict:
    """Validate one probability vector and build a predictions.csv row.

    The predicted class is the highest probability (lowest class ID on ties), so the row
    always satisfies the evaluation framework's "pred_class_id has a maximum" rule.
    """
    if len(probabilities) != CLASS_COUNT:
        raise FinalEvaluationError(
            f"{sample.sample_id}: expected {CLASS_COUNT} probabilities, got {len(probabilities)}")
    probs = [_finite(p, f"{sample.sample_id} probability") for p in probabilities]
    if any(not 0 <= p <= 1 for p in probs):
        raise FinalEvaluationError(f"{sample.sample_id}: probabilities must be in [0, 1]")
    if abs(math.fsum(probs) - 1) > PROB_SUM_TOLERANCE:
        raise FinalEvaluationError(f"{sample.sample_id}: probabilities sum to {math.fsum(probs):.6f}")
    written = [format(p, PROB_FORMAT) for p in probs]
    values = [float(p) for p in written]
    pred_id = max(range(CLASS_COUNT), key=lambda i: (values[i], -i))
    row = {
        "sample_id": sample.sample_id,
        "split": sample.split,
        "local_path": sample.local_path,
        "status": "ok",
        "true_class_id": sample.true_class_id,
        "pred_class_id": pred_id,
        "confidence": written[pred_id],
        "cross_entropy": "" if cross_entropy is None else format(_finite(cross_entropy, "loss"), ".9g"),
        "latency_ms": "" if latency_ms is None else f"{_finite(latency_ms, 'latency'):.4f}",
        "photo_id": sample.photo_id,
        "observer_id": sample.observer_id,
        "license": sample.license,
        "image_width": sample.image_width,
        "image_height": sample.image_height,
        "mean_brightness": "" if mean_brightness is None else f"{mean_brightness:.2f}",
    }
    row.update(zip(PROB_COLUMNS, written))
    return row


def failure_row(sample: Sample, stage: str, error: BaseException | str) -> dict:
    error_type = type(error).__name__ if isinstance(error, BaseException) else "Error"
    return {
        "sample_id": sample.sample_id, "split": sample.split, "local_path": sample.local_path,
        "status": "failed", "true_class_id": sample.true_class_id, "error_stage": stage,
        "error_type": error_type, "error_message": str(error)[:500],
    }


def write_prediction_files(run_dir, rows: list[dict], failures: list[dict], split: str,
                           columns=PREDICTION_FIELDS) -> tuple[Path, Path]:
    """Write predictions.csv and failed_samples.csv after checking IDs and splits."""
    ids = [r["sample_id"] for r in rows] + [f["sample_id"] for f in failures]
    duplicates = sorted({i for i in ids if ids.count(i) > 1}) if len(set(ids)) != len(ids) else []
    if duplicates:
        raise FinalEvaluationError(f"Duplicate sample IDs: {', '.join(duplicates[:5])}")
    mixed = {r["split"] for r in rows} | {f["split"] for f in failures}
    if mixed - {split}:
        raise FinalEvaluationError(f"Records from other splits found: {sorted(mixed - {split})}")
    if not rows:
        raise FinalEvaluationError("No sample was predicted successfully; see failed_samples.csv")
    run_dir = Path(run_dir)
    predictions_path = run_dir / "predictions.csv"
    failures_path = run_dir / "failed_samples.csv"
    for path, header, records in ((predictions_path, columns, rows),
                                  (failures_path, FAILURE_FIELDS, failures)):
        with path.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=header)
            writer.writeheader()
            writer.writerows(records)
    return predictions_path, failures_path


# --------------------------------------------------------------------------------------
# Standalone classifier inference (PyTorch)
# --------------------------------------------------------------------------------------

def resolve_device(name: str):
    import torch

    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise FinalEvaluationError("CUDA is unavailable; use --device cpu")
    return device


def load_classifier(checkpoint_path, mapping: dict, manifest_sha256: str, device):
    """Load the EfficientNet-B0 checkpoint with the training code's model builder."""
    import torch

    from wildquest.classifier.model import build_model

    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except FileNotFoundError:
        raise FinalEvaluationError(f"Checkpoint not found: {checkpoint_path}") from None
    training = check_checkpoint_metadata(checkpoint, mapping, manifest_sha256)
    model = build_model(num_classes=CLASS_COUNT, pretrained=False)
    try:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    except RuntimeError as exc:
        raise FinalEvaluationError(f"Incompatible EfficientNet-B0 weights: {exc}") from exc
    return model.to(device).eval(), training


def _image_brightness(image) -> float:
    """Mean luminance (0-255) of a small grayscale thumbnail: a cheap lighting proxy."""
    from PIL import ImageStat

    return ImageStat.Stat(image.convert("L").resize((64, 64))).mean[0]


class _EvaluationImages:
    """Map-style dataset that reports unreadable images instead of crashing the run."""

    def __init__(self, samples: Sequence[Sample], root: Path, transform):
        self.samples = samples
        self.root = root
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        from PIL import Image

        try:
            with Image.open(self.root / self.samples[index].local_path) as image:
                image = image.convert("RGB")
                brightness = _image_brightness(image)
                tensor = self.transform(image)
            return index, tensor, brightness, None
        except Exception as exc:  # a corrupt or missing file must not abort the run
            return index, None, None, f"{type(exc).__name__}: {exc}"


def _collate(batch):
    import torch

    good = [item for item in batch if item[1] is not None]
    images = torch.stack([item[1] for item in good]) if good else None
    return ([item[0] for item in good], images, [item[2] for item in good],
            [(item[0], item[3]) for item in batch if item[1] is None])


def run_classifier(samples: Sequence[Sample], model, device, *, batch_size: int,
                   num_workers: int, seed: int, root: Path = ROOT,
                   progress: Callable[[int, int], None] | None = None):
    """Classify every sample; return (prediction rows, failure rows).

    ``latency_ms`` is the batch forward-pass time divided by the batch size (amortized
    GPU/CPU model time per image, excluding image decoding). Images that cannot be read and
    batches whose forward pass fails are recorded as failures, never dropped.
    """
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    from wildquest.classifier.dataset import image_transforms

    torch.manual_seed(seed)
    dataset = _EvaluationImages(samples, Path(root), image_transforms("val"))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        collate_fn=_collate, pin_memory=device.type == "cuda")
    rows, failures, done = [], [], 0
    with torch.inference_mode():
        for indices, images, brightness, unreadable in loader:
            for index, message in unreadable:
                failures.append(failure_row(samples[index], "input", message))
            if images is not None:
                labels = torch.tensor([samples[i].true_class_id for i in indices], device=device)
                try:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    started = perf_counter()
                    logits = model(images.to(device, non_blocking=True)).float()
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    latency = (perf_counter() - started) * 1000 / len(indices)
                    if logits.shape != (len(indices), CLASS_COUNT) or not torch.isfinite(logits).all():
                        raise RuntimeError("model returned invalid logits")
                    probabilities = logits.softmax(dim=1).cpu().tolist()
                    losses = F.cross_entropy(logits, labels, reduction="none").cpu().tolist()
                except Exception as exc:
                    failures.extend(failure_row(samples[i], "classifier", exc) for i in indices)
                else:
                    for i, probs, loss, light in zip(indices, probabilities, losses, brightness):
                        try:
                            rows.append(prediction_row(samples[i], probs, cross_entropy=loss,
                                                       latency_ms=latency, mean_brightness=light))
                        except FinalEvaluationError as exc:
                            failures.append(failure_row(samples[i], "validation", exc))
            done += len(indices) + len(unreadable)
            if progress:
                progress(done, len(samples))
    order = {s.sample_id: k for k, s in enumerate(samples)}
    rows.sort(key=lambda r: order[r["sample_id"]])
    failures.sort(key=lambda r: order[r["sample_id"]])
    if len(rows) + len(failures) != len(samples):
        raise FinalEvaluationError("Every attempted sample must be either predicted or failed")
    return rows, failures


def preprocessing_description() -> dict:
    """The exact validation-time transform used for evaluation (shared with training)."""
    try:
        from wildquest.classifier.dataset import image_transforms
        transform = str(image_transforms("val"))
    except ImportError:
        transform = "unavailable (torchvision not installed)"
    return {"source": "wildquest.classifier.dataset.image_transforms('val')",
            "weights": "EfficientNet_B0_Weights.IMAGENET1K_V1.transforms()",
            "transform": transform}


# --------------------------------------------------------------------------------------
# Optional CV pipeline evaluation (detector + crop classifier)
# --------------------------------------------------------------------------------------

PIPELINE_FIELDS = (
    "sample_id", "split", "local_path", "status", "true_class_id", "pred_class_id",
    "confidence", "latency_ms", "outcome", "detections", "classified_detections",
    "primary_detection_index", "detector_confidence", "top3_class_ids", "top3_correct",
    "photo_id", "observer_id", "license", "image_width", "image_height",
)
PIPELINE_OUTCOMES = ("recognized", "misidentified", "no_detection", "input_error",
                     "detector_error", "crop_or_classifier_error")


def select_primary_detection(predictions: Sequence) -> int | None:
    """Deterministic primary animal: highest detector confidence, then the larger box,
    then the earlier detection. Ground-truth labels are never consulted."""
    if not predictions:
        return None

    def key(item):
        index, prediction = item
        x0, y0, x1, y1 = prediction.detection.box
        return (-prediction.detection.confidence, -(x1 - x0) * (y1 - y0), index)

    return min(enumerate(predictions), key=key)[0]


def pipeline_record(sample: Sample, result, latency_ms: float) -> dict:
    """Summarize one PhotoInferenceResult for an image with a single image-level label."""
    errors = list(result.errors)
    crop_errors = [e for e in errors if e.detection_index is not None]
    detections = len(result.predictions) + len({e.detection_index for e in crop_errors})
    record = {
        "sample_id": sample.sample_id, "split": sample.split, "local_path": sample.local_path,
        "true_class_id": sample.true_class_id, "latency_ms": f"{latency_ms:.4f}",
        "detections": detections, "classified_detections": len(result.predictions),
        "pred_class_id": "", "confidence": "", "primary_detection_index": "",
        "detector_confidence": "", "top3_class_ids": "", "top3_correct": "",
        "photo_id": sample.photo_id, "observer_id": sample.observer_id,
        "license": sample.license, "image_width": sample.image_width,
        "image_height": sample.image_height,
    }
    primary = select_primary_detection(result.predictions)
    if primary is None:
        if result.status == "no_detection":
            outcome = "no_detection"
        elif errors and errors[0].stage == "input":
            outcome = "input_error"
        elif errors and errors[0].stage == "detector" and errors[0].detection_index is None:
            outcome = "detector_error"
        else:
            outcome = "crop_or_classifier_error"
        record.update(status="failed", outcome=outcome)
        return record
    chosen = result.predictions[primary]
    top3 = [item.class_id for item in chosen.classification.top3]
    pred_id = chosen.classification.primary.class_id
    record.update(
        status="ok", outcome="recognized" if pred_id == sample.true_class_id else "misidentified",
        pred_class_id=pred_id, confidence=format(chosen.classification.primary.confidence, ".9g"),
        primary_detection_index=primary, detector_confidence=format(chosen.detection.confidence, ".6g"),
        top3_class_ids=" ".join(map(str, top3)), top3_correct=int(sample.true_class_id in top3))
    return record


def run_pipeline(samples: Sequence[Sample], pipeline, *, root: Path = ROOT,
                 clock: Callable[[], float] = perf_counter,
                 progress: Callable[[int, int], None] | None = None) -> list[dict]:
    """Run an InferencePipeline-like object on every sample; one record per image."""
    records = []
    for done, sample in enumerate(samples, start=1):
        started = clock()
        result = pipeline.predict(root / sample.local_path)
        records.append(pipeline_record(sample, result, (clock() - started) * 1000))
        if progress:
            progress(done, len(samples))
    return records


def build_megadetector(settings: PipelineSettings):
    """Initialize SPARROW-Engine MegaDetector like Code/scripts/predict_image.py does."""
    from wildquest.detection.megadetector import MegaDetector, read_model_bundle

    if not settings.detector_bundle:
        raise FinalEvaluationError("pipeline.detector_bundle must point to the MegaDetector bundle")
    bundle = Path(settings.detector_bundle).resolve()
    manifest, _, onnx_file = read_model_bundle(bundle)
    import sparrow_engine

    sparrow_engine.init(device=settings.detector_device, model_dir=str(bundle.parent))
    if sparrow_engine.active_device() != settings.detector_device:
        raise FinalEvaluationError("SPARROW-Engine is not running on the requested detector device")
    detector = MegaDetector(confidence_threshold=settings.detector_threshold)
    info = {"model_bundle": str(bundle), "bundle_manifest_sha256": sha256_file(manifest),
            "onnx_sha256": sha256_file(onnx_file), **asdict(settings)}
    return detector, info


# --------------------------------------------------------------------------------------
# Reproducibility metadata
# --------------------------------------------------------------------------------------

def _git(*args) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                              check=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def environment_info(device=None) -> dict:
    packages = {}
    for name in ("torch", "torchvision", "Pillow", "numpy", "matplotlib", "pandas",
                 "sparrow-engine", "onnxruntime"):
        try:
            packages[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            packages[name] = None
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(), "packages": packages,
            "device": None if device is None else str(device)}
    if device is not None and getattr(device, "type", None) == "cuda":
        import torch
        info["gpu"] = torch.cuda.get_device_name(device)
        info["cuda"] = torch.version.cuda
    return info


def build_metadata(*, authorization: SplitAuthorization, config: FinalEvaluationConfig,
                   mode: str, counts: dict, command: Sequence[str] | None = None,
                   checkpoint_path=None, checkpoint_sha256: str | None = None,
                   training_metadata: dict | None = None, manifest_path=None,
                   manifest_sha256: str | None = None, mapping: dict | None = None,
                   device=None, detector: dict | None = None,
                   predictions_source: str | None = None,
                   now: datetime | None = None) -> dict:
    """Machine-readable record of everything needed to reproduce one evaluation."""
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "schema_version": 1,
        "evaluation_date_utc": (now or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
        "run_id": authorization.run_id,
        "split": authorization.split,
        "split_label": SPLIT_LABELS[authorization.split],
        "held_out": authorization.held_out,
        "held_out_confirmed": authorization.confirmed,
        "mode": mode,
        "command": shlex.join(command if command is not None else sys.argv),
        "git": {"commit": _git("rev-parse", "HEAD"),
                "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
                "dirty": None if status is None else bool(status)},
        "classifier": {
            "architecture": "EfficientNet-B0 (torchvision efficientnet_b0, 25-class linear head)",
            "checkpoint": None if checkpoint_path is None else str(checkpoint_path),
            "checkpoint_sha256": checkpoint_sha256,
            "training_metadata": training_metadata,
        },
        "dataset": {
            "manifest": None if manifest_path is None else str(manifest_path),
            "manifest_sha256": manifest_sha256,
            "class_mapping": mapping,
            "class_mapping_sha256": None if mapping is None else hashlib.sha256(
                json.dumps(mapping, sort_keys=True).encode()).hexdigest(),
        },
        "predictions_source": predictions_source,
        "preprocessing": preprocessing_description() if mode == "classifier" else None,
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "seed": config.seed,
        "review_threshold": config.review_threshold,
        "high_confidence_cutoff": config.high_confidence,
        "detector": detector,
        "environment": environment_info(device),
        "counts": counts,
        "evaluation_config": config.to_dict(),
    }


def write_json(path, payload) -> None:
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, indent=2, allow_nan=False, default=str) + "\n")


def as_jsonable(value: Any):
    """Replace NaN/inf with None so json.dumps(allow_nan=False) succeeds."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: as_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [as_jsonable(v) for v in value]
    return value


# --------------------------------------------------------------------------------------
# Synthetic fixtures (development and tests only)
# --------------------------------------------------------------------------------------

def synthetic_predictions(per_class: int = 20, accuracy: float = 0.8, seed: int = 0,
                          failures: int = 2, split: str = SYNTHETIC_SPLIT):
    """Deterministic fake predictions with realistic structure: errors favor a look-alike
    neighbour class, and correct predictions are usually more confident than wrong ones.

    Returns (prediction rows, failure rows). Never touches the manifest or any image.
    """
    import random

    rng = random.Random(seed)
    rows, failed = [], []
    for k in range(per_class * CLASS_COUNT):
        true_id = k % CLASS_COUNT
        sample = Sample(sample_id=f"{split}-{k:05d}", split=split,
                        local_path=f"synthetic/{true_id:02d}/{k:05d}.jpg", true_class_id=true_id,
                        photo_id=str(900000 + k), observer_id=str(rng.randrange(1000, 9999)),
                        license=rng.choice(("CC-BY", "CC0")),
                        image_width=str(rng.choice((480, 640, 768, 1024))),
                        image_height=str(rng.choice((480, 683, 768, 1024))))
        if k < failures:
            failed.append(failure_row(sample, "input", "OSError: synthetic unreadable image"))
            continue
        correct = rng.random() < accuracy
        pred = true_id if correct else ((true_id + 1) % CLASS_COUNT if rng.random() < 0.6
                                        else rng.choice([c for c in range(CLASS_COUNT) if c != true_id]))
        raw = [rng.random() * 0.05 for _ in range(CLASS_COUNT)]
        raw[pred] += rng.uniform(1.5, 12.0) if correct else rng.uniform(0.3, 4.0)
        raw[true_id] += 0.0 if correct else rng.uniform(0.0, 0.25)
        total = math.fsum(raw)
        probs = [v / total for v in raw]
        probs[pred] = max(probs[pred], max(probs))  # keep the intended class on top
        total = math.fsum(probs)
        probs = [v / total for v in probs]
        rows.append(prediction_row(sample, probs,
                                   cross_entropy=-math.log(max(probs[true_id], 1e-12)),
                                   latency_ms=rng.uniform(3.0, 9.0),
                                   mean_brightness=rng.uniform(30, 220)))
    return rows, failed
