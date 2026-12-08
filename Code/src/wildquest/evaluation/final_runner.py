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
import io
import json
import math
import os
import platform
import re
import shlex
import stat
import subprocess
import sys
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Iterable, Sequence

from .predictions import PROBABILITY_SUM_TOLERANCE, load_species

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CONFIG_PATH = ROOT / "Code/configs/final_evaluation.json"
CANONICAL_MANIFEST = ROOT / "Code/configs/dataset_manifest.csv"
CLASS_COUNT = 25
FORMAL_COUNTS = {"test": 2500, "dmv_test": 1250}
PROTOCOL_VERSION = 2
V2_MODES = {"v2_standalone": "full_image", "v2_adaptive": "adaptive"}
ARCHITECTURE = "torchvision EfficientNet-B0, 25-class linear head"
PRIMARY_POLICY = ("Highest detector confidence among successfully classified detections, "
                  "then largest crop box area, then earliest detector output")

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
    "image_width", "image_height", "mean_brightness", "observation_uuid", "photo_url",
    "source_snapshot", *PROB_COLUMNS,
)
FAILURE_FIELDS = ("sample_id", "split", "local_path", "status", "true_class_id",
                  "error_stage", "error_type", "error_message")
ERROR_STAGES = frozenset(("input", "classifier", "validation", "detector", "crop", "pipeline"))
# Probabilities are written with 9 significant digits: an exact round trip for float32
# softmax output, so the written vector keeps its argmax and sums to 1 within 1e-6.
PROB_FORMAT = ".9g"
NLL_FLOOR = 1e-12


class HeldOutAccessError(PermissionError):
    """Raised when a held-out split is requested without the required safeguards."""


class FinalEvaluationError(ValueError):
    """Invalid configuration, inputs, or prediction records."""


class ImageIntegrityError(FinalEvaluationError):
    """A selected image cannot be opened safely or fails its expected checksum."""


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
    mode: str = "classifier"
    frozen_protocol: dict | None = None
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

        if self.run_id is not None and (not isinstance(self.run_id, str)
                                        or not RUN_ID_PATTERN.fullmatch(self.run_id)):
            fail("run_id", "use 1-64 letters, digits, '.', '_' or '-'")
        if not isinstance(self.final_model_selected, bool):
            fail("final_model_selected", "must be true or false")
        if self.checkpoint_sha256 is not None and not valid_sha256(self.checkpoint_sha256):
            fail("checkpoint_sha256", "must be 64 lowercase hexadecimal characters")
        if self.mode not in ("classifier", "pipeline", *V2_MODES):
            fail("mode", "use classifier, pipeline, v2_standalone or v2_adaptive")
        if self.frozen_protocol is not None:
            validate_protocol(self.frozen_protocol)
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
        if (type(self.pipeline.detector_threshold) not in (int, float)
                or not 0 <= self.pipeline.detector_threshold <= 1):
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
        pipeline = data.pop("pipeline", {})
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
FROZEN_FIELDS = frozenset(f.name for f in fields(FinalEvaluationConfig)) - {"output_root"}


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
    protocol_verified: bool = False
    report_only: bool = False

    def __post_init__(self):
        if self._token is not _AUTHORIZATION_TOKEN:
            raise HeldOutAccessError("SplitAuthorization can only be created by authorize_split()")


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def valid_sha256(value) -> bool:
    return isinstance(value, str) and SHA256_PATTERN.fullmatch(value) is not None


def json_sha256(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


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
    Imported held-out records require confirmation, and authorize no image access.
    Dataset images also require verification of the effective protocol before access.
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
                                  _AUTHORIZATION_TOKEN, protocol_verified=not report_only,
                                  report_only=report_only)

    if confirmation != split:
        raise HeldOutAccessError(
            f"Refusing to evaluate held-out split {split!r}. Formal runs require "
            f"'--confirm-held-out {split}' after the model and evaluation config are frozen. "
            "Use --split val for development.")
    if report_only:
        return SplitAuthorization(split, True, config.run_id or default_run_id(), True,
                                  _AUTHORIZATION_TOKEN, report_only=True)

    problems = []
    overridden = sorted(set(cli_overrides) & set(FROZEN_FIELDS))
    if overridden:
        problems.append("command-line overrides of frozen settings are not allowed: "
                        + ", ".join(overridden))
    if config.final_model_selected is not True:
        problems.append("final_model_selected must be true in the frozen config")
    if not config.run_id:
        problems.append("run_id must be set in the frozen config")
    if config.mode in V2_MODES and config.run_id and len(config.run_id + "-" + split) > 64:
        problems.append("run_id with split suffix must be at most 64 characters")
    if not config.checkpoint_sha256:
        problems.append("checkpoint_sha256 must be recorded in the frozen config")
    elif checkpoint_sha256 != config.checkpoint_sha256:
        problems.append(f"checkpoint SHA-256 {checkpoint_sha256} does not match the frozen "
                        f"config ({config.checkpoint_sha256})")
    if config.frozen_protocol is None:
        problems.append("frozen_protocol must be recorded in the frozen config")
    if config.device in ("auto", "cuda"):
        problems.append("device must be explicit (cpu or cuda:N)")
    if problems:
        raise HeldOutAccessError(f"Held-out split {split!r} refused: " + "; ".join(problems))
    run_id = f"{config.run_id}-{split}" if config.mode in V2_MODES else config.run_id
    return SplitAuthorization(split, True, run_id, True, _AUTHORIZATION_TOKEN)


def verify_frozen_protocol(authorization, config, actual) -> SplitAuthorization:
    if authorization.report_only:
        raise HeldOutAccessError("Report-only authorization does not permit image access")
    validate_protocol(actual)
    if not authorization.held_out:
        return authorization
    frozen = config.frozen_protocol or {}
    changed = sorted(key for key in actual.keys() | frozen.keys()
                     if actual.get(key) != frozen.get(key))
    if changed:
        raise HeldOutAccessError(f"Effective settings differ from frozen_protocol: {', '.join(changed)}")
    return replace(authorization, protocol_verified=True)


def checked_output_path(path, *, root=ROOT) -> Path:
    """Keep CLI output destinations inside the repository's ignored outputs tree."""
    allowed = root.resolve() / "outputs"
    path = Path(path).absolute()
    resolved = path.resolve()
    if not resolved.is_relative_to(allowed) or path != resolved:
        raise FinalEvaluationError(f"Output path must be inside {allowed} without aliases: {path}")
    return resolved


def create_run_directory(output_root, run_id: str, split: str) -> Path:
    """Create ``<output_root>/<run_id>/<split>``; refuse to reuse an existing directory."""
    if not RUN_ID_PATTERN.fullmatch(run_id) or split not in SPLIT_LABELS:
        raise FinalEvaluationError(f"Invalid run_id {run_id!r}")
    run_dir = Path(output_root) / run_id / split
    if run_dir.parent.is_symlink():
        raise FinalEvaluationError(f"Run parent directory is a symbolic link: {run_dir.parent}")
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
    file_sha256: str = ""
    scientific_name: str = ""
    observation_uuid: str = ""
    photo_url: str = ""
    source_snapshot: str = ""
    group: str = ""


def load_class_mapping(path) -> dict:
    mapping = json.loads(Path(path).read_text(encoding="utf-8"))
    labels = mapping.get("id_to_label") if isinstance(mapping, dict) else None
    if not isinstance(labels, dict) or set(labels) != {str(i) for i in range(CLASS_COUNT)}:
        raise FinalEvaluationError(f"{path} must define class IDs 0 through {CLASS_COUNT - 1}")
    names = tuple(labels[str(i)] for i in range(CLASS_COUNT))
    reverse = mapping.get("label_to_id")
    if (names != load_species() or len(set(names)) != CLASS_COUNT
            or set(mapping) != {"id_to_label", "label_to_id"} or not isinstance(reverse, dict)
            or any(type(i) is not int for i in reverse.values())
            or reverse != {name: i for i, name in enumerate(names)}):
        raise FinalEvaluationError(f"{path} differs from the frozen repository class mapping")
    return mapping


def read_verified_manifest(manifest_path) -> tuple[bytes, str]:
    """Verify and return the same bytes that will be used to select the population."""
    manifest_path = Path(manifest_path)
    record = manifest_path.with_suffix(".sha256")
    if not record.is_file():
        raise FinalEvaluationError(f"Missing manifest checksum record: {record}")
    checksum = re.fullmatch(r"([0-9a-f]{64}) [ *]([^\r\n]+)\n?",
                            record.read_text(encoding="utf-8"))
    if checksum is None or checksum[2] != manifest_path.name:
        raise FinalEvaluationError(f"Malformed manifest checksum record: {record}")
    contents = manifest_path.read_bytes()
    actual = hashlib.sha256(contents).hexdigest()
    if checksum[1] != actual:
        raise FinalEvaluationError(
            f"{manifest_path} SHA-256 {actual} differs from the frozen record {checksum[1]}")
    return contents, actual


def verify_manifest(manifest_path) -> str:
    return read_verified_manifest(manifest_path)[1]


def _expected_image_path(split, class_id, photo_id, extension) -> str:
    if (not re.fullmatch(r"[0-9]+", photo_id or "") or extension not in {"jpeg", "jpg", "png"}
            or class_id not in range(CLASS_COUNT) or split not in MANIFEST_SPLITS):
        raise FinalEvaluationError(f"Invalid photo ID, extension, class or split for {photo_id!r}")
    return f"data/raw/images/{split}/{class_id:02d}/{photo_id}.{extension}"


def _manifest_samples(contents: bytes, split: str) -> list[Sample]:
    species = load_species()
    samples, seen = [], set()
    reader = csv.DictReader(io.StringIO(contents.decode("utf-8"), newline=""))
    required = {"class_id", "split", "photo_id", "scientific_name", "local_path",
                "file_sha256", "extension"}
    class_ids = {str(i) for i in range(CLASS_COUNT)}
    missing = required - set(reader.fieldnames or ())
    if missing:
        raise FinalEvaluationError(f"Manifest lacks columns: {', '.join(sorted(missing))}")
    for row in reader:
        if row["split"] != split:
            continue
        sample_id, path = row["photo_id"], row["local_path"]
        if sample_id in seen:
            raise FinalEvaluationError(f"Duplicate photo_id {sample_id} in split {split}")
        if row["class_id"] not in class_ids:
            raise FinalEvaluationError(f"Invalid class ID for photo {sample_id}")
        class_id = int(row["class_id"])
        if row["scientific_name"] != species[class_id]:
            raise FinalEvaluationError(f"Manifest/class mapping mismatch for photo {sample_id}")
        if path != _expected_image_path(split, class_id, sample_id, row["extension"]):
            raise FinalEvaluationError(f"Unsafe or unexpected image path for photo {sample_id}: {path}")
        if not valid_sha256(row["file_sha256"]):
            raise FinalEvaluationError(f"Invalid image checksum for photo {sample_id}")
        seen.add(sample_id)
        samples.append(Sample(
            sample_id=sample_id, split=split, local_path=path, true_class_id=class_id,
            photo_id=sample_id, observer_id=row.get("observer_id", ""), license=row.get("license", ""),
            image_width=row.get("downloaded_width", ""), image_height=row.get("downloaded_height", ""),
            file_sha256=row["file_sha256"], scientific_name=species[class_id],
            observation_uuid=row.get("observation_uuid", ""), photo_url=row.get("photo_url", ""),
            source_snapshot=row.get("source_snapshot", ""), group=row.get("group", "")))
    if not samples:
        raise FinalEvaluationError(f"No {split} rows in manifest")
    return samples


def validate_formal_population(split, samples, canonical):
    expected = Counter(s.true_class_id for s in canonical)
    actual = Counter(s.true_class_id for s in samples)
    if (len(canonical) != FORMAL_COUNTS[split] or expected.keys() != set(range(CLASS_COUNT))
            or actual != expected or set(samples) != set(canonical)):
        raise FinalEvaluationError(
            f"{split} requires the complete canonical population of {FORMAL_COUNTS[split]} "
            f"photos across 25 classes; got {len(samples)} with class support {dict(sorted(actual.items()))}")


def canonical_population(split):
    contents, digest = read_verified_manifest(CANONICAL_MANIFEST)
    samples = _manifest_samples(contents, split)
    validate_formal_population(split, samples, samples)
    return samples, digest


def load_split_samples(manifest_path, split: str, authorization: SplitAuthorization,
                       limit: int | None = None, *, verified_manifest=None) -> list[Sample]:
    """Read exactly one split's rows from the frozen manifest.

    Held-out rows are returned only with a matching authorization. Rows of other splits are
    never returned, so validation, general test, and DMV test records cannot be mixed.
    """
    if not isinstance(authorization, SplitAuthorization) or authorization.split != split:
        raise HeldOutAccessError(f"No authorization for split {split!r}")
    if authorization.report_only:
        raise HeldOutAccessError("Report-only authorization does not permit dataset selection")
    if split not in MANIFEST_SPLITS:
        raise FinalEvaluationError(f"Split {split!r} is not a manifest split")
    if split in HELD_OUT_SPLITS and (not authorization.held_out or not authorization.confirmed):
        raise HeldOutAccessError(f"Held-out split {split!r} needs a confirmed authorization")
    if limit is not None and (authorization.held_out or limit < 1):
        raise FinalEvaluationError("--limit is only for development runs and must be >= 1")

    contents, digest = verified_manifest or read_verified_manifest(manifest_path)
    samples = _manifest_samples(contents, split)
    if authorization.held_out:
        canonical, canonical_digest = canonical_population(split)
        if digest != canonical_digest:
            raise FinalEvaluationError("Formal evaluation requires the canonical frozen manifest hash")
        validate_formal_population(split, samples, canonical)
    return samples[:limit]


def verified_image_bytes(root, sample: Sample, authorization: SplitAuthorization) -> bytes:
    """Traverse the exact expected path using directory descriptors, then verify the bytes."""
    if (not isinstance(authorization, SplitAuthorization) or authorization.split != sample.split
            or not authorization.protocol_verified):
        raise HeldOutAccessError(f"Image access is not authorized for split {sample.split!r}")
    path = Path(sample.local_path)
    expected = _expected_image_path(sample.split, sample.true_class_id, sample.sample_id,
                                    path.suffix.removeprefix("."))
    if sample.local_path != expected or not valid_sha256(sample.file_sha256):
        raise ImageIntegrityError(f"Unsafe or unexpected image path or checksum: {sample.local_path}")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        fd = os.open(root, flags)
        try:
            for part in path.parts[:-1]:
                child = os.open(part, flags, dir_fd=fd)
                os.close(fd)
                fd = child
            image_fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
            with os.fdopen(image_fd, "rb") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise ImageIntegrityError(f"Expected regular image file: {path}")
                contents = stream.read()
        finally:
            os.close(fd)
    except OSError as exc:
        raise ImageIntegrityError(f"Cannot safely open {path} (check path and symlinks): {exc}") from exc
    actual = hashlib.sha256(contents).hexdigest()
    if actual != sample.file_sha256:
        raise ImageIntegrityError(f"Image checksum mismatch for {path}: expected {sample.file_sha256}, got {actual}")
    return contents


def verify_images(samples, root, authorization) -> dict:
    errors = []
    for sample in samples:
        try:
            verified_image_bytes(root, sample, authorization)
        except ImageIntegrityError as exc:
            errors.append(failure_row(sample, "integrity", exc))
    return {"selected": len(samples), "verified": len(samples) - len(errors),
            "status": "failed" if errors else "verified", "failures": errors}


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
    if "preprocessing" in checkpoint:
        from wildquest.classifier.dataset import LEGACY_PREPROCESSING

        if checkpoint["preprocessing"] != LEGACY_PREPROCESSING:
            raise FinalEvaluationError("The current final evaluation protocol requires ImageNet center-crop preprocessing")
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
                   mean_brightness: float | None = None, primary_class_id: int | None = None) -> dict:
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
    if abs(math.fsum(probs) - 1) > float(PROBABILITY_SUM_TOLERANCE):
        raise FinalEvaluationError(f"{sample.sample_id}: probabilities sum to {math.fsum(probs):.6f}")
    written = [format(p, PROB_FORMAT) for p in probs] if primary_class_id is None else list(map(repr, probs))
    values = [float(p) for p in written]
    pred_id = max(range(CLASS_COUNT), key=lambda i: (values[i], -i))
    if primary_class_id is not None:
        if primary_class_id not in range(CLASS_COUNT) or values[primary_class_id] != values[pred_id]:
            raise FinalEvaluationError("Exported production primary must have a maximum probability")
        pred_id = primary_class_id
    row = {
        "sample_id": sample.sample_id,
        "split": sample.split,
        "local_path": sample.local_path,
        "status": "ok",
        "true_class_id": sample.true_class_id,
        "pred_class_id": pred_id,
        "confidence": written[pred_id],
        "cross_entropy": "" if cross_entropy is None else format(_finite(cross_entropy, "loss"), ".9g"),
        "latency_ms": ("" if latency_ms is None else
                       format(_finite(latency_ms, "latency"), ".4f" if primary_class_id is None else "")),
        "photo_id": sample.photo_id,
        "observer_id": sample.observer_id,
        "license": sample.license,
        "image_width": sample.image_width,
        "image_height": sample.image_height,
        "observation_uuid": sample.observation_uuid,
        "photo_url": sample.photo_url,
        "source_snapshot": sample.source_snapshot,
        "mean_brightness": "" if mean_brightness is None else f"{mean_brightness:.2f}",
    }
    row.update(zip(PROB_COLUMNS, written))
    return row


def failure_row(sample: Sample, stage: str, error: BaseException | str) -> dict:
    error_type = type(error).__name__ if isinstance(error, BaseException) else "Error"
    return {
        "sample_id": sample.sample_id, "split": sample.split, "local_path": sample.local_path,
        "status": "failed", "true_class_id": sample.true_class_id, "error_stage": stage,
        "error_type": error_type, "error_message": str(error) or error_type,
    }


def write_prediction_files(run_dir, rows: list[dict], failures: list[dict], split: str,
                           columns=PREDICTION_FIELDS) -> tuple[Path, Path]:
    """Write predictions.csv and failed_samples.csv after checking IDs and splits."""
    ids = Counter(r["sample_id"] for r in [*rows, *failures])
    duplicates = sorted(i for i, count in ids.items() if count > 1)
    if duplicates:
        raise FinalEvaluationError(f"Duplicate sample IDs: {', '.join(duplicates[:5])}")
    mixed = {r["split"] for r in rows} | {f["split"] for f in failures}
    if mixed - {split}:
        raise FinalEvaluationError(f"Records from other splits found: {sorted(mixed - {split})}")
    run_dir = Path(run_dir)
    with prediction_output(run_dir, columns) as append:
        append(rows, failures)
    return run_dir / "predictions.csv", run_dir / "failed_samples.csv"


@contextmanager
def prediction_output(run_dir, columns=PREDICTION_FIELDS, *, include_pipeline=False):
    """Persist outcomes batch by batch so an interruption leaves readable CSVs."""
    headers = {"failed_samples.csv": FAILURE_FIELDS, "predictions.csv": columns}
    if include_pipeline:
        headers["pipeline_outcomes.csv"] = columns
    with ExitStack() as stack:
        outputs = []
        for name, header in headers.items():
            stream = stack.enter_context((run_dir / name).open("x", newline="", encoding="utf-8"))
            writer = csv.DictWriter(stream, fieldnames=header)
            writer.writeheader()
            outputs.append((stream, writer))

        def append(rows, failures, pipeline_rows=()):
            for (stream, writer), records in zip(outputs, (failures, rows, pipeline_rows)):
                writer.writerows(records)
                stream.flush()

        yield append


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
    if device.type == "cuda":
        index = torch.cuda.current_device() if device.index is None else device.index
        if not 0 <= index < torch.cuda.device_count():
            raise FinalEvaluationError(f"CUDA device index is unavailable: {name}")
        device = torch.device("cuda", index)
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

    def __init__(self, samples: Sequence[Sample], root: Path, transform, authorization):
        self.samples = samples
        self.root = root
        self.transform = transform
        self.authorization = authorization

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        from PIL import Image

        sample = self.samples[index]
        source = (self.root / sample.local_path if self.authorization is None else
                  io.BytesIO(verified_image_bytes(self.root, sample, self.authorization)))
        try:
            with Image.open(source) as image:
                image = image.convert("RGB")
                brightness = _image_brightness(image)
                tensor = self.transform(image)
            return index, tensor, brightness, None
        except Exception as exc:  # a corrupt or missing file must not abort the run
            error_type = type(exc).__name__
            return index, None, None, (error_type, str(exc) or error_type)


def _collate(batch):
    import torch

    good = [item for item in batch if item[1] is not None]
    images = torch.stack([item[1] for item in good]) if good else None
    return ([item[0] for item in good], images, [item[2] for item in good],
            [(item[0], item[3]) for item in batch if item[1] is None])


def _require_dataset_authorization(root, samples, authorization):
    if authorization is None and (Path(root).resolve() == ROOT or
                                  any(s.split in HELD_OUT_SPLITS or s.file_sha256 for s in samples)):
        raise HeldOutAccessError("Dataset inference requires split authorization")


def run_classifier(samples: Sequence[Sample], model, device, *, batch_size: int,
                   num_workers: int, seed: int, root: Path = ROOT,
                   authorization: SplitAuthorization | None = None,
                   progress: Callable[[int, int], None] | None = None, on_batch=None):
    """Classify every sample; return (prediction rows, failure rows).

    ``latency_ms`` is the batch forward-pass time divided by the batch size (amortized
    GPU/CPU model time per image, excluding image decoding). Images that cannot be read and
    batches whose forward pass fails are recorded as failures, never dropped.
    """
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    from wildquest.classifier.dataset import image_transforms

    _require_dataset_authorization(root, samples, authorization)
    torch.manual_seed(seed)
    dataset = _EvaluationImages(samples, Path(root), image_transforms("val"), authorization)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        collate_fn=_collate, pin_memory=device.type == "cuda")
    rows, failures, done = [], [], 0
    with torch.inference_mode():
        for indices, images, brightness, unreadable in loader:
            start_rows, start_failures = len(rows), len(failures)
            for index, (error_type, message) in unreadable:
                failures.append({**failure_row(samples[index], "input", message),
                                 "error_type": error_type})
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
            if on_batch:
                on_batch(rows[start_rows:], failures[start_failures:])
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
        transform = image_transforms("val")
    except ImportError:
        return {"unavailable": "torchvision not installed"}
    return {"source": "wildquest.classifier.dataset.image_transforms('val')",
            "weights": "EfficientNet_B0_Weights.IMAGENET1K_V1.transforms()",
            "resize_size": list(transform.resize_size), "crop_size": list(transform.crop_size),
            "interpolation": transform.interpolation.value, "antialias": transform.antialias,
            "mean": list(transform.mean), "std": list(transform.std)}


# --------------------------------------------------------------------------------------
# Optional CV pipeline evaluation (detector + crop classifier)
# --------------------------------------------------------------------------------------

PIPELINE_FIELDS = (
    "sample_id", "split", "local_path", "status", "true_class_id", "pred_class_id",
    "confidence", "latency_ms", "outcome", "detections", "classified_detections",
    "primary_detection_index", "primary_classified_index", "detector_confidence",
    "top3_class_ids", "top3_probabilities", "top3_correct", "stage_errors",
    "error_stage", "error_type", "error_message",
    "photo_id", "observer_id", "license", "image_width", "image_height",
    "observation_uuid", "photo_url", "source_snapshot",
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
    failed_indices = {e.detection_index for e in errors if e.detection_index is not None}
    classified = len(result.predictions)
    detected = classified + len({e.detection_index for e in errors
                                 if e.detection_index is not None and e.stage in {"crop", "classifier"}})
    details = [{"stage": e.stage, "error_type": getattr(e, "error_type", "Error"),
                "message": getattr(e, "message", "") or e.stage,
                "detection_index": e.detection_index} for e in errors]
    record = {
        "sample_id": sample.sample_id, "split": sample.split, "local_path": sample.local_path,
        "true_class_id": sample.true_class_id, "latency_ms": f"{latency_ms:.4f}",
        "detections": detected, "classified_detections": classified,
        "pred_class_id": "", "confidence": "", "primary_detection_index": "",
        "primary_classified_index": "", "detector_confidence": "", "top3_class_ids": "",
        "top3_probabilities": "", "top3_correct": "", "stage_errors": json.dumps(details),
        "error_stage": "", "error_type": "", "error_message": "",
        "photo_id": sample.photo_id, "observer_id": sample.observer_id,
        "license": sample.license, "image_width": sample.image_width,
        "image_height": sample.image_height,
        "observation_uuid": sample.observation_uuid, "photo_url": sample.photo_url,
        "source_snapshot": sample.source_snapshot,
    }
    primary = select_primary_detection(result.predictions)
    if primary is None:
        if result.status == "no_detection":
            record.update(status="no_detection", outcome="no_detection",
                          error_stage="no_detection", error_type="",
                          error_message="Detector returned no qualifying animal detections")
            return record
        elif errors and errors[0].stage == "input":
            outcome = "input_error"
        elif errors and errors[0].stage == "detector" and not detected:
            outcome = "detector_error"
        else:
            outcome = "crop_or_classifier_error"
        first = details[0] if details else {
            "stage": "pipeline", "error_type": "MissingResult", "message": "No crop result or error"}
        record.update(status="failed", outcome=outcome, error_stage=first["stage"],
                      error_type=first["error_type"], error_message=first["message"])
        return record
    chosen = result.predictions[primary]
    original = getattr(chosen, "detection_index", None)
    if original is None:
        from wildquest.inference.pipeline import PhotoInferenceResult

        # The legacy result guarantees one prediction or indexed error for each entry
        # returned by the detector, and successful predictions stay in detector order.
        slots = range(classified + len(failed_indices))
        if type(result) is PhotoInferenceResult and failed_indices.issubset(slots):
            original = [i for i in slots if i not in failed_indices][primary]
    top3 = [item.class_id for item in chosen.classification.top3]
    pred_id = chosen.classification.primary.class_id
    record.update(
        status="ok", outcome="recognized" if pred_id == sample.true_class_id else "misidentified",
        pred_class_id=pred_id, confidence=format(chosen.classification.primary.confidence, ".9g"),
        primary_detection_index="" if original is None else original, primary_classified_index=primary,
        detector_confidence=format(chosen.detection.confidence, ".9g"),
        top3_class_ids=" ".join(map(str, top3)),
        top3_probabilities=" ".join(format(i.confidence, ".9g") for i in chosen.classification.top3),
        top3_correct=int(sample.true_class_id in top3))
    return record


def run_pipeline(samples: Sequence[Sample], pipeline, *, root: Path = ROOT,
                 authorization: SplitAuthorization | None = None,
                 clock: Callable[[], float] = perf_counter,
                 progress: Callable[[int, int], None] | None = None,
                 on_outcome=None) -> list[dict]:
    """Run an InferencePipeline-like object on every sample; one record per image."""
    from PIL import Image

    from wildquest.inference.pipeline import InferenceError, PhotoInferenceResult

    _require_dataset_authorization(root, samples, authorization)
    records = []
    for done, sample in enumerate(samples, start=1):
        if authorization is None:
            started = clock()
            result = pipeline.predict(Path(root) / sample.local_path)
        else:
            contents = verified_image_bytes(root, sample, authorization)
            started = clock()
            try:
                image = Image.open(io.BytesIO(contents))
            except (OSError, ValueError) as exc:
                error = InferenceError("input", type(exc).__name__, str(exc))
                result = PhotoInferenceResult("error", errors=(error,))
            else:
                with image:
                    result = pipeline.predict(image)
        record = pipeline_record(sample, result, (clock() - started) * 1000)
        records.append(record)
        if on_outcome:
            on_outcome(record)
        if progress:
            progress(done, len(samples))
    return records


def inspect_megadetector(settings: PipelineSettings):
    """Read detector artifact identity before initializing inference."""
    from wildquest.detection.megadetector import read_model_bundle

    if not settings.detector_bundle:
        raise FinalEvaluationError("pipeline.detector_bundle must point to the MegaDetector bundle")
    bundle = Path(settings.detector_bundle).resolve()
    manifest, model, onnx_file = read_model_bundle(bundle)
    import tomllib

    labels = tomllib.loads(manifest.read_text(encoding="utf-8")).get("labels", {}).get("file")
    labels_path = (bundle / labels).resolve() if labels else None
    if labels_path and not labels_path.is_relative_to(bundle):
        raise FinalEvaluationError("Detector labels must be inside the model bundle")
    return {"model_bundle": str(bundle), "model_id": model["id"], "version": model.get("version"),
            "license": model.get("license"), "reference": model.get("reference"),
            "bundle_manifest_sha256": sha256_file(manifest), "onnx_sha256": sha256_file(onnx_file),
            "labels_sha256": sha256_file(labels_path) if labels_path else None,
            "detector_threshold": settings.detector_threshold, "detector_device": settings.detector_device,
            "category": "animal", "crop": "clipped oriented XYXY with no padding"}


def build_megadetector(settings: PipelineSettings, info: dict):
    """Initialize the same SPARROW-Engine bundle inspected for the protocol."""
    from wildquest.detection.megadetector import MegaDetector

    import sparrow_engine

    bundle = Path(info["model_bundle"])
    sparrow_engine.init(device=settings.detector_device, model_dir=str(bundle.parent))
    if sparrow_engine.active_device() != settings.detector_device:
        raise FinalEvaluationError("SPARROW-Engine is not running on the requested detector device")
    if inspect_megadetector(settings) != info:
        raise FinalEvaluationError("Detector bundle changed during initialization")
    return MegaDetector(confidence_threshold=settings.detector_threshold)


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
                 "sparrow-engine", "onnxruntime", "onnxruntime-gpu", "opencv-python",
                 "opencv-python-headless", "tensorrt"):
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


PROTOCOL_FIELDS = {
    "version", "mode", "architecture", "checkpoint_sha256", "manifest_sha256",
    "class_mapping_sha256", "preprocessing", "confidence_policy", "primary_detection_policy",
    "detector", "runtime", "bootstrap",
}


def validate_protocol(protocol):
    """Validate the required structure shared by formal authorization and comparison."""
    if isinstance(protocol, dict) and protocol.get("mode") in V2_MODES:
        from .final_v2 import validate_v2_protocol

        validate_v2_protocol(protocol)
        return
    if (not isinstance(protocol, dict) or set(protocol) != PROTOCOL_FIELDS
            or protocol["version"] != PROTOCOL_VERSION or protocol["architecture"] != ARCHITECTURE
            or protocol["mode"] not in ("classifier", "pipeline")):
        raise FinalEvaluationError("Missing or unsupported evaluation protocol fields")
    for key in ("checkpoint_sha256", "manifest_sha256", "class_mapping_sha256"):
        if not valid_sha256(protocol[key]):
            raise FinalEvaluationError(f"Evaluation protocol requires a valid {key}")
    for key, required in {
        "preprocessing": {"source", "weights", "resize_size", "crop_size", "interpolation",
                          "antialias", "mean", "std", "input_orientation"},
        "confidence_policy": {"review_threshold", "high_confidence_cutoff"},
        "runtime": {"device", "batch_size", "num_workers", "seed", "numeric_precision",
                    "float32_matmul_precision", "threads", "interop_threads", "deterministic",
                    "cudnn_benchmark", "cudnn_deterministic", "cudnn_allow_tf32",
                    "cuda_matmul_allow_tf32", "packages", "python", "processor", "cpu_model",
                    "environment_variables"},
        "bootstrap": {"resamples", "seed"},
    }.items():
        if not isinstance(protocol[key], dict) or not required.issubset(protocol[key]):
            raise FinalEvaluationError(f"Missing evaluation protocol {key} fields")
    for key, value in protocol["confidence_policy"].items():
        if value is None and key == "review_threshold":
            continue
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise FinalEvaluationError(f"Invalid evaluation protocol confidence policy: {key}")
    detector = protocol["detector"]
    if protocol["mode"] == "classifier":
        if detector is not None or protocol["primary_detection_policy"] is not None:
            raise FinalEvaluationError("Standalone protocol cannot contain detector settings")
    elif (protocol["primary_detection_policy"] != PRIMARY_POLICY
          or not isinstance(detector, dict)
          or not {"model_id", "version", "detector_device", "detector_threshold", "category",
                  "crop", "bundle_manifest_sha256", "onnx_sha256", "labels_sha256"}.issubset(detector)
          or not detector["model_id"] or not detector["version"]
          or any(not valid_sha256(detector[key]) for key in
                 ("bundle_manifest_sha256", "onnx_sha256", "labels_sha256"))):
        raise FinalEvaluationError("Missing detector identity, hashes, settings or primary selection policy")


def scientific_runtime(config, device, *, batch_size, num_workers):
    import torch

    environment = environment_info(device)
    runtime = {k: v for k, v in environment.items() if k != "platform"}
    cpu_info = Path("/proc/cpuinfo")
    runtime["cpu_model"] = next((line.split(":", 1)[1].strip()
                                 for line in cpu_info.read_text().splitlines()
                                 if line.startswith("model name")), None) if cpu_info.is_file() else None
    runtime.update(
        batch_size=batch_size, num_workers=num_workers,
        seed=config.seed, numeric_precision="PyTorch float32 without autocast",
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
        deterministic=torch.are_deterministic_algorithms_enabled(),
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        environment_variables={k: os.environ.get(k) for k in (
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "CUBLAS_WORKSPACE_CONFIG",
            "NVIDIA_TF32_OVERRIDE", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE")})
    return runtime


def scientific_protocol(config, checkpoint_sha, manifest_sha, mapping_sha, device, detector=None):
    """Snapshot the actual scientific settings, independent of output and artifact paths."""
    pipeline = config.mode == "pipeline"
    preprocessing = preprocessing_description()
    preprocessing["input_orientation"] = ("EXIF orientation before detector and cropping"
                                          if pipeline else "stored pixels converted to RGB")
    runtime = scientific_runtime(config, device, batch_size=1 if pipeline else config.batch_size,
                                 num_workers=0 if pipeline else config.num_workers)
    return {
        "version": PROTOCOL_VERSION, "mode": config.mode, "architecture": ARCHITECTURE,
        "checkpoint_sha256": checkpoint_sha, "manifest_sha256": manifest_sha,
        "class_mapping_sha256": mapping_sha, "preprocessing": preprocessing,
        "confidence_policy": {"review_threshold": config.review_threshold,
                              "high_confidence_cutoff": config.high_confidence},
        "primary_detection_policy": PRIMARY_POLICY if pipeline else None,
        "detector": (None if detector is None else {k: v for k, v in detector.items()
                                                    if k != "model_bundle"}),
        "runtime": runtime, "bootstrap": {"resamples": config.bootstrap_resamples, "seed": config.seed},
    }


def build_metadata(*, authorization: SplitAuthorization, config: FinalEvaluationConfig,
                   mode: str, counts: dict, command: Sequence[str] | None = None,
                   checkpoint_path=None, checkpoint_sha256: str | None = None,
                   training_metadata: dict | None = None, manifest_path=None,
                   manifest_sha256: str | None = None, mapping: dict | None = None,
                   device=None, detector: dict | None = None,
                   predictions_source: str | None = None,
                   protocol: dict | None = None, mapping_sha256: str | None = None,
                   config_file_sha256: str | None = None,
                   now: datetime | None = None) -> dict:
    """Machine-readable record of everything needed to reproduce one evaluation."""
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "schema_version": 2,
        "evaluation_date_utc": (now or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
        "run_id": authorization.run_id,
        "split": authorization.split,
        "split_label": SPLIT_LABELS[authorization.split],
        "held_out": authorization.held_out,
        "held_out_confirmed": authorization.confirmed,
        "image_access_authorized": authorization.protocol_verified,
        "mode": mode,
        "command": shlex.join(command if command is not None else sys.argv),
        "git": {"commit": _git("rev-parse", "HEAD"),
                "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
                "dirty": None if status is None else bool(status)},
        "classifier": {
            "architecture": protocol["architecture"] if protocol else None,
            "checkpoint": None if checkpoint_path is None else str(checkpoint_path),
            "checkpoint_sha256": checkpoint_sha256,
            "training_metadata": training_metadata,
        },
        "dataset": {
            "manifest": None if manifest_path is None else str(manifest_path),
            "manifest_sha256": manifest_sha256,
            "class_mapping": mapping,
            "class_mapping_sha256": mapping_sha256,
        },
        "predictions_source": predictions_source,
        "preprocessing": protocol["preprocessing"] if protocol else None,
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "seed": config.seed,
        "review_threshold": config.review_threshold,
        "high_confidence_cutoff": config.high_confidence,
        "detector": detector,
        "environment": environment_info(device),
        "counts": counts,
        "evaluation_config": config.to_dict(),
        "config_file_sha256": config_file_sha256,
        "evaluation_protocol": protocol,
        "effective_config_sha256": json_sha256({"config": config.to_dict(), "protocol": protocol}),
    }


def write_json(path, payload) -> None:
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, indent=2, allow_nan=False, default=str) + "\n")


def write_run_state(run_dir, status, *, reason=None, outputs=None):
    temp = run_dir / ".run_status.json.tmp"
    write_json(temp, {"status": status, "reason": reason, "outputs": outputs,
                      "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    temp.replace(run_dir / "run_status.json")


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
