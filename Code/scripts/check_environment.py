"""Lightweight environment verification script for WildQuest.

Reports Python version, mandatory and optional package availability, PyTorch/CUDA
and ONNX Runtime status, frozen configuration availability, and optional runtime
artifacts without downloading files, modifying the environment, or accessing
held-out dataset images.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path
from typing import Any

MIN_PYTHON = (3, 11)
PROFILES = ("development", "cpu-ci", "gpu")
DETECTOR_PACKAGES = ("sparrow-engine", "onnxruntime")

MANDATORY_PACKAGES: tuple[tuple[str, str], ...] = (
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("PIL", "Pillow"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("sparrow_engine", "sparrow-engine"),
    ("onnxruntime", "onnxruntime"),
    ("streamlit.testing.v1", "streamlit"),
)

DEFAULT_CHECKPOINT_CANDIDATES: tuple[str, ...] = (
    "outputs/baselines/efficientnet_b0_v1/best.pt",
    "outputs/efficientnet_b0/best.pt",
)
DEFAULT_DETECTOR_BUNDLE = "outputs/detection/models/sparrow-zoo-0.33.0/MDV6-yolov10-e"
DEFAULT_DATA_DIR = "data/raw/images"


def _get_package_status(import_name: str, dist_name: str) -> dict[str, Any]:
    """Check whether a Python package can be imported and resolve its version."""
    try:
        module = importlib.import_module(import_name)
    except Exception as exc:  # noqa: BLE001
        return {
            "import_name": import_name,
            "package": dist_name,
            "available": False,
            "version": None,
            "error": f"{type(exc).__name__}: {exc}",
        }

    version: str | None = None
    distribution = None
    for candidate in (dist_name, f"{dist_name}-gpu"):
        try:
            version = importlib.metadata.version(candidate)
            distribution = candidate
            break
        except importlib.metadata.PackageNotFoundError:
            continue
    if version is None:
        version = getattr(module, "__version__", "unknown")

    return {
        "import_name": import_name,
        "package": dist_name,
        "available": True,
        "version": str(version),
        "distribution": distribution,
        "error": None,
    }


def _inspect_torch() -> dict[str, Any]:
    """Inspect PyTorch and CUDA availability without mutating state."""
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return {
            "available": False,
            "version": None,
            "cuda_available": False,
            "device_count": 0,
            "devices": [],
            "error": f"{type(exc).__name__}: {exc}",
        }

    compiled_cuda = torch.version.cuda
    vision_cuda = None
    binary_error = None
    try:
        import torchvision

        # CPU wheels omit this attribute entirely.
        vision_cuda = getattr(torchvision.version, "cuda", None)
        if vision_cuda in (-1, None):
            vision_cuda = None
        else:
            vision_cuda = f"{vision_cuda // 1000}.{vision_cuda % 1000 // 10}"
        boxes = torch.tensor([[0., 0., 1., 1.]], device="cpu")
        torchvision.ops.nms(boxes, torch.tensor([1.], device="cpu"), 0.5)
    except Exception as exc:
        binary_error = type(exc).__name__
    cuda_available = bool(torch.cuda.is_available())
    devices: list[str] = []
    device_count = 0
    if cuda_available:
        try:
            device_count = int(torch.cuda.device_count())
            devices = [torch.cuda.get_device_name(i) for i in range(device_count)]
        except Exception:  # noqa: BLE001
            devices = []

    return {
        "available": True,
        "version": str(getattr(torch, "__version__", "unknown")),
        "cuda_available": cuda_available,
        "compiled_cuda": compiled_cuda,
        "torchvision_cuda": vision_cuda,
        "binary_error": binary_error,
        "device_count": device_count,
        "devices": devices,
        "error": None,
    }


def _inspect_onnxruntime() -> dict[str, Any]:
    """Inspect ONNX Runtime and execution providers."""
    try:
        import onnxruntime as ort
    except Exception as exc:  # noqa: BLE001
        return {
            "available": False,
            "version": None,
            "providers": [],
            "error": f"{type(exc).__name__}: {exc}",
        }

    try:
        providers = list(ort.get_available_providers())
    except Exception as exc:  # noqa: BLE001
        providers = []
        return {
            "available": True,
            "version": str(getattr(ort, "__version__", "unknown")),
            "providers": providers,
            "error": f"{type(exc).__name__}: {exc}",
        }

    return {
        "available": True,
        "version": str(getattr(ort, "__version__", "unknown")),
        "providers": providers,
        "error": None,
    }


def _resolve_path(repo_root: Path, raw_path: str | Path) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (repo_root / path)


def _pins(repo_root: Path) -> dict[str, str]:
    pins = {}
    for path in ("Code/requirements.txt", "app/requirements.txt"):
        try:
            lines = (repo_root / path).read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise ValueError(f"Could not read dependency pins from {path}.") from exc
        for line in lines:
            name, separator, version = line.partition("==")
            if separator:
                if name in pins and pins[name] != version:
                    raise ValueError(f"Conflicting pins for {name} in the core and app requirements.")
                pins[name] = version
    return pins


def _installed(name):
    try:
        importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


def _compatibility_errors(profile, torch, ort, detector_variants):
    errors = []
    build, vision = torch.get("compiled_cuda"), torch.get("torchvision_cuda")
    if not torch["available"] or torch.get("binary_error") or build != vision:
        errors.append("PyTorch and torchvision must import, agree on the CUDA build, and run a CPU operator.")
    if not ort["available"] or "CPUExecutionProvider" not in ort["providers"]:
        errors.append("ONNX Runtime must expose CPUExecutionProvider.")
    variants = set(detector_variants.values())
    if len(variants) != 1 or not variants <= {"cpu", "gpu"}:
        errors.append("Install one matching CPU or GPU SPARROW-Engine / ONNX Runtime pair.")
    if profile == "cpu-ci" and (build or any(v != "cpu" for v in detector_variants.values())):
        errors.append("CPU CI requires CPU PyTorch, torchvision, SPARROW-Engine and ONNX Runtime.")
    if profile == "gpu" and (not build or not torch["cuda_available"] or
                             not torch["device_count"] or "CUDAExecutionProvider" not in ort["providers"]
                             or any(v != "gpu" for v in detector_variants.values())):
        errors.append("GPU runtime requires a visible CUDA device, CUDA PyTorch and the GPU detector pair.")
    return errors


def collect_environment_report(
    repo_root: Path,
    checkpoint_path: str | None = None,
    model_bundle_path: str | None = None,
    data_dir_path: str | None = None,
    profile: str = "development",
) -> dict[str, Any]:
    """Collect environment, dependency, config, and optional artifact status."""
    if profile not in PROFILES:
        raise ValueError(f"Unknown environment profile: {profile}")
    repo_root = repo_root.resolve()
    py_ver = sys.version_info
    python_ok = (py_ver.major, py_ver.minor) >= MIN_PYTHON

    mandatory_pkgs = [
        _get_package_status(imp, dist) for imp, dist in MANDATORY_PACKAGES
    ]
    torch, ort = _inspect_torch(), _inspect_onnxruntime()
    detector_variants = {}
    for name in DETECTOR_PACKAGES:
        cpu, gpu = _installed(name), _installed(name + "-gpu")
        detector_variants[name] = ("conflict" if cpu and gpu else "cpu" if cpu else
                                   "gpu" if gpu else "missing")

    configs_dir = repo_root / "Code" / "configs"
    manifest_csv = configs_dir / "dataset_manifest.csv"
    manifest_sha = configs_dir / "dataset_manifest.sha256"
    class_mapping = configs_dir / "class_mapping.json"
    gamification_cfg = configs_dir / "gamification.json"
    train_cfg = configs_dir / "train_efficientnet_b0.json"

    required_files = {
        "dataset_manifest": manifest_csv.is_file(),
        "dataset_manifest_sha256": manifest_sha.is_file(),
        "class_mapping": class_mapping.is_file(),
        "gamification_config": gamification_cfg.is_file(),
        "train_config": train_cfg.is_file(),
    }

    if checkpoint_path is not None:
        ckpt_candidates = [_resolve_path(repo_root, checkpoint_path)]
    else:
        ckpt_candidates = [
            _resolve_path(repo_root, p) for p in DEFAULT_CHECKPOINT_CANDIDATES
        ]
    found_checkpoint = next((str(p) for p in ckpt_candidates if p.is_file()), None)

    bundle_dir = _resolve_path(
        repo_root, model_bundle_path or DEFAULT_DETECTOR_BUNDLE
    )
    bundle_ready = (
        bundle_dir.is_dir()
        and (bundle_dir / "manifest.toml").is_file()
        and (bundle_dir / "labels.txt").is_file()
        and (bundle_dir / "1" / "model.onnx").is_file()
    )

    data_dir = _resolve_path(repo_root, data_dir_path or DEFAULT_DATA_DIR)
    data_dir_exists = data_dir.is_dir()

    missing_mandatory = [p["package"] for p in mandatory_pkgs if not p["available"]]
    missing_configs = [name for name, ok in required_files.items() if not ok]

    errors: list[str] = []
    if not python_ok:
        errors.append(
            f"Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]}+ is required; "
            f"found {py_ver.major}.{py_ver.minor}.{py_ver.micro}."
        )
    if missing_mandatory:
        errors.append(
            "Missing mandatory Python packages: "
            + ", ".join(missing_mandatory)
            + ". See Code/docs/reproducibility.md for the selected profile."
        )
    try:
        pins = _pins(repo_root)
    except ValueError as exc:
        errors.append(str(exc))
    else:
        for pkg in mandatory_pkgs:
            name = pkg["package"]
            expected = pins.get(name)
            version = pkg["version"]
            if expected is None:
                errors.append(f"Missing dependency pin for {name}.")
            elif pkg["available"] and (not version or version.split("+", 1)[0] != expected):
                errors.append(f"{name} version {version} differs from required {expected}.")
    errors.extend(_compatibility_errors(profile, torch, ort, detector_variants))
    if missing_configs:
        errors.append(
            "Missing required repository config files: " + ", ".join(missing_configs)
        )

    return {
        "ok": len(errors) == 0,
        "profile": profile,
        "detector_variants": detector_variants,
        "python": {
            "version": f"{py_ver.major}.{py_ver.minor}.{py_ver.micro}",
            "executable": sys.executable,
            "supported": python_ok,
            "min_supported": f"{MIN_PYTHON[0]}.{MIN_PYTHON[1]}",
        },
        "paths": {
            "repo_root": str(repo_root),
            "configs_dir": str(configs_dir),
            "data_dir": str(data_dir),
            "outputs_dir": str(repo_root / "outputs"),
        },
        "mandatory_packages": mandatory_pkgs,
        "torch": torch,
        "onnxruntime": ort,
        "configs": required_files,
        "optional_artifacts": {
            "classifier_checkpoint": {
                "available": found_checkpoint is not None,
                "path": found_checkpoint,
                "checked": [str(p) for p in ckpt_candidates],
            },
            "detector_bundle": {
                "available": bundle_ready,
                "path": str(bundle_dir),
            },
            "dataset_directory": {
                "available": data_dir_exists,
                "path": str(data_dir),
            },
        },
        "errors": errors,
    }


def format_report(report: dict[str, Any]) -> str:
    """Format an environment report into human-readable text."""
    lines: list[str] = []
    py = report["python"]
    lines.append(
        f"Python: {py['version']} (supported>={py['min_supported']}: {py['supported']})"
    )
    lines.append(f"Repo root: {report['paths']['repo_root']}")
    lines.append("")
    lines.append("Mandatory packages:")
    for pkg in report["mandatory_packages"]:
        status = f"OK ({pkg['version']})" if pkg["available"] else f"MISSING ({pkg['error']})"
        lines.append(f"  - {pkg['package']}: {status}")

    lines.append("")
    lines.append(f"Profile: {report['profile']} ({report['detector_variants']})")

    t = report["torch"]
    ort = report["onnxruntime"]
    lines.append("")
    lines.append(
        f"PyTorch: available={t['available']}, cuda_available={t['cuda_available']}, "
        f"build_cuda={t.get('compiled_cuda')}, torchvision_cuda={t.get('torchvision_cuda')}, "
        f"devices={t['devices']}"
    )
    lines.append(
        f"ONNX Runtime: available={ort['available']}, providers={ort['providers']}"
    )

    lines.append("")
    lines.append("Frozen configurations:")
    for name, ok in report["configs"].items():
        lines.append(f"  - {name}: {'OK' if ok else 'MISSING'}")

    lines.append("")
    lines.append("Optional runtime artifacts (not required for dev/CI):")
    arts = report["optional_artifacts"]
    lines.append(
        f"  - classifier_checkpoint: {arts['classifier_checkpoint']['available']} "
        f"({arts['classifier_checkpoint']['path'] or 'not present'})"
    )
    lines.append(
        f"  - detector_bundle: {arts['detector_bundle']['available']} "
        f"({arts['detector_bundle']['path']})"
    )
    lines.append(
        f"  - dataset_directory: {arts['dataset_directory']['available']} "
        f"({arts['dataset_directory']['path']})"
    )

    if report["errors"]:
        lines.append("")
        lines.append("Errors:")
        for err in report["errors"]:
            lines.append(f"  ! {err}")

    return os.linesep.join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify WildQuest Python environment, dependencies, and optional artifacts."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Path to the repository root.",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Optional classifier checkpoint path to check.",
    )
    parser.add_argument(
        "--model-bundle",
        default=None,
        help="Optional MegaDetector bundle directory to check.",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Optional dataset image directory to check.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the report as JSON.",
    )
    parser.add_argument("--profile", choices=PROFILES, default="development")
    args = parser.parse_args(argv)

    report = collect_environment_report(
        repo_root=args.repo_root,
        checkpoint_path=args.checkpoint,
        model_bundle_path=args.model_bundle,
        data_dir_path=args.data_dir,
        profile=args.profile,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_report(report))

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
