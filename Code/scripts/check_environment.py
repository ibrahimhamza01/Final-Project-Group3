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

MIN_PYTHON = (3, 10)

MANDATORY_PACKAGES: tuple[tuple[str, str], ...] = (
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("PIL", "Pillow"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("sparrow_engine", "sparrow-engine"),
    ("onnxruntime", "onnxruntime"),
)

OPTIONAL_PACKAGES: tuple[tuple[str, str], ...] = (
    ("streamlit", "streamlit"),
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
    for candidate in (dist_name, f"{dist_name}-gpu"):
        try:
            version = importlib.metadata.version(candidate)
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


def collect_environment_report(
    repo_root: Path,
    checkpoint_path: str | None = None,
    model_bundle_path: str | None = None,
    data_dir_path: str | None = None,
) -> dict[str, Any]:
    """Collect environment, dependency, config, and optional artifact status."""
    repo_root = repo_root.resolve()
    py_ver = sys.version_info
    python_ok = (py_ver.major, py_ver.minor) >= MIN_PYTHON

    mandatory_pkgs = [
        _get_package_status(imp, dist) for imp, dist in MANDATORY_PACKAGES
    ]
    optional_pkgs = [
        _get_package_status(imp, dist) for imp, dist in OPTIONAL_PACKAGES
    ]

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
            + ". Install CPU dependencies with: python -m pip install -r Code/requirements.txt"
        )
    if missing_configs:
        errors.append(
            "Missing required repository config files: " + ", ".join(missing_configs)
        )

    return {
        "ok": len(errors) == 0,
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
        "optional_packages": optional_pkgs,
        "torch": _inspect_torch(),
        "onnxruntime": _inspect_onnxruntime(),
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
    lines.append("Optional packages:")
    for pkg in report["optional_packages"]:
        status = f"OK ({pkg['version']})" if pkg["available"] else "not installed"
        lines.append(f"  - {pkg['package']}: {status}")

    t = report["torch"]
    ort = report["onnxruntime"]
    lines.append("")
    lines.append(
        f"PyTorch: available={t['available']}, cuda_available={t['cuda_available']}, "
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
    args = parser.parse_args(argv)

    report = collect_environment_report(
        repo_root=args.repo_root,
        checkpoint_path=args.checkpoint,
        model_bundle_path=args.model_bundle,
        data_dir_path=args.data_dir,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_report(report))

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
