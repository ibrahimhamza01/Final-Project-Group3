# Reproducibility and Environment Guide

This guide documents Python compatibility, dependency management, CPU vs. GPU setups, frozen configuration invariants, and offline verification for WildQuest.

## Python & Platform Compatibility

- **Supported Python:** Python `3.10` or newer (verified on Linux x86-64 with Python `3.13.14`; GitHub Actions CI runs on `ubuntu-latest` with Python `3.13`).
- **Line Endings:** `.gitattributes` enforces `LF` line endings on `Code/configs/dataset_manifest.csv` and `dataset_manifest.sha256` so SHA-256 verification succeeds identically on Windows, macOS, and Linux.

## Dependency Files

- `Code/requirements.txt` — Core CV, training, evaluation, and CPU MegaDetector dependencies:
  - `torch==2.13.0`, `torchvision==0.28.0`
  - `Pillow==12.2.0`, `pandas==3.0.5`, `matplotlib==3.11.1`
  - `sparrow-engine==0.1.32`, `onnxruntime==1.25.1`
- `app/requirements.txt` — Streamlit UI dependencies (`streamlit==1.67.0`, `Pillow==12.2.0`).
- `Code/requirements-ci.txt` — Combines `Code/requirements.txt` and `app/requirements.txt` for full-suite CI and local development.

## CPU vs. GPU Environments

> **Important:** `sparrow-engine` / `onnxruntime` (CPU) and `sparrow-engine-gpu` / `onnxruntime-gpu` (CUDA) share the same Python import names (`sparrow_engine`, `onnxruntime`). Never install both pairs into the same environment, and do not overwrite a working GPU environment with CPU packages.

### 1. Clean CPU Environment (Local Dev & CI)

```bash
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0 torchvision==0.28.0
python -m pip install -r Code/requirements-ci.txt
python -m pip check
```

### 2. GPU Environment (AWS EC2 `dl-venv` or Fresh CUDA Setup)

1. On AWS EC2, activate the course-provided `dl-venv` if it already contains the verified CUDA PyTorch and detector packages.
2. In a fresh CUDA environment, **install CUDA-compatible PyTorch and torchvision first**, then install the remaining shared dependencies and GPU detector pair:
   ```bash
   python -m pip install \
     -r <(sed -E '/^(sparrow-engine|onnxruntime)==/d' Code/requirements.txt) \
     sparrow-engine-gpu==0.1.32 onnxruntime-gpu==1.25.1
   python -m pip check
   ```
3. Verify CUDA visibility:
   ```bash
   python Code/scripts/check_environment.py
   ```
   Confirm `cuda_available=True` for PyTorch and `CUDAExecutionProvider` in ONNX Runtime providers.

## Frozen Artifacts & Seed Reproducibility

- **Dataset Manifest:** `Code/configs/dataset_manifest.csv` (verified against `Code/configs/dataset_manifest.sha256`).
- **Class Mapping:** `Code/configs/class_mapping.json` (25 species, IDs `0`–`24`).
- **Training Config:** `Code/configs/train_efficientnet_b0.json` (`seed: 42`).
- **Gamification Config:** `Code/configs/gamification.json`.

Run repository integrity checks anytime:

```bash
python Code/scripts/check_repository.py
```

## Offline & Credential-Free Testing

All automated tests under `Code/tests/` run on CPU without AWS credentials, S3 access, downloaded datasets, or trained model weights by using synthetic fixtures, mock providers, generated images, and temporary SQLite databases:

```bash
python -m unittest discover -s Code/tests -v
```
