# Reproducibility and Environment Guide

Use Python 3.13 to reproduce the Linux CI environment. The pinned dependencies require Python 3.11 or newer. Git preserves LF line endings for the frozen manifest, checksum, and class mapping so their byte hashes are portable.

## Environment profiles

| Profile | Purpose | Verification |
|---|---|---|
| `cpu-ci` | Clean CPU install for the complete suite | Requires all pinned packages, including NumPy and Streamlit, CPU builds of PyTorch and torchvision, and the CPU detector packages |
| `development` | Local development and CPU tests in an existing CPU or CUDA environment | Requires the same package versions, a working torchvision CPU operator, and compatible PyTorch, torchvision, and detector package variants |
| `gpu` | Full CUDA classifier and detector runtime | Also requires a visible CUDA device and the GPU detector distributions with ONNX Runtime advertising its CUDA provider |

The checker reads package pins from `Code/requirements.txt` and `app/requirements.txt`. It reports checkpoint, detector bundle, and dataset directory availability as optional. GPU verification checks the installed builds and providers. Real inference is a separate check of driver and provider operation on a specific model. The checker leaves packages and artifacts untouched.

### Clean CPU setup

Create and activate a fresh Python 3.13 virtual environment. From the repository root, follow the CI install order:

```bash
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0 torchvision==0.28.0
python -m pip install -r Code/requirements.txt -r app/requirements.txt
python -m pip check
python Code/scripts/check_environment.py --profile cpu-ci
```

For the mock app alone, follow the lighter [application setup](app_setup.md). The full environment profile is for developers running the complete test suite.

### CUDA setup

Keep the working course EC2 `dl-venv` and verify it in place. In a fresh CUDA environment, install compatible CUDA builds of the pinned PyTorch and torchvision versions first. Then install the shared packages and GPU detector pair using the [CUDA detector instructions](inference_pipeline.md#cuda-detector). The CPU and GPU variants of SPARROW-Engine and ONNX Runtime share import names, so install only the pair that matches the environment.

```bash
python -m pip check
python Code/scripts/check_environment.py --profile gpu
```

For CPU-only testing in an existing CUDA build when GPU visibility is unavailable, use `--profile development`. Environment checks never reinstall packages.

## Authorized artifacts and experiment records

| Artifact | Retrieval and storage |
|---|---|
| Frozen dataset | Use the team's existing course AWS access and AWS CLI v2. The downloader uses the configured team S3 prefix in `Code/scripts/get_dataset.py`. The download and `--verify-only` options both check images from every split. Use them only for separately authorized whole-dataset provisioning or verification. Development uses approved train/validation data or synthetic fixtures. [Dataset instructions](../README.md#dataset-and-reproducibility) |
| Classifier checkpoint | Request the approved ConvNeXt `best.pt` and `provenance.json` from the team. The production config uses `outputs/classifier_experiments/convnext_small_384_v1/`. Keep EfficientNet checkpoints for the legacy configurations. [App artifact guide](app_setup.md#model-artifacts) |
| Detector bundle | Use SPARROW Model Zoo release 0.33.0's `MDV6-yolov10-e` archive and the checksum and extraction instructions in the detector guide. [Detector setup](animal_detection.md#set-up-the-isolated-cpu-environment) |
| Training run | Keep the exact configuration, seed, code revision, `history.csv`, and validation-selected EfficientNet-B0 checkpoint under `outputs/`. [Training and checkpoint selection](../src/wildquest/classifier/README.md) |
| CV and final evaluation | Keep run metadata, resolved configuration, selected sample inventory, predictions, failure records, and metric summaries under the relevant ignored output directory. Keep General and DMV results separate. [CV validation](cv_pipeline_validation.md) · [Final evaluation](final_evaluation.md) |

The integrity checker pins the approved manifest and class-mapping bytes from main at `883879bcfedae82122feb9264e7ca3b4699d04e3` and validates the checksum record. A regenerated local checksum cannot authorize a change. Agree any future dataset freeze with the team and update the approved fingerprints through review.

## Offline checks and repository hygiene

```bash
python Code/scripts/check_environment.py
python Code/scripts/check_repository.py --check-python
python -m unittest discover -s Code/tests -v
git diff --check
git diff --cached --check
```

Repository checks use the Git index and visible untracked files. They test actual ignore behavior and reject tracked generated paths even if they are ignored. The content checks examine working files and reject symbolic links before reading. The frozen checks also verify index contents. Use `Code/docs/figures/` for intentional documentation figures. App image assets require exact-path approval in the checker. Raw uploads and retained photos belong under ignored runtime paths.

Credential detection checks common filenames and selected signatures in text files up to 1 MiB. The report identifies paths and rule names. Binary formats, encoded secrets, Git history, and formats outside those signatures require separate review.

CI runs the complete suite with synthetic fixtures, mock providers, generated temporary images, and temporary databases. Setup installs packages before tests. The checks and suite themselves require no credentials, downloaded datasets, checkpoint files, or external inference services.

The selected V2 backend uses the same pinned dependencies. Both app modes use the approved ConvNeXt-Small 384 checkpoint and its provenance. Adaptive localization also requires the unpacked MegaDetector V6 bundle. The environment checker reports presence of the selected production artifacts. The production loaders check their content hashes. The Stage 4 benchmark runs both selected modes directly on the frozen validation split. [Selected V2 artifacts and provenance](cv_pipeline_improvement.md#v2-runtime) · [Validation reproduction](stage4_readiness.md#fresh-validation-and-parity)

### Optional detector experiment

Grounding DINO Tiny uses `transformers==5.14.1` and its compatible
Hugging Face Hub and safetensors dependencies in an isolated environment.
Provisioning the pinned snapshot uses the Hub. After provisioning, the
experimental adapter loads local files only. C2 is an experimental EfficientNet
checkpoint and uses the existing base packages. [Experimental reproduction](cv_pipeline_improvement.md#reproduce)
