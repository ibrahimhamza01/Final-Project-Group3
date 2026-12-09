<div align="center">

# WildQuest / Code

**Species recognition · Animal localization · Persistent discovery journal**

[![Run the app](https://img.shields.io/badge/RUN_THE_APP-245C43?style=for-the-badge&logo=streamlit&logoColor=white)](docs/app_setup.md)
[![Inference](https://img.shields.io/badge/INFERENCE-354B40?style=for-the-badge)](#production-inference)
[![Final results](https://img.shields.io/badge/FINAL_RESULTS-756448?style=for-the-badge)](docs/stage5b_final_report.md)
[![Reproducibility](https://img.shields.io/badge/REPRODUCIBILITY-454F59?style=for-the-badge)](docs/reproducibility.md)

[Python 3.13](https://www.python.org/) · [PyTorch](https://pytorch.org/) · [Streamlit](https://streamlit.io/) · [SQLite](https://sqlite.org/)

[Project overview](../README.md) · [Species and class IDs](configs/class_mapping.json) · [Attributions](docs/attributions.md)

</div>

All commands below run from the **repository root**, not from `Code/`. Use Bash and a Python 3.13 virtual environment. Training is not required to run the app with the approved model artifacts.

## Architecture

```mermaid
flowchart TD
    P[EXIF-oriented RGB photograph] --> M{Activity}
    M -->|Photo Identification| F[Full-image ConvNeXt]
    F --> G[Calibrated gallery suggestion]
    M -->|Wildlife Discovery| D[MegaDetector V6]
    M -->|Wildlife Discovery| W[Full-image ConvNeXt]
    D --> N{Accepted boxes}
    N -->|0| O[Whole-image suggestion only]
    N -->|1| C[Classify padded crop]
    N -->|2 or more| I[Classify each padded crop]
    C --> U[Equal-weight raw probability fusion]
    W --> U
    W --> O
    U --> E[Calibrated localized evidence]
    I --> E
    E --> J[SQLite journal: pending observation]
    J --> A{Discovery acceptance}
    A -->|Policy passes| V[Model accepted]
    A -->|Otherwise| R[Pending review]
    R -->|Approve or correct| V2[Human approved]
    R -->|Reject| X[Rejected]
    V --> Q[Encounter deduplication and XP ledger]
    V2 --> Q
```

Whole-image evidence is retained separately in Discovery, including multi-animal photographs. Gallery suggestions and whole-image-only Discovery results do not create journal observations or XP. The diagram shows successful inference routes; partial failures preserve available evidence and unfinished stages can be retried.

| Component | Selected implementation |
| :-- | :-- |
| Species classifier | ImageNet-pretrained ConvNeXt-Small, 49.47M parameters, 25-class head |
| Classifier input | EXIF RGB → bicubic resize (short edge 439) → center crop 384 × 384 → ImageNet normalization |
| Animal detector | MegaDetector V6 `MDV6-yolov10-e`, ONNX, 1280 × 1280 input |
| Adaptive inference | Detector floor 0.20; 15% crop padding; equal-weight raw full/crop probability fusion for exactly one accepted box |
| Runtime | Shared production V2 loader, CPU or CUDA; formal GPU evaluation on NVIDIA A10G |
| Application | Streamlit; persistent inference sessions, observation review, SQLite reward ledger |

### Frozen inference and reward policies

| Setting | Standalone identification | Adaptive discovery |
| :-- | --: | --: |
| Full-image temperature | 0.85 | 0.85 |
| Crop temperature | — | 1.00 |
| Fusion temperature | — | 0.75 |
| Recognition confidence floor | 0.7624612054683995 | 0.6085495976827207 |
| Minimum class margin | 0 | 0 |
| Minimum padded crop side | — | 16 px |

Automatic Discovery XP is a separate, stricter policy: exactly one localized animal, no unresolved inference errors or abstention, detector confidence ≥ 0.85, fused confidence ≥ 0.9581167520016993, whole-image confidence ≥ 0.9604942471653967, agreeing species predictions and a valid retained photograph. Other localized results remain pending for manual review. Accepted records use the same encounter and XP rules.

[Selected policies](experiments/classifier_improvement/results/selected_policies.json) · [Adaptive inference](docs/cv_pipeline_improvement.md) · [Discovery XP policy](docs/discovery_acceptance.md) · [Application persistence](docs/app_integration.md)

## Environment

<details>
<summary><b>CPU — fresh development or CI environment</b></summary>

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu \
  torch==2.13.0 torchvision==0.28.0
python -m pip install -r Code/requirements.txt -r app/requirements.txt
python -m pip check
python Code/scripts/check_environment.py --profile cpu-ci
```

</details>

<details open>
<summary><b>CUDA — provisioned course EC2 environment</b></summary>

```bash
source ~/dl-venv/bin/activate
nvidia-smi
python -m pip check
python Code/scripts/check_environment.py --profile gpu
```

For a new GPU environment, install matching CUDA builds of PyTorch and torchvision first. With those builds installed, use the GPU detector package pair rather than installing the CPU detector packages alongside them:

```bash
python -m pip install \
  -r <(sed -E '/^(sparrow-engine|onnxruntime)==/d' Code/requirements.txt) \
  sparrow-engine-gpu==0.1.32 onnxruntime-gpu==1.25.1
python -m pip install -r app/requirements.txt
python -m pip check
```

Do not reinstall or replace dependencies in the working course environment just to reproduce this setup. The CPU and GPU SPARROW/ONNX Runtime packages share imports. Keep them in separate environments.

</details>

[Environment profiles and dependency versions](docs/reproducibility.md) · [CUDA detector installation](docs/inference_pipeline.md#cuda-detector)

## Model artifacts

The approved model files are distributed outside Git. Identification needs only the classifier and its matching provenance; Discovery also needs the complete MegaDetector bundle.

```text
outputs/
├── classifier_experiments/convnext_small_384_v1/
│   ├── best.pt
│   └── provenance.json
└── detection/model-zoo-0.33.0.ciHmFu/MDV6-yolov10-e/
    ├── 1/model.onnx
    ├── manifest.toml
    └── labels.txt
```

Obtain the classifier artifacts from the team. The detector archive is available through the verified [model-zoo retrieval procedure](docs/animal_detection.md#set-up-the-isolated-cpu-environment). Use `outputs/detection/model-zoo-0.33.0.ciHmFu` as its extraction parent for production defaults. Preserve the complete unpacked bundle.

Verify the approved files from the repository root:

```bash
sha256sum -c <<'CHECKSUMS'
110f4846f6faf33284fb344cc4d7f390d80c450135b15301414e8a3c48a74e6f  outputs/classifier_experiments/convnext_small_384_v1/best.pt
b66aaee1b3f5c7be137bd725648d31b5fa87ba76b74d743c71a7392df71f6443  outputs/classifier_experiments/convnext_small_384_v1/provenance.json
9a9f22b85046496fb3b8cdb9b8ad27a4485bf6daf1f43de7fb10f9f44e702c13  outputs/detection/model-zoo-0.33.0.ciHmFu/MDV6-yolov10-e/1/model.onnx
56ecf2dc6f43442d8710ea4d3d4b239b3032373fe6b85298a5befede3bb207fe  outputs/detection/model-zoo-0.33.0.ciHmFu/MDV6-yolov10-e/manifest.toml
71bd370ed7edc514c5acfc2fc352363b17585fe6ea7934a32f8933776ba94171  outputs/detection/model-zoo-0.33.0.ciHmFu/MDV6-yolov10-e/labels.txt
CHECKSUMS
```

The production loader verifies the selected artifacts and their metadata. Do not replace the approved checkpoint with a newly trained model or edit the selected policy to bypass its checks.

## Run the application

### Demo — no dataset, checkpoints or detector

```bash
python3.13 -m venv .venv-demo
source .venv-demo/bin/activate
python -m pip install -r app/requirements.txt
python -m streamlit run app/streamlit_app.py -- --mode mock
```

Open [localhost:8501](http://127.0.0.1:8501) and select a demo scenario. Mock predictions and rewards use a separate demo journal.

### Real inference — CPU

With the CPU environment and approved artifacts:

```bash
python -m streamlit run app/streamlit_app.py \
  --server.address 127.0.0.1 --server.port 8501 -- \
  --mode real --classifier-device cpu --detector-device cpu
```

### Real inference — EC2 / A10G

```bash
source ~/dl-venv/bin/activate
python Code/scripts/check_environment.py --profile gpu
umask 077
OMP_NUM_THREADS=2 python -m streamlit run app/streamlit_app.py \
  --server.address 127.0.0.1 --server.port 8501 --server.headless true -- \
  --mode real --classifier-device cuda:0 --detector-device cuda:0 \
  --data-dir outputs/app
```

On your workstation, set `WILDQUEST_SSH_KEY` and `WILDQUEST_EC2_HOST` to your private key path and instance address. Open a second terminal:

```bash
ssh -i "$WILDQUEST_SSH_KEY" -o ExitOnForwardFailure=yes -N \
  -L 127.0.0.1:8501:127.0.0.1:8501 "ubuntu@$WILDQUEST_EC2_HOST"
```

```bash
curl --fail http://127.0.0.1:8501/_stcore/health
```

Visit [localhost:8501](http://127.0.0.1:8501). Keep port 8501 closed to public EC2 ingress. Review pending discoveries before checking History, Collection and Profile. Physical webcam operation requires the manual browser check in the [app setup guide](docs/app_setup.md#manual-browser-and-camera-verification).

## Production inference

The CLI and application share the same V2 classifier, routing and calibration logic. Set `photo` to an existing personal or approved development photograph.

```bash
photo=data/raw/images/train/02/18592269.jpg

# Detector-free Photo Identification
python Code/scripts/predict_image_v2.py \
  --config Code/configs/identification_v2.json --image "$photo"

# Adaptive Wildlife Discovery
python Code/scripts/predict_image_v2.py \
  --config Code/configs/inference_v2.json --image "$photo"

# CPU equivalents (run in the CPU environment)
python Code/scripts/predict_image_v2.py \
  --config Code/configs/identification_v2.json --device cpu --image "$photo"
python Code/scripts/predict_image_v2.py \
  --config Code/configs/inference_v2.json --device cpu --image "$photo"
```

The CLI returns prediction evidence; it does not itself award journal XP. The approved configs default to CUDA. [V2 interface and rollback](docs/cv_pipeline_improvement.md#v2-runtime)

## Execution Order

For development and historical reproduction, the recommended sequence is:

1. Set up the appropriate environment and run the automated checks.
2. Provision approved train/validation files and any required model artifacts.
3. Run a classifier smoke test, then baseline training if needed.
4. Evaluate the baseline and detector on validation data.
5. Reproduce the adaptive inference and classifier-improvement experiments as required.
6. Run V2 validation and synthetic formal-evaluation tests. Consult the existing sealed held-out results instead of rerunning them.

The complete project does not need to be retrained for application use. Each experimental section below is independent once its prerequisite artifacts are available.

## Dataset and Reproducibility

The frozen iNaturalist Open Dataset snapshot (October 27, 2026) contains 25,000 photographs, 25 species and 1,000 images per species. The manifest records source, license, class, observation ID and file hash.

| Split | Images | Per species | Use |
| :-- | --: | --: | :-- |
| `train` | 18,750 | 750 | Parameter updates |
| `val` | 2,500 | 100 | Model selection, calibration and development |
| `test` | 2,500 | 100 | Reserved General evaluation |
| `dmv_test` | 1,250 | 50 | Reserved DMV evaluation |

The [manifest](configs/dataset_manifest.csv), [manifest checksum](configs/dataset_manifest.sha256) and [class mapping](configs/class_mapping.json) must remain unchanged. DMV coverage uses an approximate geographic bounding box.

> [!IMPORTANT]
> Full dataset download and verification inspect all four splits, including held-out image bytes. Execute these commands only with separate authorization. For ordinary development, use already provisioned approved train/validation data or synthetic fixtures.

```bash
# Authorized whole-dataset acquisition (AWS CLI v2 and team S3 access required)
python Code/scripts/get_dataset.py

# Authorized integrity verification of an existing full copy
python Code/scripts/get_dataset.py --verify-only
```

The downloader writes to `data/raw/images/`. It supports `WILDQUEST_DATASET_URI` or `--source` for an authorized mirror. The default S3 prefix is declared in the script.

```bash
# Manifest statistics, then a training-only image audit
python Code/scripts/audit_dataset.py
python Code/scripts/audit_dataset.py --images
python -m unittest discover -s Code/tests -p test_dataset_audit.py -v
```

Audit images are restricted to `train`; the other splits contribute metadata only. Preserve photographer attribution and license metadata when redistributing source photographs or derived figures. [Dataset audit](docs/dataset_quality.md) · [Attributions](docs/attributions.md)

## Historical baseline — EfficientNet-B0

The original classifier uses ImageNet-pretrained EfficientNet-B0 with a 1,280 → 25 linear head. Training freezes the feature extractor for three head-training epochs, then fine-tunes the last two feature blocks for up to 12 epochs. AdamW, batch size 32, AMP on CUDA, head LR 0.001 and backbone LR 0.0001. Validation uses RGB, shorter-edge resize 256, center crop 224 and ImageNet normalization.

```bash
python Code/scripts/train_classifier.py --smoke-test
python Code/scripts/train_classifier.py
```

The default [training configuration](configs/train_efficientnet_b0.json) writes to `outputs/efficientnet_b0/`. Use a copied config with a fresh `output_dir` and pass `--config` for a new experiment. For local debugging, pass `--device cpu`.

```bash
# Analyze the archived baseline (epoch 11)
python Code/scripts/analyze_validation.py

# Analyze a newly trained checkpoint instead
python Code/scripts/analyze_validation.py \
  --checkpoint outputs/efficientnet_b0/best.pt \
  --output-dir outputs/analysis/efficientnet-reproduction/validation
```

Validation analysis defaults to CUDA, batch size 64 and two workers. Use `--device cpu` for CPU analysis. Outputs include `summary.json`, `per_class.csv`, `confusion_matrix.csv`, `confusion_matrix.png` and `mistakes.csv`. The archived baseline path is `outputs/baselines/efficientnet_b0_v1/best.pt`.

### Standalone Model Evaluation

Offline scoring uses a prediction CSV and the frozen class mapping, without a model or source photographs:

```bash
python Code/scripts/evaluate_predictions.py --demo
python Code/scripts/evaluate_predictions.py \
  --predictions path/to/predictions.csv \
  --output-dir outputs/evaluation/example
```

```bash
# Original confidence-analysis workflow (validation only)
python Code/scripts/export_validation_predictions.py \
  --checkpoint outputs/baselines/efficientnet_b0_v1/best.pt
python Code/scripts/analyze_confidence.py
python -m unittest Code/tests/test_confidence_analysis.py -v
```

[Classifier implementation](src/wildquest/classifier/README.md) · [Offline metrics](docs/model_evaluation.md) · [Confidence analysis](docs/confidence_analysis.md)

## Standalone Animal Detection

<details>
<summary><b>Isolated CPU detector environment and bundle retrieval</b></summary>

```bash
detector_venv="$HOME/.venvs/wildquest-detection"
python3.13 -m venv "$detector_venv"
detector_python="$detector_venv/bin/python"
"$detector_python" -m pip install --only-binary=:all: \
  sparrow-engine==0.1.32 onnxruntime==1.25.1 Pillow==12.2.0 \
  numpy==2.5.5 flatbuffers==25.12.19 packaging==26.3 protobuf==7.36.2
"$detector_python" -m pip check

detector_model_dir="$PWD/outputs/detection/model-zoo-0.33.0.ciHmFu"
detector_bundle="$detector_model_dir/MDV6-yolov10-e"
(
  set -e
  mkdir -p "$detector_model_dir"
  cd "$detector_model_dir"
  detector_archive=camera_trap__detector__MDV6-yolov10-e.zip
  if [ ! -f "$detector_archive" ]; then
    curl --fail --location --remove-on-error --output "$detector_archive" \
      "https://zenodo.org/records/23992557/files/$detector_archive"
  fi
  printf '%s  %s\n' '693e5d5d3e991375a7974b8d5f0a7caf' "$detector_archive" | md5sum -c -
  printf '%s  %s\n' '3f26c3c9c0c16e42e335abfa03211da4053dc4cab8af3c54c1b7bf9625aabf05' \
    "$detector_archive" | sha256sum -c -
  unzip -n "$detector_archive"
  sha256sum -c <<'CHECKSUMS'
9a9f22b85046496fb3b8cdb9b8ad27a4485bf6daf1f43de7fb10f9b44e702c13  MDV6-yolov10-e/1/model.onnx
56ecf2dc6f43442d8710ea4d3d4b239b3032373fe6b85298a5befede3bb207fe  MDV6-yolov10-e/manifest.toml
71bd370ed7edc514c5acfc2fc352363b17585fe6ea7934a32f8933776ba94171  MDV6-yolov10-e/labels.txt
CHECKSUMS
)
```

</details>

```bash
detector_python="$HOME/.venvs/wildquest-detection/bin/python"
detector_bundle=outputs/detection/model-zoo-0.33.0.ciHmFu/MDV6-yolov10-e

# One photograph
"$detector_python" Code/scripts/test_detector.py \
  --image data/raw/images/train/02/18592269.jpg \
  --model-bundle "$detector_bundle" \
  --output-dir outputs/detection/single-photo-repro

# Stratified 100-photo validation sample
"$detector_python" Code/scripts/test_detector.py \
  --split val --sample-per-class 4 --seed 42 --threshold 0.20 \
  --model-bundle "$detector_bundle" \
  --output-dir outputs/detection/val-42-repro
```

For the original detector → EfficientNet crop-classification pipeline (use the full CPU or CUDA environment, not the isolated detector-only environment):

```bash
python Code/scripts/predict_image.py \
  --image data/raw/images/train/02/18592269.jpg \
  --checkpoint outputs/baselines/efficientnet_b0_v1/best.pt \
  --model-bundle "$detector_bundle"
```

The legacy CLI defaults to CPU. For CUDA use `--detector-device cuda:0 --classifier-device cuda:0` with the GPU runtime. This is the historical mandatory-crop pipeline, not the production V2 default.

[Detector setup and outputs](docs/animal_detection.md) · [Legacy inference contract](docs/inference_pipeline.md)

## CV Pipeline Validation

Issue #20 compared full-image recognition with mandatory animal crops, detector confidence thresholds, and crop padding on the same 2,500 validation photographs. These commands use the archived baseline and approved GPU detector bundle. Choose new output directories for each experiment.

```bash
checkpoint=outputs/baselines/efficientnet_b0_v1/best.pt
detector_bundle=outputs/detection/model-zoo-0.33.0.ciHmFu/MDV6-yolov10-e

python Code/scripts/validate_cv_pipeline.py --checkpoint "$checkpoint" \
  --model-bundle "$detector_bundle" --detector-device cuda:0 --classifier-device cuda:0 \
  --sample-per-class 4 --seed 42 --output-dir outputs/cv_validation/smoke-gpu-repro

python Code/scripts/validate_cv_pipeline.py --checkpoint "$checkpoint" \
  --model-bundle "$detector_bundle" --detector-device cuda:0 --classifier-device cuda:0 \
  --config Code/configs/cv_validation.json --output-dir outputs/cv_validation/full-val-gpu-repro
```

| Validation configuration | Top-1 |
| :-- | --: |
| Full image | 82.00% |
| Mandatory crop, threshold 0.20 | 63.48% |
| Crop with 15% padding | 67.68% |
| Padded crop + whole-image fallback | 81.12% |
| Adaptive V2, original EfficientNet | 84.28% |

Mandatory cropping discarded useful scene context and failed when the detector returned no box. Adaptive inference retained whole-image evidence while supporting localized predictions. [Paired experiments, failure examples and CPU/GPU benchmarks](docs/cv_pipeline_validation.md)

<details>
<summary><b>Matched legacy CPU/GPU benchmark</b></summary>

Run the CPU command in the CPU environment and the GPU command in the GPU environment. Both use the same approved baseline and detector artifacts and select four validation photos per class.

```bash
checkpoint=outputs/baselines/efficientnet_b0_v1/best.pt
detector_bundle=outputs/detection/model-zoo-0.33.0.ciHmFu/MDV6-yolov10-e

python Code/scripts/validate_cv_pipeline.py --checkpoint "$checkpoint" \
  --model-bundle "$detector_bundle" --detector-device cpu --classifier-device cpu \
  --experiment crop_t020_p000 --sample-per-class 4 --seed 42 --examples 0 \
  --output-dir outputs/cv_validation/repro-bench-cpu

python Code/scripts/validate_cv_pipeline.py --checkpoint "$checkpoint" \
  --model-bundle "$detector_bundle" --detector-device cuda:0 --classifier-device cuda:0 \
  --experiment crop_t020_p000 --sample-per-class 4 --seed 42 --examples 0 \
  --output-dir outputs/cv_validation/repro-bench-gpu

python Code/scripts/compare_cv_benchmarks.py \
  --cpu-run outputs/cv_validation/repro-bench-cpu \
  --gpu-run outputs/cv_validation/repro-bench-gpu \
  --output-dir outputs/cv_validation/repro-bench-comparison
```

</details>

## V2 inference backend

### Production runtime smoke benchmark

```bash
python Code/scripts/evaluate_improved_pipeline.py benchmark \
  --config Code/configs/identification_v2.json --device cuda:0 \
  --samples 4 --mode full_image --output outputs/cv_improvement/repro-identification-runtime
python Code/scripts/evaluate_improved_pipeline.py benchmark \
  --config Code/configs/inference_v2.json --device cuda:0 \
  --samples 4 --mode adaptive --output outputs/cv_improvement/repro-discovery-runtime
```

<details>
<summary><b>Historical adaptive experiments and EfficientNet continuation</b></summary>

The retrospective experiments require the original Issue #20 archive, baseline checkpoint, and documented detector artifacts. Preserve existing outputs. The complete reproduction sequence and dependencies are in the [V2 experiment guide](docs/cv_pipeline_improvement.md#reproduce).

```bash
base=outputs/baselines/efficientnet_b0_v1/best.pt
out=outputs/cv_improvement

python Code/scripts/evaluate_improved_pipeline.py retrospective --output "$out/repro-replay"
python Code/scripts/provision_grounding_dino.py
python Code/scripts/evaluate_wildlife_detector.py --samples 0 --output "$out/repro-dino-full"
python Code/scripts/prepare_training_crops.py --samples 80 --output "$out/repro-crops"
python Code/scripts/train_improved_classifier.py --output "$out/repro-c1"
python Code/scripts/train_improved_classifier.py --output "$out/repro-c2" \
  --crop-cache "$out/repro-crops"
python Code/scripts/evaluate_classifier_candidates.py --checkpoint "$base" \
  --full-only --letterbox --output "$out/repro-letterbox"
python Code/scripts/evaluate_classifier_candidates.py --checkpoint "$base" \
  --output "$out/repro-eval-baseline"
python Code/scripts/evaluate_classifier_candidates.py --checkpoint "$out/repro-c1/best.pt" \
  --output "$out/repro-eval-c1"
python Code/scripts/evaluate_classifier_candidates.py --checkpoint "$out/repro-c2/best.pt" \
  --output "$out/repro-eval-c2"
python Code/scripts/evaluate_improved_pipeline.py cross-checkpoint \
  --full-attempts "$out/repro-eval-c1/full_image/attempts.jsonl" \
  --crop-attempts "$out/repro-eval-baseline/crop_t020_p015/attempts.jsonl" \
  --output "$out/repro-cross"
python Code/scripts/analyze_improved_confidence.py \
  --attempts "$out/repro-eval-c1/full_image/attempts.jsonl" --output "$out/repro-c1-confidence"
python Code/scripts/analyze_improved_confidence.py \
  --attempts "$out/repro-eval-baseline/fusion_050/attempts.jsonl" \
  --prediction-source fusion --output "$out/repro-fusion-confidence"
python Code/scripts/analyze_improved_confidence.py \
  --attempts "$out/repro-eval-baseline/crop_t020_p015/attempts.jsonl" --output "$out/repro-crop-confidence"
```

Archived EfficientNet V2 rollback policies are explicit:

```bash
photo=data/raw/images/train/02/18592269.jpg
python Code/scripts/predict_image_v2.py \
  --config Code/configs/identification_v2_efficientnet.json --image "$photo"
python Code/scripts/predict_image_v2.py \
  --config Code/configs/inference_v2_efficientnet.json --image "$photo"
python Code/scripts/evaluate_live_v2.py \
  --config Code/configs/inference_v2_efficientnet.json \
  --output outputs/cv_improvement/live-validation-repro
```

</details>

## Improved classifier experiments — Issue #32

The selected training recipe uses ImageNet initialization, full-network fine-tuning, AdamW, 15 epochs with two warm-up epochs, cosine scheduling, label smoothing, RandAugment, MixUp/CutMix, gradient clipping and AMP. ConvNeXt-Small uses a 768 → 25 classification head with dropout 0.2. Training and validation settings are in the candidate JSON configs.

<details>
<summary><b>Train and evaluate experimental candidates</b></summary>

Run in the A10G environment with approved train/validation data. Use fresh output directories; the original trained artifacts must stay intact. A reproduced checkpoint does not automatically become an approved production checkpoint.

```bash
exp=Code/experiments/classifier_improvement
for candidate in efficientnet_b0_224_recipe convnext_small_224 convnext_small_384; do
  python "$exp/train.py" --config "$exp/configs/$candidate.json" \
    --output "outputs/classifier_experiments/repro-$candidate" --device cuda:0
done
```

The revised trainer supports `--resume` only for its own compatible epoch-boundary checkpoint state. The originally transferred candidates lack the training state required for exact continuation.

```bash
# Evaluate and benchmark the approved transferred 384 checkpoint
model=outputs/classifier_experiments/convnext_small_384_v1/best.pt
python "$exp/evaluate.py" --checkpoint "$model" \
  --output outputs/classifier_experiments/repro-eval-convnext384
python "$exp/benchmark.py" --checkpoint "$model" \
  --output outputs/classifier_experiments/repro-bench-convnext384
```

For a checkpoint from the revised trainer, supply its explicit `--checkpoint-sha256` and ensure its embedded metadata satisfies the artifact checks.

</details>

<details>
<summary><b>Independent classifier review</b></summary>

Requires the three original candidate run directories, original and C1 EfficientNet checkpoints, verified detector bundle and archived trace, and the PR #30 merge commit in local history. Use a new review directory.

```bash
exp=Code/experiments/classifier_improvement
review_run=outputs/classifier_review/independent-reproduction
mkdir -p "$review_run"
python "$exp/review.py" verify --output "$review_run/dataset.json"
python "$exp/review_artifacts.py" --output "$review_run/artifacts.json"
python "$exp/review.py" batch32 --output "$review_run/batch32"
python "$exp/review.py" population --output "$review_run/population"
python "$exp/review.py" bench-suite --output "$review_run/gpu_bench"
for phase in development comparison figures paired; do
  python "$exp/review_results.py" --run "$review_run" --phase "$phase"
done
python "$exp/review.py" live --run "$review_run" --output "$review_run/live"
python "$exp/review_results.py" --run "$review_run" --phase live
python "$exp/review.py" investigate --run "$review_run" \
  --output "$review_run/batch_numerics.json"
```

The CPU benchmark can be run in the separate CPU environment with `review.py bench-suite --device cpu --output "$review_run/cpu_bench"` (using the full script path in the block above).

</details>

| Classifier | Standalone validation Top-1 | Adaptive validation Top-1 |
| :-- | --: | --: |
| Original EfficientNet-B0 | 82.00% | 84.28% |
| C1 EfficientNet-B0 | 82.64% | — |
| Improved EfficientNet-B0 | 85.80% | 87.08% |
| ConvNeXt-Small 224 | 89.12% | 89.80% |
| **ConvNeXt-Small 384** | **93.00%** | **92.88%** |

Matched single-image review on the frozen 2,500-photo validation population. These are development results, not the final held-out evaluation. The C1 adaptive result is omitted because it is not part of the displayed Issue #32 matched adaptive candidate table.

[Experiment README](experiments/classifier_improvement/README.md) · [Independent review report](experiments/classifier_improvement/results/experiment_summary.md) · [Matched comparison CSV](experiments/classifier_improvement/results/independent_comparison.csv)

## Final Held-Out Evaluation

The approved production protocols evaluated the General and DMV populations separately. Both use the same selected checkpoint and frozen V2 settings. The raw recognition denominator includes all attempted photographs; abstentions retain their ranks. Adaptive image-level scoring selects the single localized result if available for exactly one accepted detection, otherwise the whole-image result.

| Population / mode | Top-1 | Top-3 | Macro F1 | Accepted accuracy | Coverage | GPU P95 |
| :-- | --: | --: | --: | --: | --: | --: |
| General · standalone | 92.52% | 97.04% | .9252 | 94.89% | 95.56% | 32.43 ms |
| General · adaptive | 92.32% | 97.04% | .9232 | 95.03% | 91.68% | 467.92 ms |
| DMV · standalone | 94.16% | 97.92% | .9416 | 96.51% | 96.16% | 32.48 ms |
| DMV · adaptive | 94.24% | 97.76% | .9424 | 96.04% | 95.04% | 470.06 ms |

All four runs returned a prediction for every attempt without recorded runtime errors. Adaptive localization coverage was 81.40% on General and 81.20% on DMV. Localization coverage is not bounding-box precision, recall or mAP. The confidence acceptance figures are not automatic gameplay-reward accuracy. GPU latency covers decode through synchronized inference, not full application response time.

### Safe development commands

Use generated fixtures or the frozen `val` split. Choose a new run ID for each repeat.

```bash
python Code/scripts/evaluate_final_model.py \
  --config Code/configs/final_evaluation_v2_standalone_v1.json \
  --synthetic-demo --run-id dev-fixtures-standalone
python Code/scripts/evaluate_final_model.py \
  --config Code/configs/final_evaluation_v2_adaptive_v1.json \
  --synthetic-demo --run-id dev-fixtures-adaptive

OMP_NUM_THREADS=2 python Code/scripts/evaluate_final_model.py \
  --config Code/configs/final_evaluation_v2_standalone_v1.json \
  --split val --run-id dev-val-standalone
OMP_NUM_THREADS=2 python Code/scripts/evaluate_final_model.py \
  --config Code/configs/final_evaluation_v2_adaptive_v1.json \
  --split val --run-id dev-val-adaptive
```

Validation parity with the archived Stage 4 evidence requires the exact documented source/runtime and reference artifacts. After producing the development validation runs above:

```bash
python Code/scripts/verify_final_v2_validation.py \
  --standalone outputs/final_evaluation/dev-val-standalone/val \
  --adaptive outputs/final_evaluation/dev-val-adaptive/val \
  --output outputs/final_evaluation/dev-validation-parity.json
```

See the [parity procedure](docs/final_evaluation.md#development-execution-and-archive-parity) for the required archived reference evidence.

### Sealed formal runs

> [!WARNING]
> The four authorized formal runs are complete. Do not rerun the commands below as routine development. Any new held-out inference requires separate authorization, matching frozen source/runtime and a new run ID. Existing output directories are protected against overwriting.

<details>
<summary><b>Historical execution commands (record of completed runs)</b></summary>

```bash
OMP_NUM_THREADS=2 /home/ubuntu/dl-venv/bin/python Code/scripts/evaluate_final_model.py \
  --config Code/configs/final_evaluation_v2_standalone_v1.json --split test --confirm-held-out test
OMP_NUM_THREADS=2 /home/ubuntu/dl-venv/bin/python Code/scripts/evaluate_final_model.py \
  --config Code/configs/final_evaluation_v2_adaptive_v1.json --split test --confirm-held-out test
OMP_NUM_THREADS=2 /home/ubuntu/dl-venv/bin/python Code/scripts/evaluate_final_model.py \
  --config Code/configs/final_evaluation_v2_standalone_v1.json --split dmv_test --confirm-held-out dmv_test
OMP_NUM_THREADS=2 /home/ubuntu/dl-venv/bin/python Code/scripts/evaluate_final_model.py \
  --config Code/configs/final_evaluation_v2_adaptive_v1.json --split dmv_test --confirm-held-out dmv_test
```

</details>

Existing formal archives can be compared offline without new inference. The following reads sealed evaluation outputs and writes fresh comparison directories:

<details>
<summary><b>Regional and paired comparison commands</b></summary>

```bash
base=outputs/final_evaluation
python Code/scripts/compare_final_evaluations.py \
  --general "$base/v2-standalone-formal-v1-test/test" \
  --dmv "$base/v2-standalone-formal-v1-dmv_test/dmv_test" \
  --output-dir "$base/repro-standalone-regional"
python Code/scripts/compare_final_evaluations.py \
  --general "$base/v2-adaptive-formal-v1-test/test" \
  --dmv "$base/v2-adaptive-formal-v1-dmv_test/dmv_test" \
  --output-dir "$base/repro-adaptive-regional"
python Code/scripts/compare_final_evaluations.py \
  --standalone "$base/v2-standalone-formal-v1-test/test" \
  --adaptive "$base/v2-adaptive-formal-v1-test/test" \
  --output-dir "$base/repro-general-matched"
python Code/scripts/compare_final_evaluations.py \
  --standalone "$base/v2-standalone-formal-v1-dmv_test/dmv_test" \
  --adaptive "$base/v2-adaptive-formal-v1-dmv_test/dmv_test" \
  --output-dir "$base/repro-dmv-matched"
```

</details>

Legacy `classifier` and `pipeline` evaluation modes remain available for historical reproduction; see the [legacy workflow](docs/final_evaluation.md#legacy-issue-21-workflow).

[Formal report and artifact index](docs/stage5b_final_report.md) · [Evaluation protocol](docs/final_evaluation.md) · [Per-class metrics](docs/results/wildquest_v2_formal_v1/per_class.csv) · [Calibration bins](docs/results/wildquest_v2_formal_v1/calibration_bins.csv)

## Observations and XP

The journal stores localized observations and verification decisions in SQLite. First verified species discoveries earn 100 XP, new encounters earn 10 XP, and repeated encounters earn zero. Default encounter matching uses the same user and species within six hours and 500 m, or time alone if GPS is unavailable. Positive new-encounter rewards are capped at three per species per UTC day.

The application distinguishes automatic model acceptance from human review. The original suggested species is retained, while the accepted species determines collection and reward outcomes. Immutable requests and atomic writes prevent duplicate XP. Local review is not authenticated expert validation.

```bash
python -m unittest Code/tests/test_observations.py Code/tests/test_gamification.py -v
```

[Observation service API](docs/observation_system.md) · [Gamification configuration](configs/gamification.json) · [Application session storage](docs/app_integration.md)

## Tests and integrity checks

Run the full regression suite in the CPU CI environment without AWS credentials, real model files, raw photographs or a GPU:

```bash
python Code/scripts/check_environment.py --profile cpu-ci
python Code/scripts/check_repository.py --check-python
python -m unittest discover -s Code/tests -v
git diff --check
git diff --cached --check
```

Targeted checks:

```bash
python -m unittest discover -s Code/tests -p test_detection.py -v
python -m unittest discover -s Code/tests -p test_inference.py -v
python -m unittest discover -s Code/tests -p test_cv_pipeline_validation.py -v
python -m unittest Code.tests.test_final_evaluation -v
```

For the documented GPU environment, use `python Code/scripts/check_environment.py --profile gpu` instead. The release verification recorded 467 passing A10G regression tests and 466 passing CPU tests with one CUDA-only test skipped. These are historical release results, not a guarantee for a modified checkout. [Release verification](docs/issue31_pr_summary.md)

## Components

```text
Code/
├── configs/                         # Frozen taxonomy, data and experiment policies
├── scripts/                         # Training, inference, evaluation and integrity CLIs
├── src/wildquest/
│   ├── classifier/                  # Shared backbones, preprocessing and training
│   ├── detection/                   # MegaDetector, crop geometry and alternative detector
│   ├── inference/                   # Legacy and production V2 inference
│   ├── evaluation/                  # Metrics, validation and formal reporting
│   ├── observations/                # SQLite records and persistence
│   └── gamification/                # Encounter and XP rules
├── experiments/classifier_improvement/  # Candidate training and independent review
├── tests/                           # Automated regression checks
└── docs/                            # Reproduction guides and recorded results
app/                                 # Streamlit UI and persistent identification sessions
```

| Guide | Contents |
| :-- | :-- |
| [Application setup](docs/app_setup.md) | Demo, CPU/CUDA deployment, artifact paths, SSH tunnel |
| [Reproducibility](docs/reproducibility.md) | Environments, dependencies, integrity checks |
| [Adaptive CV](docs/cv_pipeline_improvement.md) | Routing, fusion, calibration and historical experiments |
| [Final evaluation](docs/final_evaluation.md) | Frozen protocols, authorization and comparisons |
| [Final report](docs/stage5b_final_report.md) | Held-out metrics, limitations and archive paths |
| [Submission checklist](docs/submission_checklist.md) | Release and course deliverables |
| [Attributions](docs/attributions.md) | External models, libraries and dataset licensing |

Keep raw images, weights, databases, credentials and generated outputs outside Git. Start from an assigned issue, branch from `main`, and submit a scoped pull request. Preserve the frozen dataset and class ordering. Follow the root [contribution instructions](../README.md#contributing).
