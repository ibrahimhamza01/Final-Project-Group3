# WildQuest — Code

This directory contains WildQuest's implementation, configurations, and tests.

Run all commands from the **repository root**.

## Environment

Development and GPU training use the course-provided `dl-venv` on AWS EC2.

Follow the [CPU installation sequence and environment profiles](docs/reproducibility.md) for the full test stack. If you plan to run the classifier or training on CUDA, install the compatible PyTorch and torchvision CUDA builds first. For CUDA detection, follow the [CUDA detector setup](docs/inference_pipeline.md#cuda-detector) to select the GPU detector packages from the same dependency setup.

The dataset downloader requires AWS CLI v2 and read access to the team's S3 bucket.

## Execution Order

Training is optional for application use. For an artifact-free demo or real application startup, use the [app setup guide](docs/app_setup.md). Run the following full dataset acquisition and verification steps only with separate authorization. Both commands inspect local image bytes across all four splits. For ordinary development, use the approved train/validation files already provisioned by the team, or use synthetic fixtures.

**1. Download the dataset**

```bash
python Code/scripts/get_dataset.py
```

Downloads the frozen 25,000-image dataset into `data/raw/images/`.

**2. Verify dataset integrity**

```bash
python Code/scripts/get_dataset.py --verify-only
```

**3. Run tests**

```bash
python -m unittest discover -s Code/tests -v
```

**4. Smoke-test the classifier**

```bash
python Code/scripts/train_classifier.py --smoke-test
```

**5. Train EfficientNet-B0**

```bash
python Code/scripts/train_classifier.py
```

Training settings are defined in `Code/configs/train_efficientnet_b0.json`.

**6. Analyze the saved classifier on validation images**

```bash
python Code/scripts/analyze_validation.py
```

The script reads the frozen `val` split and requires a trained checkpoint with the matching manifest hash and class mapping. Its default checkpoint is `outputs/baselines/efficientnet_b0_v1/best.pt`. Use `--checkpoint outputs/efficientnet_b0/best.pt` for a checkpoint produced under the default training settings.

The default device is CUDA. Pass `--device cpu` to run on CPU. The defaults are `--batch-size 64` and `--num-workers 2`. Reports go to `outputs/analysis/efficientnet_b0_v1/validation/` unless you pass `--output-dir`. The script writes top-1 and top-3 accuracy, cross-entropy, and macro metrics to `summary.json`. It also writes `per_class.csv`, `confusion_matrix.csv`, `confusion_matrix.png`, and `mistakes.csv`.

**7. Predict species in a photograph**

```bash
python Code/scripts/predict_image.py \
  --image data/raw/images/train/02/18592269.jpg \
  --model-bundle outputs/detection/models/sparrow-zoo-0.33.0/MDV6-yolov10-e
```

Use the local path to your unpacked MegaDetector bundle. The command defaults to CPU inference and writes one JSON result with a box and Top-3 species predictions for each detected animal. See the [integrated inference guide](docs/inference_pipeline.md) for environment setup, CUDA options, and exit codes.

## CV Pipeline Validation

Compare full-image EfficientNet-B0 recognition with MegaDetector crops on the frozen validation split. The experiment verifies only selected validation image files and writes paired predictions, failure-aware metrics, latency, and review examples to a fresh directory under `outputs/cv_validation/`.

See the [CV pipeline validation guide](docs/cv_pipeline_validation.md) for GPU and CPU commands, the experiment protocol, and measured results.

## V2 inference backend

Streamlit and the CLI use the shared V2 pipeline with the approved ConvNeXt-Small 384 checkpoint.
Photo Identification classifies gallery images without a detector and stores suggestions outside the journal.
Wildlife Discovery uses MegaDetector V6 and the adaptive policy. Open Review to approve, correct or
reject a pending animal observation. Eligible approvals update the collection and XP ledger using
the verified species. [Run the app](docs/app_setup.md)

```bash
python Code/scripts/predict_image_v2.py --config Code/configs/identification_v2.json --image path/to/photo.jpg
python Code/scripts/predict_image_v2.py --config Code/configs/inference_v2.json --image path/to/photo.jpg
```

The selected configs default to CUDA. Use `--device cpu` with the CPU runtime
and the same local artifacts. The previous C1 and original EfficientNet-B0
policies are available through the `*_v2_efficientnet.json` configurations.
The authorized V2 held-out evaluation is complete. [Final held-out results](docs/stage5b_final_report.md)
[Artifact setup, rollback, and validation commands](docs/cv_pipeline_improvement.md#v2-runtime)

## Standalone Model Evaluation

Evaluate saved classifier predictions with Python and Pillow. This workflow runs offline with a prediction CSV and the frozen class mapping.

```bash
python Code/scripts/evaluate_predictions.py \
  --predictions path/to/predictions.csv \
  --output-dir outputs/evaluation/example
```

See the [model evaluation guide](docs/model_evaluation.md) for the CSV contract, metric definitions, report formats, and a synthetic example.

## Final Held-Out Evaluation

The final runner supports detector-free V2 identification, live adaptive V2 and the historical EfficientNet modes. Use `val` or synthetic fixtures for development. The authorized V2 configurations and their completed General and DMV archives are documented below. Formal invocations verify the canonical manifest, class mapping, model provenance and each selected image, require explicit split confirmation and refuse to overwrite a run.

```bash
python Code/scripts/evaluate_final_model.py --synthetic-demo
python -m unittest Code.tests.test_final_evaluation -v
```

See the [final evaluation guide](docs/final_evaluation.md) for commands, lifecycle and comparison rules, and the [final report](docs/stage5b_final_report.md) for aggregate evidence and archive paths. The legacy `classifier` and `pipeline` modes remain available for historical reproduction.

## Observations and XP

Record classified animals in SQLite, build each user's species collection, and award XP with encounter deduplication. Standard library only; rules live in `Code/configs/gamification.json`.

```bash
python -m unittest Code/tests/test_observations.py Code/tests/test_gamification.py -v
```

See the [observation system guide](docs/observation_system.md) for the event format, XP and encounter rules, and the service API.

## Standalone Animal Detection

MegaDetector locates animals and saves bounding boxes and crops. Follow the [animal detection guide](docs/animal_detection.md) to set up the separate CPU runtime and define `detector_python` and `detector_bundle`. Choose a new run directory under `outputs/detection/` each time.

```bash
"$detector_python" Code/scripts/test_detector.py \
  --image data/raw/images/train/02/18592269.jpg \
  --model-bundle "$detector_bundle" \
  --output-dir outputs/detection/single-photo
```

## Components

- [EfficientNet classifier](src/wildquest/classifier/README.md) — Architecture, transfer learning, training configuration, and results.
- `scripts/get_dataset.py` — Dataset downloading, integrity verification, and repair.

## Dataset and Reproducibility

Authorized team members obtain dataset access through the existing course AWS setup. The downloader defaults to the team S3 prefix declared in `scripts/get_dataset.py`; it accepts `WILDQUEST_DATASET_URI` or `--source` for an authorized mirror. The checkpoint is distributed by the team as described in the [app setup guide](docs/app_setup.md), and the model-zoo bundle is retrieved and checked using the [detector guide](docs/animal_detection.md).

The dataset is frozen using `Code/configs/dataset_manifest.csv` and `class_mapping.json`. Do not change the existing split assignments or class IDs.

Training uses only the `train` and `val` splits. The general and DMV test splits are reserved for final evaluation.

The dataset contains licensed iNaturalist photos from the October 27, 2026 Open Dataset snapshot. Preserve source and license metadata; CC-BY redistribution requires appropriate attribution. DMV coverage uses an approximate geographic bounding box.

Local datasets and model outputs are excluded from Git. Do not commit raw images, checkpoints, or credentials.
