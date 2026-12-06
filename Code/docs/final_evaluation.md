# Final Held-Out Model Evaluation (Issue #21)

The framework evaluates WildQuest's classifier on the frozen validation split and is ready to run the General and DMV test protocols once the team selects and freezes the final model. The shipped configuration is unfrozen. Development uses validation images, synthetic fixtures, or imported prediction records. Held-out results are reserved for reporting after model and threshold selection.

The current formal modes are the legacy standalone classifier and crop
pipeline. V2 validation is available separately on the development split.
[Requirements for formal V2 support](cv_pipeline_improvement.md#subsequent-v2-final-evaluation)

## Setup

Run commands from the repository root with the dependencies in `Code/requirements.txt`. Dataset-backed runs need the local checkpoint, the frozen class mapping, the manifest and its adjacent checksum record, and the requested split under `data/raw/images/`. The classifier uses the existing EfficientNet-B0 model builder and `image_transforms("val")`. See the [dataset setup](../README.md) and [prediction CSV contract](model_evaluation.md).

Legacy pipeline mode also needs a supported MegaDetector ONNX bundle and the SPARROW-Engine runtime. Set `pipeline.detector_bundle` in the config. A training `history.csv` is optional and can be passed with `--training-history` for training curves. See the [detector setup](animal_detection.md).

## Development reproduction

The baseline commands below reflect the PR #25 verification environment. Use new run IDs or a fresh directory under `outputs/` when repeating them.

```bash
python Code/scripts/evaluate_final_model.py \
  --synthetic-demo --run-id pr25-hardened-synthetic

python Code/scripts/evaluate_final_model.py \
  --split val --device cpu --num-workers 0 --limit 100 \
  --output-root outputs/final_evaluation/pr25-final \
  --run-id pr25-hardened-validation-smoke

python Code/scripts/evaluate_final_model.py \
  --split val --device cpu --num-workers 0 \
  --output-root outputs/final_evaluation/pr25-final \
  --run-id pr25-hardened-validation-full

python -m unittest Code.tests.test_final_evaluation -v
python -m unittest discover -s Code/tests -v
```

For a development comparison, use two independently generated fixtures:

```bash
python - <<'PY'
import json
from pathlib import Path

config = json.loads(Path("Code/configs/final_evaluation.json").read_text())
config["seed"] = 43
Path("/tmp/pr25-synthetic-replicate.json").write_text(json.dumps(config))
PY

python Code/scripts/evaluate_final_model.py \
  --synthetic-demo --output-root outputs/final_evaluation/pr25-synthetic-verified \
  --run-id pr25-hardened-synthetic

python Code/scripts/evaluate_final_model.py \
  --synthetic-demo --config /tmp/pr25-synthetic-replicate.json \
  --output-root outputs/final_evaluation/pr25-synthetic-verified \
  --run-id pr25-hardened-synthetic-replicate

python Code/scripts/compare_final_evaluations.py \
  --general outputs/final_evaluation/pr25-synthetic-verified/pr25-hardened-synthetic/synthetic \
  --dmv outputs/final_evaluation/pr25-synthetic-verified/pr25-hardened-synthetic-replicate/synthetic \
  --output-dir outputs/final_evaluation/pr25-synthetic-verified/pr25-hardened-synthetic-comparison
```

Re-score a final-evaluation CSV with `--from-predictions` and pass its accompanying `--failures` file if available. Every input row needs an explicit split and sample ID. The historical confidence-analysis CSV requires an explicit `split` column before it can be used here. Imported runs describe only the supplied records. Original population coverage, completeness, model identity, timing, and inference provenance are unverified. A missing supplied failure path is an error. An omitted failure file leaves the attempted denominator limited to the records supplied. Imported held-out records require the matching split confirmation and remain ineligible for formal comparison.

### Generated all-failure smoke test

This creates three temporary invalid input fixtures, records their input-stage errors through the classifier runner, and exercises the CLI's report and exit code. The placeholder model receives zero images.

```bash
PYTHONPATH=Code/src python - <<'PY'
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from wildquest.evaluation.final_runner import Sample, run_classifier, write_prediction_files

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    samples = [Sample(f"fixture-{i}", "val", f"{i}.jpg", i) for i in range(3)]
    for sample in samples:
        (root / sample.local_path).write_bytes(b"generated invalid JPEG fixture")
    rows, failures = run_classifier(samples, torch.nn.Identity(), torch.device("cpu"),
                                    root=root, batch_size=2, num_workers=0, seed=42)
    predictions, failed = write_prediction_files(root, rows, failures, "val")
    result = subprocess.run([sys.executable, "Code/scripts/evaluate_final_model.py",
                             "--from-predictions", str(predictions), "--failures", str(failed),
                             "--output-root", "outputs/final_evaluation/pr25-final",
                             "--run-id", "pr25-hardened-all-failed"], check=False)
    assert result.returncode == 3
PY
```

## Authorization, integrity and protocol freeze

Every dataset-backed run needs an adjacent `<manifest stem>.sha256` record. It must contain one SHA-256 entry naming the manifest. Selection reads the verified bytes and validates the chosen split's IDs, class IDs, scientific names, paths, and expected image hashes. The frozen mapping must contain both directions of the same 25-species mapping. The checkpoint must contain that mapping and the verified manifest hash.

Only the selected image population is opened. After authorization, every selected image must be a regular file at the precise split, class and photo path named in the manifest. The runner checks every path component without following symlinks, including at the moment of use. Regular hard-linked files are accepted when they are at the expected path and their bytes match. A preflight checks the entire selection before the first image is decoded for inference. Inference and example figures then use verified bytes from protected reads. Any preflight mismatch stops inference and appears in `integrity_report.json` with the sample ID, path and reason.

Formal test execution requires these additional protections:

- An explicit `--confirm-held-out <split>`, with the exact requested split, plus a configured run ID and `final_model_selected: true`.
- A recorded checkpoint hash and a `frozen_protocol` object matching the actual run. The protocol records the evaluation mode and version, classifier architecture, checkpoint, manifest and class-mapping hashes, preprocessing, confidence policy, primary detection rule, detector identity/version/hashes/settings where applicable, device, packages, numerical precision, batch size, worker count, and random settings. Use an explicit `cpu` or `cuda:N`.
- The complete canonical population. General has 2,500 photos and DMV has 1,250, each across all 25 classes. Expected sample IDs, paths, and per-class support come from the canonical frozen manifest. A formal run rejects `--limit`.
- Scientific settings come from the frozen config. CLI flags such as `--mode`, `--device`, `--batch-size`, `--num-workers` and `--review-threshold` are development overrides. `--output-root`, `--no-figures` and `--training-history` control artifact location or presentation.

### Formal evaluation checklist

1. Select the model, mode and confidence policy on validation. Keep a stable copy of the selected checkpoint and record its SHA-256 in a separate formal config based on `Code/configs/final_evaluation.json`.
2. Run a validation dry run with that config, including the intended detector bundle and device if applicable. Copy the dry run's `evaluation_protocol` from `evaluation_metadata.json` into the formal config as `frozen_protocol`. Set the formal `run_id` and `final_model_selected: true`. Record the config and code revision with the team.
3. After separate authorization, use the same frozen config for each split. Each invocation verifies only its authorized selection.
4. Confirm both runs reached `completed`, review `integrity_report.json`, `failed_samples.csv` and the selected inventory, then run the comparison. Preserve the full output directories and record the effective config hashes with the results.

Future formal commands after authorization:

```bash
python Code/scripts/evaluate_final_model.py --config outputs/final-protocol.json \
  --split test --confirm-held-out test
python Code/scripts/evaluate_final_model.py --config outputs/final-protocol.json \
  --split dmv_test --confirm-held-out dmv_test
python Code/scripts/compare_final_evaluations.py \
  --general outputs/final_evaluation/<run_id>/test \
  --dmv outputs/final_evaluation/<run_id>/dmv_test
```

## Lifecycle and output files

Results go to `<output_root>/<run_id>/<split>/` inside the Git-ignored `outputs/` tree. The CLI refuses to reuse an existing result directory. With no development run ID, it uses a UTC timestamp.

| Artifact | Purpose |
|---|---|
| `run_status.json` | Lifecycle state and output inventory. Completion is recorded after the reports and metadata are written |
| `evaluation_metadata.json` | Origin, population provenance, run ID and split, Git revision and dirty flag, command, artifact identities, checkpoint training metadata, effective configuration hash, runtime and output inventory |
| `selected_samples.csv` | All selected IDs, splits, labels, paths and available provenance. Dataset-backed runs include each expected file hash |
| `integrity_report.json` | Dataset preflight status, model and dataset hashes, selected and verified counts, and actionable integrity errors |
| `predictions.csv` | Successful species predictions. Standalone mode exports `prob_0` through `prob_24`, in frozen class-ID order, plus logits-based loss and available latency |
| `failed_samples.csv` | Every unavailable species prediction, including the sample ID and true class, processing status, stage, error type, and details |
| `summary.json`, `report.md` | Counts, provenance, metrics and their denominators |
| `per_class.csv`, `confusion_matrix.csv` | Conditional class metrics and confusion counts |
| `all_attempt_per_class.csv`, `all_attempt_confusion_matrix.csv` | Failure-aware metrics and counts, with an unavailable-prediction column in the matrix |
| `pipeline_outcomes.csv` | Legacy pipeline details for every attempt, including indexed stage errors, even on partial successes |

A run starts as `running`. The runner flushes inference outcomes as each batch or pipeline request completes. A caught interruption records `interrupted` and `RUN_INTERRUPTED.txt`. A process killed before finalization can leave a `running` marker and partial artifacts. Both states are incomplete for comparison.

| Exit | Explanation |
|---:|---|
| 0 | Completed with at least one species prediction and every attempt reconciled |
| 2 | Authorization, integrity, configuration, or execution error. A started run keeps a failed status, diagnostic record, and available artifacts |
| 3 | The run recorded outcomes for the entire selection and produced zero species predictions |
| 130 | Interrupted |

Exit 3 preserves a header-only predictions CSV, all unavailable records, the inventory, and a summary with zero successful predictions. Conditional metrics are unavailable. Defined all-attempt scores are zero. Confusion and confidence plots require at least one species prediction. If every pipeline request validly returns no qualifying detection, the status is `completed_without_predictions` with zero infrastructure errors. With infrastructure failures and zero predictions, the status is `failed` and `RUN_FAILED.txt` records the reason. Neither status qualifies for formal comparison.

## Metrics and figures

| Metric | Denominator |
|---|---|
| Conditional Top-1 and Top-3 | Successful predictions. Top-3 requires full probabilities or known ranked output |
| All-attempt Top-1 and Top-3 recognition | Every attempted image, with unavailable predictions contributing no hits. Top-3 requires a ranked export |
| Conditional precision and recall | Precision uses predictions of the species. Recall uses successfully predicted images whose true label is the species |
| All-attempt precision and recall | Precision still uses predictions of the species. Recall uses all attempted images of the true species |
| Conditional and all-attempt macro F1 | Equal weight for each of the 25 frozen species. An undefined class ratio contributes zero when a population is scored |
| Conditional weighted F1 | Per-class F1 weighted by successfully predicted support |
| Cross-entropy | Mean over successful predictions. Labels identify measured logits, synthetic probability-derived values, values derived from exported probabilities clamped at 1e-12, or supplied CSV values of unverified origin |
| Confidence and optional review threshold | Confidence reports and accepted/review accuracy use predictions with confidence. The threshold report also gives accepted coverage over attempts |

An unavailable prediction adds one true-class support and one false negative, with no predicted species. Failure counts are available by class and stage. The compatibility fields `top1_accuracy`, `top3_accuracy` and `macro_f1` are conditional. `accuracy_over_attempted` aliases all-attempt Top-1.

The 95% percentile bootstrap labels intervals as conditional or all-attempt. It resamples individual photographs. Multiple photographs from the same iNaturalist observation can be correlated, so these intervals may be too narrow. Use an observation-level analysis before interpreting these intervals as accounting for that dependence. The comparison interval resamples the two successful-prediction populations independently and labels the differences as conditional.

Standalone classifier timing is amortized per image over each batch's device transfer and forward pass. It excludes decoding and preprocessing and does not measure a standalone service request. `standalone_request_latency_ms` is unavailable here. Legacy pipeline timing covers decoding, detection, and crop classification per attempt, with integrity hashing excluded. It includes attempts with no detection or processing errors. Synthetic timings are generated fixture values. Imported timings have unverified measurement scope.

Conditional plots include the confusion matrix, per-class scores, strongest and weakest classes, top confusions and confidence histogram. Pipeline and classifier latency histograms use the same population and measurement labels as their summaries. `--no-figures` omits PNGs. Image examples require a successful dataset-backed prediction and are selected deterministically. Correct examples cycle through classes in ID order, taking their highest-confidence predictions first. Incorrect examples prioritize confidence and distinct confusion pairs. Example CSVs preserve available photo and observer IDs, license, source photo URL, source snapshot, and observation ID. Figures include a compact attribution label. Use the source metadata to attribute any reproduced photo.

## Legacy detector and crop classifier

In development, `--mode pipeline` runs MegaDetector followed by the legacy crop classifier. Choose pipeline mode in the config for any formal execution. A primary detection is selected from crops that were successfully classified. The ordering is highest detector confidence, then largest crop box area, then earliest detector output. If a higher-confidence crop fails, the next eligible crop can be selected. Ground truth is used only to score the chosen prediction.

`primary_detection_index` is the zero-based position in the detection list returned to the pipeline, when that position is available. `primary_classified_index` is the position among successful crop predictions. Pipeline exports include the actual three class IDs and their corresponding probabilities. The legacy classifier on this branch supplies only Top-3 probabilities.

Pipeline coverage counts images with one or more qualifying animal detections over all attempts. Classification success coverage counts images with a species prediction over all attempts. Conditional classification accuracy uses successfully classified images. End-to-end recognition uses every attempt. The outcomes distinguish correct predictions, wrong predictions, no detection, input errors, detector errors, and crop/classifier errors. These are image-level measures. Object-level recall and detector mAP require box annotations.

**WildQuest V2 integration:** The selected adaptive backend will require a separate evaluation mode or extension once its branches are merged and its inference policy is frozen. The pipeline described here measures the legacy detector and crop classifier.

## General versus DMV comparison

A formal comparison requires the completed General result first and the completed DMV result second. The tool checks the lifecycle state, required outputs and metadata, image-integrity reports, canonical inventory, and reconciled sample outcomes. It requires matching mode, model architecture and checkpoint hash, frozen manifest and mapping hashes, preprocessing, confidence policy, runtime, and detector artifacts/settings where applicable. The frozen protocol also controls formal comparison bootstrap settings.

Development comparisons of synthetic and validation-derived results are labeled in the CLI and reports. `--allow-different-models` permits an explicitly experimental cross-model or cross-protocol comparison in development. Formal comparison keeps the same compatibility requirements.

The comparison reports each split separately. Deltas are DMV minus General for formal runs and second minus first for development. Per-species scores and supports use all attempts. The confusion table selects pairs that appear in either Top-15 and looks up their actual counts in both full matrices. It records which Top-15 lists contain each pair. The DMV split has less support per species than General.

## PR #25 verification

| Run | Attempted | Predicted | Correct | Conditional Top-1 / Top-3 | All-attempt Top-1 / Top-3 | Conditional / all-attempt macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Synthetic, seed 42 | 500 | 498 | 401 | 80.52% / 98.19% | 80.20% / 97.80% | 0.8040 / 0.8024 |
| Synthetic, seed 43 | 500 | 498 | 405 | 81.33% / 98.59% | 81.00% / 98.20% | 0.8125 / 0.8109 |
| Validation CPU smoke | 100 | 100 | 89 | 89.00% / 98.00% | 89.00% / 98.00% | 0.0377 / 0.0377 |
| Full validation CPU | 2,500 | 2,500 | 2,050 | 82.00% / 92.84% | 82.00% / 92.84% | 0.8205 / 0.8205 |
| Generated all-input-failure smoke | 3 | 0 | 0 | unavailable | 0.00% / 0.00% | unavailable / 0.0000 |

The 100-image smoke selection contains one species because the manifest is ordered by class. It checks execution and integrity. Full validation verified all 2,500 selected image hashes, covered all 25 species with 100 photos each, and reconciled every prediction. The confidence-analysis guide reports a historical baseline of 82.00%. The local historical prediction export scores 81.96% (2,049 correct) on the same labeled IDs. Two Top-1 labels changed, yielding one additional correct prediction and one different misidentification. The largest absolute class-probability difference is about 0.01025. The current run used CPU without autocast, the shared validation transform, and batches of 64. The historical CSV lacks the runtime provenance needed to isolate the cause of the numerical differences. The checkpoint's stored training-time validation accuracy is 82.04%.

CUDA was unavailable in this environment. The reproduced CPU commands use zero loader workers because the sandbox blocked PyTorch worker sockets. The two synthetic runs compared successfully as development fixtures, with separate scores. The all-failure CLI returned 3 and preserved the inventory, errors and failed state. Formal authorization and comparison were tested with fixtures. Held-out images were never accessed during development.

The focused suite passed 63 tests, and the full regression suite passed 247. Both suites had zero failures, errors, and skips.
