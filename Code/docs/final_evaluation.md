# Final Held-Out Model Evaluation (Issue #21)

This framework measures the final selected classifier on the untouched **general test** (2,500 images) and **DMV test** (1,250 images) splits. It produces the numbers, figures, failure analyses, and reproducibility records for the final report.

It was built and tested **without reading a single held-out image**. Development uses the validation split or synthetic fixtures. Formal held-out runs are a separate, later milestone, covered by the [checklist](#formal-evaluation-checklist) below.

> **Held-out results must never be used for tuning, retraining, model selection, or choosing a confidence threshold.** Run each held-out split once, after everything is frozen.

## Components

| File | Purpose |
|---|---|
| `Code/scripts/evaluate_final_model.py` | CLI: evaluate one split (classifier or full CV pipeline), or re-score an existing `predictions.csv` |
| `Code/scripts/compare_final_evaluations.py` | CLI: General vs DMV side-by-side comparison |
| `Code/src/wildquest/evaluation/final_runner.py` | Config, held-out protection, manifest loading, inference, prediction export, metadata |
| `Code/src/wildquest/evaluation/final_reporting.py` | Metrics, threshold reporting, error analysis, example selection, comparison |
| `Code/src/wildquest/evaluation/final_plots.py` | Report-ready matplotlib figures (200 dpi) |
| `Code/configs/final_evaluation.json` | The evaluation configuration that is frozen before a formal run |
| `Code/tests/test_final_evaluation.py` | Tests using synthetic data, mock models, and temporary files |

### Reused from earlier issues

| Existing component | Used for |
|---|---|
| `classifier.model.build_model` | Building EfficientNet-B0 from the checkpoint |
| `classifier.dataset.image_transforms("val")` | Preprocessing, identical to validation and to `EfficientNetClassifier` |
| `evaluation.predictions.read_predictions` | Validating every `predictions.csv` (the #6 contract) |
| `evaluation.metrics.evaluate_predictions` / `confusion_metrics` | Accuracy, top-3, per-class P/R/F1, macro averages, confusion matrix |
| `evaluation.reporting` | Labeled confusion matrix CSV and PNG |
| `inference.InferencePipeline`, `EfficientNetClassifier`, `MegaDetector` | Pipeline mode |

No new metric framework or training code was added.

`WildlifeDataset` still refuses test splits. Held-out images can only be loaded through `load_split_samples`, which requires a `SplitAuthorization` that only `authorize_split()` can create.

## Setup and required artifacts

Run all commands from the repository root with the dependencies in `Code/requirements.txt`.

| Artifact | Needed for |
|---|---|
| Classifier checkpoint (`best.pt` from `train_classifier.py`) | Classifier and pipeline modes. Its `class_mapping` and `manifest_sha256` must match the frozen files |
| Images under `data/raw/images/<split>/` (`get_dataset.py`) | Classifier and pipeline modes |
| MegaDetector bundle, set in `pipeline.detector_bundle` (see `animal_detection.md`) | Pipeline mode only |
| `history.csv` from training | Optional: training curves |

The synthetic demo and `--from-predictions` mode need no model or images.

## Development workflow

```bash
# Synthetic demo: generated predictions, no data needed (split "synthetic")
python Code/scripts/evaluate_final_model.py --synthetic-demo

# Validation split with the current checkpoint (allowed during development)
python Code/scripts/evaluate_final_model.py --split val --device cpu

# Quick check on the first 50 validation images
python Code/scripts/evaluate_final_model.py --split val --limit 50 --run-id dev-quick

# Re-score an existing predictions CSV (e.g. from export_validation_predictions.py)
python Code/scripts/evaluate_final_model.py --split val \
  --from-predictions outputs/confidence_analysis/val_predictions.csv --run-id dev-rescore

# Compare two development runs
python Code/scripts/compare_final_evaluations.py \
  --general outputs/final_evaluation/dev-a/synthetic --dmv outputs/final_evaluation/dev-b/synthetic \
  --output-dir outputs/final_evaluation/dev-comparison

# Tests
python -m unittest Code/tests/test_final_evaluation.py -v
```

### Useful options

| Option | Effect |
|---|---|
| `--run-id`, `--output-root` | Where results go |
| `--checkpoint`, `--manifest`, `--class-mapping` | Override the config's inputs (not allowed for held-out runs) |
| `--device`, `--batch-size`, `--num-workers` | Runtime settings |
| `--review-threshold` | Report a supplied confidence threshold |
| `--mode pipeline` | Evaluate the full detector + classifier pipeline |
| `--training-history history.csv` | Add training curves |
| `--no-figures` | Skip the matplotlib figures |

Without `--run-id`, development runs are named `dev-<UTC timestamp>`.

## Test-set protection

A held-out run (`--split test` or `--split dmv_test`) is refused unless **all** of these hold:

1. **Confirmation:** `--confirm-held-out <split>` is passed, repeating the split name exactly.
2. **Model selected:** `final_model_selected` is `true` in `final_evaluation.json`.
3. **Run ID set:** `run_id` is set in the config.
4. **Checkpoint frozen:** `checkpoint_sha256` is recorded in the config and equals the SHA-256 of the checkpoint being evaluated.
5. **No overrides:** none of the frozen fields is overridden on the command line. The frozen fields are `run_id`, `checkpoint`, `checkpoint_sha256`, `manifest`, `class_mapping`, `review_threshold` and `pipeline`. Runtime-only options (`--device`, `--batch-size`, `--num-workers`) are allowed and are recorded.
6. **No subsets:** `--limit` is not used.

Every run also checks:

- **Manifest:** the SHA-256 must match `dataset_manifest.sha256`.
- **Class mapping:** must equal the frozen mapping.
- **Checkpoint:** its `class_mapping` and `manifest_sha256` must match both.

**No mixing of splits:**
- Only the requested split's manifest rows are loaded.
- Every prediction row carries a `split` column, and reports reject rows from any other split.
- Comparisons never pool two splits into one number.

**No overwriting:**
- Results go to `<output_root>/<run_id>/<split>/`, and the directory must not already exist.
- Files are created in exclusive mode, so existing files are never replaced.
- If a run crashes, its directory is kept with a `RUN_FAILED.txt` traceback and is never reused.

`Code/scripts/predict_image.py` also refuses images under the held-out folders. These checks are a safeguard against accidents, not a replacement for the team's evaluation discipline.

## Formal held-out commands

Only after completing the checklist:

```bash
python Code/scripts/evaluate_final_model.py --split test --confirm-held-out test \
  --training-history outputs/<training run>/history.csv
python Code/scripts/evaluate_final_model.py --split dmv_test --confirm-held-out dmv_test
python Code/scripts/compare_final_evaluations.py \
  --general outputs/final_evaluation/<run_id>/test \
  --dmv outputs/final_evaluation/<run_id>/dmv_test
```

For the full CV pipeline, add `--mode pipeline` with `pipeline.detector_bundle` set in the frozen config. Use a separate `run_id` so the two modes are reported separately.

## Prediction export

### `predictions.csv`

One row per successfully evaluated image, following the evaluation-framework contract (`model_evaluation.md`):

| Column(s) | Contents |
|---|---|
| `sample_id` | Unique per row (the iNaturalist `photo_id`) |
| `split`, `local_path` | Where the image comes from |
| `status` | Always `ok` in this file |
| `true_class_id`, `pred_class_id` | Ground truth and prediction |
| `confidence` | Probability of the predicted class |
| `cross_entropy` | From the logits |
| `latency_ms` | Inference time per image |
| `photo_id`, `observer_id`, `license` | For attribution |
| `image_width`, `image_height`, `mean_brightness` | Image-condition proxies |
| `prob_0` … `prob_24` | Probabilities in frozen class-ID order |

Probabilities are written with 9 significant digits, which round-trips float32 exactly.

**Checks before writing a row:**
- the probability vector has 25 finite values in [0, 1] that sum to 1;
- class IDs are valid;
- `pred_class_id` is the highest-probability class, with ties going to the lower ID;
- sample IDs are unique and every row comes from the requested split.

### `failed_samples.csv`

Every image that could not be evaluated: unreadable files, a failed forward pass, or invalid output. Each row has `error_stage`, `error_type` and `error_message`. **Failed samples are never dropped silently.**

## Metrics and denominators

| Count | Meaning |
|---|---|
| **Attempted** | Images in the split |
| **Evaluated** | Successfully predicted images |
| **Failed** | Attempted − evaluated |

All metrics are calculated with the existing framework and stored in `summary.json`:

| Metric | Definition |
|---|---|
| Top-1 accuracy | correct / **evaluated** |
| Accuracy over attempted | correct / **attempted**, where failures count as wrong. Report it whenever failures > 0 |
| Top-3 accuracy | true class among the 3 highest probabilities / evaluated |
| Precision (class c) | correct predictions of c / all predictions of c; 0 if c is never predicted |
| Recall (class c) | correct predictions of c / true images of c; 0 if c has no images |
| F1 (class c) | harmonic mean of precision and recall; 0 if both are 0 |
| Macro F1 / precision / recall | Unweighted mean over **all 25 classes**, as in the existing framework. A class with zero support contributes 0 |
| Weighted F1 | Per-class F1 weighted by support |
| Cross-entropy | Mean −log p(true class), computed from logits (or from probabilities clamped at 1e-12) |
| Bootstrap 95% CI | Percentile interval for accuracy and macro F1 from `bootstrap_resamples` image resamples (seeded) |
| Confidence summary | Mean and median confidence for all, correct, and incorrect predictions |
| Latency | Mean, median, p90, p95 and max ms per image |

In classifier mode, latency is the batch forward-pass time divided by the batch size: model time only, excluding image decoding. In pipeline mode it is the full per-photo time.

### Confidence threshold reporting (optional)

If `review_threshold` is set in the config (or with `--review-threshold` during development), the report shows:

- predictions auto-accepted (confidence ≥ threshold) and marked uncertain, as counts and percentages;
- coverage;
- accuracy of the accepted predictions, and of the uncertain ones;
- overall accuracy before filtering;
- high-confidence incorrect predictions.

The threshold is **only reported, never chosen** here. It must come from the validation-based analysis in #14 (`confidence_analysis.md` recommends 0.90). Without a threshold, all primary metrics are still produced.

## Error analysis

| Output | Contents |
|---|---|
| `per_class.csv` | Support, P/R/F1, false positives and false negatives, the species each class is most often mistaken for, the most common source of its false positives, and mean confidence |
| `summary.json` → `strongest_classes`, `weakest_classes` | Top and bottom 5 species by F1 (ties broken by support, then class ID) |
| `top_confusions.csv` | The 15 most frequent true → predicted pairs, with each pair's share of the true class |
| `mistakes.csv`, `high_confidence_errors.csv` | Every error, most confident first; the second file keeps errors with confidence ≥ `high_confidence` (default 0.90) |
| `condition_analysis.csv` | Accuracy by image short-side resolution, brightness (a mean-luminance proxy), and confidence bin. These are proxies computed from the image, not annotated conditions |
| `examples_correct.csv`, `examples_incorrect.csv` | Deterministic examples with photo attribution (rules below) |

**How examples are chosen:**
- **Correct:** each class's most confident correct image, taking classes in ID order.
- **Incorrect:** the most confident errors, at most one per (true, predicted) pair until every pair is used.
- Ties are broken by `sample_id`. Nothing is random or hand-picked.

When images are available, the matching `.png` contact sheets show each image's true and predicted species and an attribution line: iNaturalist photo ID, observer ID and license. CC-BY images need this attribution wherever they are reproduced.

## Figures (200 dpi PNG, split named in every title)

| Figure | Created when |
|---|---|
| `confusion_matrix.png` | Always: labeled, row-normalized shading, made by the existing #6 renderer |
| `per_class_metrics.png` | Always: precision, recall and F1 per species, sorted by F1 |
| `strongest_weakest.png` | Always: top and bottom 5 species by F1 |
| `top_confusions.png` | Always: the most common misclassification pairs |
| `confidence_histogram.png` | Confidence is available; the supplied threshold is marked if set |
| `latency_histogram.png` | Latency was recorded |
| `training_curves.png` | `--training-history` is given. The figure is built only from that real `history.csv` and is never invented |
| `examples_correct.png`, `examples_incorrect.png` | The images are present |
| `comparison_overall.png`, `comparison_per_class_f1.png` | Comparison output |

## General vs DMV comparison

`compare_final_evaluations.py` reads two result directories and writes `<run_id>/comparison/`:

| Output | Contents |
|---|---|
| `comparison_overall.csv` | Accuracy, top-3, macro, weighted and attempted-based metrics, cross-entropy, and image counts side by side, with differences (DMV − General) |
| `comparison_per_class.csv` | Support, precision, recall and F1 per species in both splits. Species with fewer than 20 images in a split are flagged as unreliable |
| `comparison_confusions.csv` | Confusion pairs in each split's top-15 list, and whether a pair appears in both lists or in only one |
| `comparison_summary.json` | All of the above, plus a bootstrap 95% interval for the accuracy and macro-F1 **differences**. Each split is resampled independently |
| `comparison.md` | Readable tables and factual observations to start the regional-generalization discussion: largest per-species changes, new confusion pairs, whether the interval includes zero |

**What the comparison refuses:**
- comparing a split with itself;
- comparing results from different checkpoints or manifests (unless `--allow-different-models` is passed);
- mixing classifier and pipeline results.

It never computes a pooled General+DMV headline. If the report needs one, compute it separately and justify it. The DMV split has 50 images per species instead of 100, so its per-species numbers are noisier.

## Optional: full CV pipeline mode

`--mode pipeline` runs `InferencePipeline` (MegaDetector + crop classifier) on each photo. This measures the application's pipeline, which is separate from the standalone classifier.

**Primary detection.** Each image has one image-level label, so one detection is chosen per photo: the highest detector confidence, then the larger box, then the earlier detection. Ground truth is never used to pick a detection.

**Outcomes per image** (in `pipeline_outcomes.csv`):

| Outcome | Meaning |
|---|---|
| `recognized` | The primary detection's species is correct |
| `misidentified` | The primary detection's species is wrong |
| `no_detection` | The detector found no animal |
| `input_error` | The image could not be read |
| `detector_error` | The detector failed |
| `crop_or_classifier_error` | Animals were detected but none was classified |

**Metrics** (every attempted image is the denominator):
- detection coverage;
- end-to-end recognition accuracy;
- end-to-end top-3 accuracy;
- classification accuracy given a detection;
- multi-animal images;
- per-species end-to-end recall;
- latency.

`predictions.csv` and the standard per-class metrics cover only classified images, and are labeled as such.

Without box annotations, per-object accuracy and detector mAP are **not** calculated. The team must finalize the detector threshold and the pipeline protocol before any held-out access. Pipeline mode does not depend on the separate CV-validation issue (#20).

## Output structure

```
outputs/final_evaluation/<run_id>/
  test/       predictions.csv  failed_samples.csv  summary.json  report.md  per_class.csv
              confusion_matrix.csv/.png  top_confusions.csv/.png  mistakes.csv
              high_confidence_errors.csv  condition_analysis.csv  examples_*.csv/.png
              per_class_metrics.png  strongest_weakest.png  confidence_histogram.png
              latency_histogram.png  [training_curves.png]  [pipeline_outcomes.csv]
              evaluation_metadata.json
  dmv_test/   (same files)
  comparison/ comparison.md  comparison_*.csv  comparison_summary.json  comparison_*.png
```

`outputs/` is ignored by Git. Commit only compact, team-approved figures or tables for the report, never predictions or images.

## Reproducibility metadata

Each run writes `evaluation_metadata.json`. It records:

- **Code:** Git commit, branch and dirty flag; the exact command.
- **Run:** evaluation date (UTC), run ID, split, held-out confirmation, mode.
- **Model:** classifier architecture, checkpoint path and SHA-256, the checkpoint's training metadata (epoch, stage, validation accuracy/loss, training config, pretrained weights).
- **Data:** manifest path and SHA-256, the full class mapping and its hash, sample counts.
- **Settings:**
  - the preprocessing transform, printed exactly;
  - batch size, workers and seed;
  - confidence threshold and high-confidence cutoff;
  - detector bundle hashes and settings (pipeline mode);
  - the full evaluation config.
- **Environment:** Python, platform, package versions, CPU/GPU device.

Failures are counted in `counts` and listed in `failed_samples.csv`. Inference is deterministic in `eval()` mode, and the seed fixes the bootstrap and any library randomness.

## Error handling

| Situation | Behavior |
|---|---|
| Unreadable or corrupt image | Recorded in `failed_samples.csv` (stage `input`); the run continues |
| Forward pass fails or returns invalid logits | The whole batch is recorded as failed (stage `classifier`) |
| Invalid probability vector | Recorded as failed (stage `validation`) |
| Every image fails | The run stops with an error; nothing is reported as a result |
| Config, compatibility or protection error | Exit code 2 with a message, before any image is read |
| Crash mid-run | `RUN_FAILED.txt` with the traceback; the directory is never reused |

## Using the results in the final report

1. Report general and DMV results **separately**. For each, give attempted/evaluated/failed counts, accuracy with its bootstrap CI, macro F1, weighted F1, and top-3.
2. State the denominators. If any image failed, also give accuracy over attempted.
3. Use the labeled confusion matrix, per-species chart, strongest/weakest chart, and top-confusions chart. Name the split in every caption.
4. Discuss regional generalization from `comparison.md`. Consider whether the difference's interval includes zero, which species change most, and which confusions appear only in DMV. Note that DMV has 50 images per species.
5. If a threshold policy was adopted, report its coverage and accepted accuracy as supplied, not tuned.
6. Keep standalone classifier and full-pipeline results in separate tables.
7. Attribute any reproduced photo using the attribution column.
8. Cite the `run_id`, commit, and checkpoint SHA-256 from `evaluation_metadata.json`.

## Formal evaluation checklist

**Model freeze**
- [ ] The final model is chosen using validation results only.
- [ ] `checkpoint` points to it. Compute its hash with `shasum -a 256 <best.pt>` and record it in `checkpoint_sha256`.
- [ ] The checkpoint is copied somewhere safe and will not be retrained or overwritten.

**Configuration freeze**
- [ ] In `final_evaluation.json`, set `run_id` (e.g. `final-2026-12`) and `final_model_selected: true`.
- [ ] Set `review_threshold` from the #14 validation analysis, or `null`.
- [ ] Set the pipeline settings, if pipeline mode is part of the report.
- [ ] Commit the frozen config on `main`. Record the commit hash, and make sure `git status` is clean.

**Dataset verification**
- [ ] `python Code/scripts/get_dataset.py --verify-only` passes.
- [ ] The manifest hash matches `dataset_manifest.sha256`.
- [ ] A validation dry run with the frozen config succeeds:
  `python Code/scripts/evaluate_final_model.py --split val --run-id <run_id>-valcheck`

**Execution**
- [ ] Run `--split test --confirm-held-out test` once.
- [ ] Run `--split dmv_test --confirm-held-out dmv_test` once.
- [ ] Run the comparison.
- [ ] Check `failed_samples.csv`. If anything failed, report it; do not rerun just to get different numbers.

**Result preservation**
- [ ] Archive `outputs/final_evaluation/<run_id>/` (read-only copy or team storage) together with its `evaluation_metadata.json`.
- [ ] Do not delete or rerun. Any rerun needs a new `run_id` and a written reason.

**Publication**
- [ ] Tables and figures come straight from the generated files, with the split named in every caption.
- [ ] Photo attributions are included for every reproduced image.
- [ ] No tuning, retraining, or threshold change followed from these results; say so in the report.
