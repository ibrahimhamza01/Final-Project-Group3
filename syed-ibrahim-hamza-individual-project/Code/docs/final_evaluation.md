# Formal WildQuest evaluation

Stage 5A extends the Issue #21 runner with two production modes for Issue #31. The legacy `classifier` and `pipeline` modes remain available for EfficientNet-B0 reproduction. Stage 5B activated the two reviewed V2 protocols after explicit authorization and completed both modes on each held-out population. [Final results and artifact index](stage5b_final_report.md) [Issue #21](https://github.com/ibrahimhamza01/WildQuest/issues/21) · [Issue #31](https://github.com/ibrahimhamza01/WildQuest/issues/31)

## Production V2 modes

| Mode | Protocol candidate | Inference |
|---|---|---|
| `v2_standalone` | `Code/configs/final_evaluation_v2_standalone_v1.json` | ConvNeXt-Small 384 on the complete oriented photo. No detector initialization or detector call. |
| `v2_adaptive` | `Code/configs/final_evaluation_v2_adaptive_v1.json` | Live MegaDetector V6 MDV6-yolov10-e and the production ConvNeXt adaptive pipeline. |

Both modes call the shared verified model loader and adaptive inference package. They use the same 25 class IDs and classifier checkpoint, SHA-256 `110f4846f6faf33284fb344cc4d7f390d80c450135b15301414e8a3c48a74e6f`. The classifier receives EXIF-oriented RGB, bicubic shorter-edge resize to 439, a center crop to 384 × 384, and ImageNet normalization. Standalone uses temperature `0.85`, confidence floor `0.7624612054683995`, and minimum margin `0`. Adaptive uses detector floor `0.20`, padding `0.15`, equal-weight fusion of the raw full-image and crop vectors, and temperatures `0.85` full, `1.00` crop, and `0.75` fusion. Its confidence floor is `0.6085495976827207`, its minimum margin is `0`, and the minimum padded crop side for acceptance is 16 pixels. The floors are inclusive, and calibration is applied once. The candidates pin the exact authoritative policy file and the corresponding production configurations. The evaluator has no threshold overrides for V2. [Selected policies](../experiments/classifier_improvement/results/selected_policies.json) · [Production identification config](../configs/identification_v2.json) · [Production adaptive config](../configs/inference_v2.json)

### Image-label evidence selection

The evaluator calls `live_v2.select_image_evidence` before scoring. The rule selects usable localized evidence when exactly one animal detection was accepted. Otherwise it selects whole-image evidence if available. Accepted detection count comes from the detector response before crop/classifier failures, so losing crops can never turn a multi-animal request into the single-animal route.

| Outcome | Evidence used for image-label scoring |
|---|---|
| Zero accepted detections | Whole-image evidence when available. |
| One detection and successful full and crop classification | Localized fusion, including an abstained fusion. |
| One detection, missing whole-image evidence, successful crop | Localized crop-only evidence. |
| One detection, missing localized evidence | Whole-image evidence when available. |
| Multiple detections | Whole-image evidence when available, even if only one crop succeeds or all crops fail. Without whole-image evidence the image-level outcome is unavailable. |
| Detector fails before returning a count | Whole-image evidence when available. The detector error is retained. |
| Malformed classifier output, unreadable input, or no evidence on the required route | Unavailable, unless the rule's surviving route supplies evidence. Record stage errors and any surviving evidence. |

An abstention keeps its raw recognition ranking, full calibrated vector and review reasons. Here “raw” refers to recognition before applying the acceptance decision. Temperatures still apply to those probabilities, and raw confidence before calibration is exported separately. Selection never receives a species label and never chooses a crop by confidence, correctness or agreement with the label. The image-level focus supports the existing independently verified methodology. Gameplay XP and observation eligibility follow a separate policy and never enter the scientific acceptance calculation. [Stage 4 parity](stage4_readiness.md#fresh-validation-and-parity) · [Discovery rewards policy](discovery_acceptance.md)

### Metrics and uncertainty

Primary recognition uses the complete attempted population. Raw conditional scores and calibration are also shown with their prediction denominator.

| Output | Denominator and handling |
|---|---|
| Raw Top-1 / Top-3 | Production rank hit over all attempts. Abstentions retain the rank, and no selected prediction contributes zero hits. Conditional versions divide by available selected predictions. |
| Abstention-aware Top-1 / Top-3 | Accepted selected rank hit over all attempts. Abstentions and unavailable predictions contribute zero hits. |
| Precision / recall / F1 | Precision uses emitted predictions for a class, recall uses true-class support, and F1 is their harmonic mean. Undefined class ratios are zero. For raw all-attempt results, missing predictions add one false negative to their true class. The gated results also treat replaced abstentions as false negatives with no predicted species. |
| Macro / weighted F1 | Macro averages the 25 frozen class scores equally. Weighted F1 uses true-class support weights. Conditional per-class metrics and F1 restrict support to available predictions. |
| Wildlife groups | Recognition and operating rates condition on the true group. Group macro F1 averages the F1s of species in that group from the global matrix, retaining false positives from other groups. |
| Confusion | Conditional rows use available predictions. Raw all-attempt rows add an unavailable column. Gated rows add unavailable and abstained columns. Counts and row shares retain the corresponding true-class denominators. |
| Accepted accuracy and coverage | Top-1 accuracy divides by accepted selected predictions. Coverage divides accepted selected predictions by all attempts. Accepted Top-3 uses the same selected denominator. With zero accepted predictions, accepted accuracy is undefined. |
| Localization and detection coverage | At least one usable localized evidence record, or at least one accepted detector output, respectively, divided by all attempts. Localization includes localized abstentions and crops that the image-level rule did not select. Both are inapplicable to standalone. |
| ECE and reliability | Over available selected predictions, including abstentions. Use 15 equal-width confidence bins, left-closed and right-open except the last includes 1. Plot mean Top-1 confidence against observed Top-1 accuracy, and weight the absolute bin gaps by bin count divided by the available total. Empty bins contribute zero. |
| Negative log-likelihood | Mean `-ln(max(p(true class), 1e-12))` over available selections, including abstentions. ECE and NLL are undefined if no predictions are available. A failure has no probability vector to score. |
| Confidence distribution | Calibrated Top-1 confidence for available selections, with correct/incorrect counts in 20 equal-width display bins. The evidence records acceptance separately. |
| Per-image latency | All attempts, measured from image decode through synchronized inference. Excludes integrity reads and hashes, model initialization outside the request, and serialization. The first request is included and identified separately. P90 and P95 use nearest-rank percentiles. The detector can initialize its inference session lazily during that request. |
| Runtime failures and partial failures | At least one recorded stage error, or at least one stage error plus returned evidence, respectively, divided by all attempts. A partial failure can still leave the required image-level route unavailable. Stage event totals can exceed affected-image totals. |

The legacy image-IID percentile bootstrap can underestimate uncertainty when several photos belong to an iNaturalist observation. V2 reports image-weighted, non-stratified observation-cluster percentile intervals for raw all-attempt Top-1 and macro F1. Each draw resamples the observed number of observation clusters with replacement, retaining every photo in each drawn cluster. Missing observation IDs become singleton clusters and are counted in the audit. The candidate fixes 2,000 draws, seed 42, and nearest-rank 2.5th and 97.5th percentiles. In paired comparisons the same clusters are drawn for both modes. The two regional comparisons use independent draws only when the observation IDs are disjoint. The tool still reports regional point differences if the populations share an observation.

The intervals describe an assumed observation-level sampling process. They cannot adjust for correlations among observations from the same observer, place, time or encounter, observation-ID errors, dataset curation, or model and threshold selection on development data. The 2,500-image validation population was used in development and selection and provides a reproducibility check. The General and DMV comparison is descriptive and does not identify the effect of geography. The closed-set labeled dataset has no object labels or representative unsupported-species and empty-scene population. It cannot establish object-level detector precision, recall, species accuracy, mAP or open-set risk.

### Development execution and archive parity

Use the repository root and the A10G runtime described in the [Stage 4 readiness report](stage4_readiness.md). These commands use only generated fixtures or the frozen validation split. Use new development run IDs for a repeat.

```bash
python Code/scripts/evaluate_final_model.py --config Code/configs/final_evaluation_v2_standalone_v1.json --synthetic-demo --run-id stage5a-fixtures-standalone
python Code/scripts/evaluate_final_model.py --config Code/configs/final_evaluation_v2_adaptive_v1.json --synthetic-demo --run-id stage5a-fixtures-adaptive
OMP_NUM_THREADS=2 python Code/scripts/evaluate_final_model.py --config Code/configs/final_evaluation_v2_standalone_v1.json --split val --run-id stage5a-val-standalone
OMP_NUM_THREADS=2 python Code/scripts/evaluate_final_model.py --config Code/configs/final_evaluation_v2_adaptive_v1.json --split val --run-id stage5a-val-adaptive
python Code/scripts/verify_final_v2_validation.py --standalone outputs/final_evaluation/stage5a-val-standalone/val --adaptive outputs/final_evaluation/stage5a-val-adaptive/val --output outputs/final_evaluation/stage5a-validation-parity.json
python -m unittest discover -s Code/tests -v
```

The parity command checks the SHA-256 of each Stage 4 reference export and reconciles photo IDs and truth labels. It checks full-image, localized and selected evidence, all probability vectors, ranking, decisions, detector IDs and boxes, padded crops, call counts and stage errors. It excludes latency from numerical parity because the Stage 4 benchmark warmed up the models and measured a different request sequence.

### Stage 5A validation results

Each A10G run verified all 2,500 frozen validation images and returned selected evidence for every image. Standalone issued 2,500 classifier calls and zero detector calls. Adaptive issued 5,472 classifier calls and 2,500 live detector calls. Both runs recorded zero inference-stage errors, and each validation photo had a distinct observation UUID.

| Metric | Standalone | Adaptive |
|---|---:|---:|
| Raw Top-1 | 93.00% | 92.88% |
| Raw Top-3 | 97.04% | 97.24% |
| Raw macro F1 | 0.9299 | 0.9288 |
| Abstention-aware Top-1 | 91.44% | 88.52% |
| Abstention-aware Top-3 | 94.04% | 91.28% |
| Accepted accuracy | 95.41% | 95.31% |
| Acceptance coverage | 95.84% | 92.88% |
| Localization coverage | Inapplicable | 80.76% |
| Expected calibration error | 0.0291 | 0.0241 |
| Negative log-likelihood | 0.3430 | 0.3517 |
| P95 request latency | 32.57 ms | 469.83 ms |

The adaptive run used the production PNG preparation path, where SPARROW-Engine reported a successful CPU decode fallback. The ONNX input and output are float32. Backend kernel precision depends on the detector runtime. The classifier used PyTorch float32 without autocast, with cuDNN TF32 enabled and CUDA matmul precision set to `highest`. Run metadata records the package and driver versions and the SHA-256 of the protocol and production configuration inputs.

The archived Stage 5A run IDs are `stage5a-a10g-standalone-final-20261208` and `stage5a-a10g-adaptive-20261208`. `outputs/final_evaluation/stage5a-validation-parity-20261208.json` records zero mismatches and a maximum absolute probability difference of zero for both modes. The development matched comparison records that the run source snapshots differ because evaluator integrity and reporting code was updated between the two starts. Both runs independently matched the verified Stage 4 evidence exactly. The approval freeze requires matching snapshots from the reviewed source and runtime.

All 467 regression tests passed on the A10G. Clean CPU passed 466 tests and skipped the CUDA-only parity test. The CPU and GPU environment profiles, dependency checks, repository integrity checks, Python syntax and JSON configuration checks passed. Synthetic fixtures exercised both production routing entry points and formal safeguards, including all-failure accounting and regional and paired comparisons on mock formal populations.

| Verified input | SHA-256 |
|---|---|
| Classifier provenance | `b66aaee1b3f5c7be137bd725648d31b5fa87ba76b74d743c71a7392df71f6443` |
| MegaDetector ONNX | `9a9f22b85046496fb3b8cdb9b8ad27a4485bf6daf1f43de7fb10f9b44e702c13` |
| MegaDetector bundle manifest | `56ecf2dc6f43442d8710ea4d3d4b239b3032373fe6b85298a5befede3bb207fe` |
| MegaDetector labels | `71bd370ed7edc514c5acfc2fc352363b17585fe6ea7934a32f8933776ba94171` |
| Frozen dataset manifest | `077add77be30fd2766e3b955b04eec3b2c7dd5f737adba50cd7b8b1474e2d9e9` |
| Frozen class mapping | `61af9ba52a7947a55139b8b0791577b35bb22e3319896a121f1396351cb0f42a` |

### Reviewed-commit protocol candidates

Both full validation runs used a clean checkout of `c9249c9e5ce46174d9fee8a130fed8aade45eeba` and the same NVIDIA A10G environment. Each verified all 2,500 validation images and reconciled every attempt. The strict matched comparison passed without compatibility overrides. GitHub's pull-request CI passed the CPU tests and repository checks for the reviewed head. [GitHub Actions run #15](https://github.com/ibrahimhamza01/WildQuest/actions/runs/48162976138)

| Candidate config | Candidate file SHA-256 | Validation directory |
|---|---|---|
| [`final_evaluation_v2_standalone_v1.json`](../configs/final_evaluation_v2_standalone_v1.json) | `17c219dcd223cebc25906efbf8e3c3efd799752ddef22ac2a2938c7f6dcc8983` | `outputs/final_evaluation/stage5a-freeze-c9249c9e-20261208T2119Z-standalone/val` |
| [`final_evaluation_v2_adaptive_v1.json`](../configs/final_evaluation_v2_adaptive_v1.json) | `ee0746726ac5d9d795e34081278ed8d0fcbc15bacd135d60a016b12d55cebf19` | `outputs/final_evaluation/stage5a-freeze-c9249c9e-20261208T2119Z-adaptive/val` |

The candidates at review time contained the exact observed protocol objects and used `final_model_selected: false`. The hashes above identify those historical candidate files. The authorized file hashes are recorded below.

The snapshots share 41 reviewed source-file hashes. The source inventory SHA-256 is `7a648e20f1c8560922adc49ecd67a8d0d7bce6b9dd4e1c9373f9e7eb4736805e` and the shared runtime SHA-256 is `b44b4ec9b18740a1cc52635ce4723685d5022d409617e607a385b6f272135e82`. The adaptive snapshot additionally records the live detector settings and available ONNX Runtime providers.

| Validation check | Standalone | Adaptive |
|---|---:|---:|
| Raw Top-1 | 93.00% | 92.88% |
| Raw Top-3 | 97.04% | 97.24% |
| Raw macro F1 | 0.9299 | 0.9288 |
| Abstention-aware Top-1 | 91.44% | 88.52% |
| Abstention-aware Top-3 | 94.04% | 91.28% |
| Accepted accuracy | 95.41% | 95.31% |
| Acceptance coverage | 95.84% | 92.88% |
| Localization coverage | Inapplicable | 80.76% |
| Expected calibration error | 0.0291 | 0.0241 |
| Negative log-likelihood | 0.3430 | 0.3517 |
| Runtime failure images | 0 | 0 |
| P95 request latency | 32.26 ms | 467.67 ms |

Both modes matched the Stage 4 probability vectors and evidence exactly. See `outputs/final_evaluation/stage5a-freeze-c9249c9e-20261208T2119Z-parity.json`, `outputs/final_evaluation/stage5a-freeze-c9249c9e-20261208T2119Z-matched/comparison_summary.json`, and `outputs/final_evaluation/stage5a-freeze-c9249c9e-20261208T2119Z-audit.json` for the parity, comparison and reconciliation records.

### Authorized execution and reproduction

Stage 5B authorization was recorded at `2026-12-08T23:35:07+00:00`. The clean execution revision was `b354d8d4f07e11d003f8de5a5f6457013adf1862`. The only changes from the pushed candidates were the two `final_model_selected` flags. [Authorized hashes and run receipts](stage5b_final_report.md#authorization-and-reproducibility)

1. Preserve the reviewed source, A10G runtime and exact authorized config-file hashes.
2. The four authorized evaluations are complete. Any new evaluation requires separate authorization and new run IDs.
3. Each future invocation requires its own explicit split confirmation. It must use the approved runtime, canonical output root and complete population, with scientific settings from the frozen config. Each selection is preflighted and each image is hashed again immediately before decoding those bytes. The code binds the manifest and mapping hashes to the selected model and verifies checkpoint provenance and the detector manifest, labels and ONNX graph through the production loaders.
4. The runner appends the split to the configured V2 run ID and reserves the result directory exclusively. A retry uses a separately authorized new ID. Preserve failed and interrupted results. Confirm the integrity report, complete reconciled outcome counts, report hashes, and completed state before comparative reporting.

These are the four invocations used for the formal runs. Their occupied run directories protect the existing results. The directory layout is `outputs/final_evaluation/<mode-run-id>-<split>/<split>/`.

```bash
OMP_NUM_THREADS=2 /home/ubuntu/dl-venv/bin/python Code/scripts/evaluate_final_model.py --config Code/configs/final_evaluation_v2_standalone_v1.json --split test --confirm-held-out test
OMP_NUM_THREADS=2 /home/ubuntu/dl-venv/bin/python Code/scripts/evaluate_final_model.py --config Code/configs/final_evaluation_v2_adaptive_v1.json --split test --confirm-held-out test
OMP_NUM_THREADS=2 /home/ubuntu/dl-venv/bin/python Code/scripts/evaluate_final_model.py --config Code/configs/final_evaluation_v2_standalone_v1.json --split dmv_test --confirm-held-out dmv_test
OMP_NUM_THREADS=2 /home/ubuntu/dl-venv/bin/python Code/scripts/evaluate_final_model.py --config Code/configs/final_evaluation_v2_adaptive_v1.json --split dmv_test --confirm-held-out dmv_test
```

These read completed result artifacts to generate comparison tables, plots and failure-stage summaries. General and DMV are reported independently. Matched comparisons require identical sample inventories, and differences are adaptive minus standalone.

```bash
base=outputs/final_evaluation
python Code/scripts/compare_final_evaluations.py --general "$base/v2-standalone-formal-v1-test/test" --dmv "$base/v2-standalone-formal-v1-dmv_test/dmv_test" --output-dir "$base/v2-standalone-regional-v1"
python Code/scripts/compare_final_evaluations.py --general "$base/v2-adaptive-formal-v1-test/test" --dmv "$base/v2-adaptive-formal-v1-dmv_test/dmv_test" --output-dir "$base/v2-adaptive-regional-v1"
python Code/scripts/compare_final_evaluations.py --standalone "$base/v2-standalone-formal-v1-test/test" --adaptive "$base/v2-adaptive-formal-v1-test/test" --output-dir "$base/v2-general-matched-v1"
python Code/scripts/compare_final_evaluations.py --standalone "$base/v2-standalone-formal-v1-dmv_test/dmv_test" --adaptive "$base/v2-adaptive-formal-v1-dmv_test/dmv_test" --output-dir "$base/v2-dmv-matched-v1"
```

### V2 artifacts

The V2 runs produce the Issue #21 inventory, prediction and failure CSVs, summary, evidence-free comparison plots and per-class reports. `evidence.jsonl` has one row per attempt, including unavailable predictions. It includes the true label and sample provenance join keys, the selected evidence and its source, raw confidence, temperature, review reasons, all available whole-image and localized evidence, call counts and per-stage errors. It preserves original detector indices in the SPARROW result list and accepted boxes in oriented half-open pixel coordinates after the production adapter clips them. Planned padded crops remain available for failed crop classifications. Unplannable detector records yield stage errors when the production pipeline flags them. Every selected probability vector in `predictions.csv` is a round-trip decimal export in frozen class order, with the production Top-3 order and the decision flag. An unavailable image appears in the inventory, JSONL and failed-samples CSV.

The gated and raw all-attempt confusion tables and plots show explicit unavailable outcomes. See also `abstention_aware_per_class.csv`, `reliability_bins.csv`, `reliability.png`, `wildlife_groups.csv`, `runtime_errors_by_stage.csv`, `runtime_failures.png`, `mistakes.csv` and `high_confidence_errors.csv`. The run metadata stores the approved/observed configuration, artifact and source hashes, code revision/dirty flag, hardware, device, software and numerical settings. It also hashes the completed output artifacts. `RUN_INCOMPLETE.txt` and the running state are written before evaluation. A caught signal or exception records a terminal marker. A hard kill leaves an incomplete state that comparison rejects. Comparisons rejoin evidence, predictions and failures to the selected inventory and verify artifact hashes without opening the source photos.

## Legacy Issue #21 workflow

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
