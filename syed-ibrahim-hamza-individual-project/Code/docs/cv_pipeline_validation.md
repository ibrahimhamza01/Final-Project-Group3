# CV pipeline validation and failure analysis

[Issue #20](https://github.com/ibrahimhamza01/WildQuest/issues/20) asks whether MegaDetector cropping improves species recognition with the frozen EfficientNet-B0 classifier. The experiment measures the effect on the same photographs, the coverage cost of requiring a detected animal, the effect of crop padding, and the cost of the detector at inference time.

This workflow uses the legacy CV validation protocol. The V2 adaptive
runner uses the historical outputs as its replay reference. [Live V2 validation](cv_pipeline_improvement.md#full-live-validation-december-3-2026)

## Dataset, integrity, and models

The primary population consists of all 2,500 frozen validation photographs, 100 per species. The CLI has no split option. It verifies the manifest checksum, validates the 25-class mapping in both directions, checks every validation row's class ID, scientific name, photo ID and expected relative path, and rejects duplicate validation photo IDs. Only selected validation paths are opened. Directory and file opens reject symlinks, and each selected file's SHA-256 is compared with its frozen manifest value before the same bytes are decoded. Existing regular files with multiple hard links are supported by their exact validated path and checksum. Failed inputs are retained in the attempt inventory without substitutions. Train, test and DMV test rows are used neither for inference nor for image integrity checks.

The subset option follows the detector smoke-test convention. Sort classes numerically and photo IDs lexicographically, shuffle each class with a single seeded RNG, and prefer photo IDs from previously unseen observation UUIDs. Fill shortfalls with repeated observations in shuffled order. Full runs use the stable sort without shuffling. The inventory retains the manifest's photo and observation identifiers, wildlife group, scientific and common names, license, observer ID and source metadata. Treat image outputs as local research artifacts. Verify attribution and license terms before redistributing examples.

The classifier is the existing epoch 11 `efficientnet_b0_v1/best.pt` checkpoint. The detector is Microsoft MegaDetector V6 `MDV6-yolov10-e` from Sparrow Model Zoo 0.33.0. The CLI records file sizes and SHA-256 values for the checkpoint, frozen manifest, checksum file, class map, experiment configuration, detector manifest, labels and ONNX weights. It rechecks these hashes before declaring the run complete.

## Paired protocol

One `prepare_image()` decode converts each photograph to EXIF-corrected RGB. Full-image classification and detector inference consume that same oriented source. The shared EfficientNet adapter applies the torchvision IMAGENET1K_V1 validation transform to the entire photograph or selected crop. The transform resizes to 256 pixels on the short side with bicubic interpolation, center crops to 224 × 224, converts to a tensor and applies ImageNet normalization. All configurations use batch size one, the same loaded model and device, FP32 tensors without autocast, normal library backend settings and `torch.inference_mode()`. The resulting Top-3 and 25 probabilities come from one forward pass.

| ID | Input | Detector threshold | Padding per side |
| --- | --- | ---: | ---: |
| `full_image` | Oriented photograph | — | — |
| `crop_t020_p000` | Current primary animal crop | 0.20 | 0% |
| `crop_t010_p000` | More sensitive detector | 0.10 | 0% |
| `crop_t030_p000` | More selective detector | 0.30 | 0% |
| `crop_t020_p015` | Primary crop with more context | 0.20 | 15% |

SPARROW runs each threshold independently with that threshold passed into the backend. The two 0.20 configurations reuse the result for a given photo. The adapter exposes accepted animal detections and their original indices in the backend result list. It filters malformed, empty, non-animal and below-threshold outputs before returning accepted boxes. The analysis makes no count of discarded raw detections.

The primary crop is the usable accepted detection with highest confidence. Ties use ascending lexicographic half-open XYXY coordinates, then ascending original detection index. If a candidate has invalid geometry or cannot be extracted, the next valid candidate is eligible. A classifier failure ends that attempt. Padding adds the specified fraction of the unpadded width and height to both sides on each axis, rounds outward and clips to oriented image dimensions. Original and effective crop boxes are recorded separately. Predictions on secondary boxes are unnecessary for this image-level comparison.

Frozen image-level species labels provide no bounding-box annotations. Image-level detection coverage counts photographs with at least one accepted animal box and cannot estimate object-level recall, precision or mAP. Multiple animals can occur in one photograph, and the highest-confidence box may contain a different species, part of an animal, several animals or an overlapping duplicate. The classifier was trained on full photographs, so crops can change both species cues and the distribution of background and subject scale.

## Metrics and failure accounting

- **Conditional Top-1 and Top-3** divide correct predictions by successfully classified photographs. The runtime's ranking is preserved in attempts. The existing CSV evaluator uses class ID to break ties after fixing the exported Top-1, so an exact probability tie can affect its reconstructed Top-3. The report also records the CSV-derived value.
- **Detection coverage** is accepted-box images divided by successful detector calls. The all-attempted coverage divides that same numerator by selected photographs. The reports include detection counts, no-detection and multi-box counts, runtime failures, unusable crops, and confidence and box-area distributions. Relative box area is measured on the original oriented pixel grid.
- **End-to-end Top-1 and Top-3** divide correct predictions by every selected photograph. Missing input, checksum or decode errors, detector errors, no detection, unusable crops and classifier errors all contribute zero correct predictions. A wrong species prediction is recorded as a successful classification with incorrect recognition.
- **Precision, recall and F1** use true positives over predicted count, true positives over true-class support, and their harmonic mean. Conditional class support counts successfully classified photographs. Failure-aware support counts all selected photographs, and predicted count includes actual predictions only. Missing predictions contribute false negatives to their true species. The standard confusion matrix has 25 true rows and 25 predicted columns. The failure-aware matrix adds a 26th column for unavailable predictions, outside the species macro average. Macro metrics average across the frozen 25 classes, with zero for zero-denominator per-class metrics. Undefined overall ratios are JSON `null` or blank CSV cells.
- **Paired outcomes** join by photo ID and check class, species, group, path and expected population. When both predictions exist, the four possible Top-1 correctness outcomes are mutually exclusive. The remaining categories are crop unavailable, full image unavailable, and both unavailable. The full-image result on the crop-success subset uses that entire subset as its denominator even if a full-image prediction failed. The all-attempted and successful-subset comparisons answer different questions. `full_correct_on_no_detection` counts opportunities for a future full-image fallback on no-detection cases.

## Runtime methodology

The dedicated benchmarks run only the current `crop_t020_p000` configuration, in separate CPU and GPU processes on the same 100 photo IDs in the same order. The first three passes on the first selected photo are unscored warm-ups. The first pass is saved in `cold_start.json`, separating setup time from first detector inference, which can include lazy model loading. Scored latency rows are summarized with count, mean, median and linearly interpolated p95. When a stage is skipped, its component sample count decreases.

`perf_counter()` measures decode/EXIF/RGB preparation, the blocking detector adapter call, selection and crop extraction, and synchronized PyTorch classifier inference. Detector time includes source preparation inside the adapter, PNG encoding, temporary file I/O, SPARROW preprocessing, inference and postprocessing. CUDA synchronizations surround the PyTorch call. The blocking SPARROW API returns results to the host, and the measurements do not independently synchronize or instrument its internal CUDA streams, individual graph operations or CPU work. The script checks PyTorch device visibility, ONNX CUDA provider availability, and SPARROW's active device before and after inference. It rejects CUDA setup failures rather than switching devices.

In a standalone run the contiguous end-to-end timer starts just before image preparation and stops when the inference result is available in memory. In multi-configuration runs a component sum estimates standalone cost, charging the original measured detector latency to both 0.20 configurations. Integrity checks and image read I/O before decode, serializing outputs, and plotting are outside inference timing. Memory readings are Linux process peak RSS, PyTorch peak allocated CUDA memory and a GPU process-memory snapshot where available. These readings have different scopes and capture times.

## Reproduction

From the repository root, use the existing CUDA-enabled environment and set your bundle path. The bundle path below is the location used for these runs. Choose a new run directory if repeating a command.

```bash
checkpoint=outputs/baselines/efficientnet_b0_v1/best.pt
detector_bundle=outputs/detection/model-zoo-0.33.0.ciHmFu/MDV6-yolov10-e

python -m unittest discover -s Code/tests -p test_cv_pipeline_validation.py -v
python -m unittest discover -s Code/tests -v

python Code/scripts/validate_cv_pipeline.py --checkpoint "$checkpoint" \
  --model-bundle "$detector_bundle" --detector-device cuda:0 --classifier-device cuda:0 \
  --sample-per-class 4 --seed 42 --output-dir outputs/cv_validation/smoke-gpu-v2

python Code/scripts/validate_cv_pipeline.py --checkpoint "$checkpoint" \
  --model-bundle "$detector_bundle" --detector-device cuda:0 --classifier-device cuda:0 \
  --config Code/configs/cv_validation.json --output-dir outputs/cv_validation/full-val-gpu-v1
```

SPARROW's CPU and GPU wheels share import names. If the GPU wheel also requires CUDA when asked for CPU mode, provision an isolated CPU package directory or a separate environment. The tested CPU wheel imports with `PYTHONPATH` without replacing the existing `dl-venv` distribution. Use the existing ONNX Runtime installation with its CPU provider.

```bash
python -m pip download --no-deps --dest /tmp/wildquest-cpu-wheels sparrow-engine==0.1.32
python -m pip install --no-deps --target /tmp/wildquest-sparrow-cpu \
  /tmp/wildquest-cpu-wheels/sparrow_engine-0.1.32-*.whl

PYTHONPATH=/tmp/wildquest-sparrow-cpu python Code/scripts/validate_cv_pipeline.py \
  --checkpoint "$checkpoint" --model-bundle "$detector_bundle" \
  --detector-device cpu --classifier-device cpu \
  --experiment crop_t020_p000 --sample-per-class 4 --seed 42 --examples 0 \
  --output-dir outputs/cv_validation/bench-cpu-v1

python Code/scripts/validate_cv_pipeline.py --checkpoint "$checkpoint" \
  --model-bundle "$detector_bundle" --detector-device cuda:0 --classifier-device cuda:0 \
  --experiment crop_t020_p000 --sample-per-class 4 --seed 42 --examples 0 \
  --output-dir outputs/cv_validation/bench-gpu-v1

python Code/scripts/compare_cv_benchmarks.py \
  --cpu-run outputs/cv_validation/bench-cpu-v1 --gpu-run outputs/cv_validation/bench-gpu-v1 \
  --output-dir outputs/cv_validation/bench-cpu-vs-gpu-v1
```

For a full-image-only run, use `--experiment full_image` and omit `--model-bundle`. Repeat `--experiment` to select several configurations. The defaults are three warm-up passes, two PyTorch CPU threads, and a maximum of 40 examples. `--examples 0` disables image output. Setup and inference failures return 1, argument errors return 2, and a caught keyboard interruption returns 130. Only `metadata.json` with `status: complete` identifies a completed, integrity-checked run. The status is `incomplete` for input, detector or classifier execution failures, `failed` for a fatal error, `interrupted` for a caught interruption, and `integrity_changed` for post-run artifact differences. A process killed before the final write can leave `running` and partial JSONL files.

```bash
run=outputs/cv_validation/full-val-gpu-v1
cat "$run/metadata.json"
cat "$run/experiment_comparison.csv"
cat "$run/paired_comparison.csv"
cat "$run/wildlife_group_comparison.csv"
cat "$run/latency_summary.csv"

python Code/scripts/evaluate_predictions.py --predictions "$run/full_image/predictions.csv" \
  --output-dir outputs/evaluation/cv-validation-full-image

head -n 5 "$run/audit/worksheet.csv"
```

## Outputs

Each new run is created directly below the Git-ignored `outputs/cv_validation/` directory. Existing runs are protected. `selection.csv` and `experiment_config.json` describe the effective input population and settings. `metadata.json` records the status, command, Git state, model hashes, preprocessing, timing definitions and runtime environment. Each configuration has one streamed `attempts.jsonl` record per selected photograph. This file also contains accepted detections, original detector indices, rank selection, crop geometry, error details and component timings. The separate `predictions.csv` contains successful classifications with `sample_id,local_path,true_class_id,pred_class_id,confidence,prob_0,...,prob_24`. Empty prediction outputs contain just the header. Per-configuration summaries and both confusion matrices accompany the predictions.

The run root contains overall, per-species, wildlife-group and paired comparisons, latency summaries and a `failures.csv` index of incorrect or unavailable Top-1 predictions. `figures/` includes recognition, macro F1, coverage, threshold, padding, paired outcomes, detector distributions and latency plots. Group and species panels use all selected photographs as denominators. `examples/` includes oriented originals, annotated boxes, crops, padded crops when applicable, per-photo predictions and source metadata. `audit/worksheet.csv` provides a reproducible index and `audit/rubric.txt` describes the manual rubric.

Example selection ranks extremes by accepted box confidence, relative box area, box count or classifier confidence as applicable. It combines these candidates with correctness and no-detection categories, stratifies by wildlife group, and breaks ties with photo ID and configuration ID. Round-robin traversal and a unique-photo cap keep the sample bounded. Very tight or poorly localized crops are determined through visual inspection. Geometry can nominate review candidates but cannot determine crop quality.

## Historical comparison

Training recorded 82.04% validation accuracy. The preserved Issue #14 export on this machine contains 2,049 of 2,500 correct predictions (81.96%) and an ECE of about 0.059. The prose in the historical guide lists 2,050, so the retained CSV is used for the exact export count. The historical dataset loader converts to RGB without explicit EXIF orientation correction. That probability exporter runs batched FP32 inference. The separate `analyze_validation.py` workflow enables CUDA autocast. The controlled experiment uses EXIF orientation and batch size one, matching integrated classifier numerics. The historical export serves only as a reference.

## Smoke run and qualitative checks

The first smoke attempt rejected regular validation files with more than one hard link and was recorded as incomplete. The revised check accepts regular files at the exact validation paths while retaining symlink rejection and byte-level checksum verification. The completed smoke run used 100 matching photo IDs across the five settings. It had zero input or model runtime failures. The full-image baseline had 79 correct Top-1 predictions. The current crop identified 71 of 86 classified photographs and 71 of all 100. Prediction exports passed both the standard evaluator and the confidence-analysis reader. The smoke results served as a pipeline check before the primary comparison.

Nine smoke examples were visually inspected as a targeted, unblinded review. The review selected the first worksheet entry for each prelisted category and wildlife-group combination. Its notes are in `outputs/cv_validation/smoke-gpu-v2/audit/reviewed_smoke_examples.csv`. The review illustrates several mechanisms.

| Photo | Visual observation | Prediction outcome |
| --- | --- | --- |
| 10537412 | A small frog is isolated from a larger muddy scene. | Full image and padded crop both agree with the American Bullfrog label. |
| 319871623 | The crop isolates a bird beneath furniture. | The full image predicted Eastern Chipmunk at 37.1%. The 0.10 crop predicted the labeled House Sparrow at 96.2%. |
| 588751522 | Several boxes appear amid branches. The selected box includes a partly visible bird. | The full image predicted the labeled American Robin at 99.9%. The 0.10 crop predicted Northern Cardinal at 82.0%. |
| 276998254 | The selected crop centers an elongated worm-like subject near tracks in cracked mud. | The image label is Raccoon, which the full image predicted at 59.7%. The 0.10 crop predicted Five-lined Skink at 99.8%. |
| 100170760 | A thin snake-like shape is visible against mottled litter. | The 0.10 detector returned zero accepted boxes. The full image predicted the labeled Eastern Rat Snake. |
| 243036752 | The scene contains a distant flock. The selected box contains a goose-shaped bird and part of a second bird. | The 0.10 detector returned 26 boxes. Both classifier inputs predicted the labeled Canada Goose. |
| 239701529 | A water-edge crop is dominated by a shell and trims some of the outline. | Two boxes were accepted at 0.10. The selected crop and full image predicted the labeled Painted Turtle. |

The informal 24-photo external smoke observations motivated the frog, turtle, crowded-scene and similar-species checks. The validation labels are treated as provided. An ambiguous scene or disagreement between the visual subject and image label cannot establish that the original annotation is incorrect.

## Automated verification

The focused suite ran 20 tests with zero failures or skips. The full regression suite ran 204 tests with zero failures or skips. The tests use synthetic images and model doubles. They cover validation-only selection and path integrity, EXIF-oriented geometry, raw accepted detection indices, deterministic primary selection, separate detector thresholds and reuse, probability export and preserved Top-3 ties, runtime failure accounting, paired reconciliation, empty predictions, reports, interruption handling, and matched benchmark validation.

## Full validation results

The December 2, 2026 A10G run completed all 12,500 attempts across 2,500 photographs. All inputs passed checksum and decoding. Each distinct detector threshold executed successfully on all 2,500 images, and every photo with accepted boxes yielded a classified crop. All missing crop predictions were due to zero accepted boxes. Recorded input, detector-runtime, crop and classifier-runtime failures were zero. The run took 39 minutes and 21 seconds including reporting and hash checks.

| Configuration | Detected / attempted | Classified | Top-1 / classified | Top-3 / classified | Top-1 / all 2,500 | Top-3 / all 2,500 | F1 / classified | F1 / all 2,500 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full image | — | 2,500 | 82.00% | 92.84% | **82.00%** | **92.84%** | 0.821 | 0.821 |
| Threshold 0.20, zero padding | 2,019 / 2,500 | 2,019 | 78.60% | 89.20% | 63.48% | 72.04% | 0.783 | 0.696 |
| Threshold 0.10, zero padding | 2,133 / 2,500 | 2,133 | 77.54% | 88.56% | 66.16% | 75.56% | 0.773 | 0.711 |
| Threshold 0.30, zero padding | 1,951 / 2,500 | 1,951 | 79.50% | 89.80% | 62.04% | 70.08% | 0.791 | 0.689 |
| Threshold 0.20, 15% padding | 2,019 / 2,500 | 2,019 | **83.80%** | **92.47%** | **67.68%** | 74.68% | **0.837** | **0.741** |

Bold values identify the leading full-image result and leading crop Top-1/F1 results. The 0.10 zero-padding configuration had the best crop end-to-end Top-3. The controlled baseline has 2,050 Top-1 and 2,321 Top-3 matches. Across the same 2,500 IDs, exactly one Top-1 prediction differs from the historical probability export. The 10-bin ECE is 0.0589 for the controlled baseline and 0.0593 for the preserved historical export. Differences between batch sizes and orientation handling were controlled for the paired inference experiment. Their individual effects were not isolated.

### Paired comparison and experimental effects

| Crop configuration | Full Top-1 on crop subset | Crop Top-1 on same subset | Both correct | Full only correct | Crop only correct | Both wrong | Crop unavailable | Full correct among unavailable crops |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.20, zero padding | 84.89% | 78.60% | 1,454 | 260 | 133 | 172 | 481 | 336 |
| 0.10, zero padding | 84.39% | 77.54% | 1,513 | 287 | 141 | 192 | 367 | 250 |
| 0.30, zero padding | 85.08% | 79.50% | 1,423 | 237 | 128 | 163 | 549 | 390 |
| 0.20, 15% padding | 84.89% | 83.80% | 1,549 | 165 | 143 | 162 | 481 | 336 |

The five outcome columns from “both correct” through “crop unavailable” sum to 2,500 per row. Full-image predictions were always available. The current crop loses 463 Top-1 matches against the full image. That consists of 336 correct full-image predictions on missed detections and a net loss of 127 on successfully classified crops. With padding the deficit is 358, consisting of the same 336 missed cases and a net loss of 22 on the successful subset.

Lowering the detector threshold from 0.20 to 0.10 with zero padding added 114 classified photos and 67 Top-1 matches. It also increased images with multiple boxes from 442 to 632. Raising the threshold to 0.30 removed 68 classified photos and 36 matches. Conditional Top-1 increased to 79.50% as the more selective gate excluded images. At threshold 0.20, 15% padding gained 148 previously incorrect matches and lost 43 previously correct matches on the same crop-success subset, for a net gain of 105 photos. Padding changed both retained context and subject scale after the classifier transform.

### Wildlife groups and species

| Group | Selected | Coverage at 0.20 | Full-image Top-1 | Current crop Top-1 / all | Padded crop Top-1 / all |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bird | 1,100 | 89.27% | 83.55% | 69.27% | 75.18% |
| Mammal | 800 | 85.88% | 78.38% | 66.75% | 70.63% |
| Reptile | 400 | 62.75% | 87.25% | 54.25% | 55.25% |
| Amphibian | 200 | 49.50% | 77.50% | 37.00% | 39.50% |

At 0.20, Green Frog had 45/100 photos detected, Common Snapping Turtle 46/100, Painted Turtle 52/100 and American Bullfrog 54/100. Dropping to 0.10 raised amphibian group coverage to 65.50% and reptile coverage to 70.50%. At 0.20, the full-photo classifier was correct for 73 of 101 amphibian misses and 120 of 149 reptile misses. Snapping Turtle also had a classification problem after detection, with 27 of 46 successful crops matching the label at zero padding. Among birds, Mallard recognition fell from 89/100 full-image to 56/100 current-crop, even though 85 photos had detections. With padding, Eastern Gray Squirrel (81/100 vs 79/100) and Mourning Dove (77/100 vs 74/100) had slightly more Top-1 matches over all their photos. Tables for every species and group are in the run directory.

At 0.20, the detector returned 2,972 accepted boxes. Median detector confidence was 0.824 and median relative box area was 7.26%, with 95th-percentile area of 56.49%. Top-1 was 327/442 (73.98%) for current-crop photos with multiple boxes and 1,260/1,577 (79.90%) for photos with one box. Padded multi-box accuracy rose to 355/442 (80.32%). Box count can reflect duplicate boxes or several animals, so the accuracy difference is descriptive and confounded by scene content.

### Representative full-run failures

The full-run worksheet contains 40 candidates. Twelve were visually inspected using the first matching row in prelisted reason/group categories. The notes are in `outputs/cv_validation/full-val-gpu-v1/audit/reviewed_full_examples.csv`. Observations concern visible crop content and image-level label agreement. Quality labels are qualitative judgments on the inspected examples.

| Photo | Validation outcome and visual observation |
| --- | --- |
| 10276987 | At 0.10, the detector returned no box in a shallow-water scene with rocks and muted colors. The full image matched the American Bullfrog label. |
| 29473273 | At 0.10, 56 boxes were returned in a distant water scene. The highest-confidence box occupied about 0.05% of the photo and showed little recognizable structure. Neither prediction matched the Great Blue Heron label. |
| 239165420 | At 0.10, five boxes were accepted near a floating surface. The crop isolated a turtle-like subject. Both inputs agreed with the Painted Turtle label. |
| 15768064 | A centered frog crop predicted Green Frog at 98.11% against an American Bullfrog label. The full photo made the same mismatch at 71.22%. |
| 687798011 | The padded crop showed fur and a prominent ear from a close-up inside a screen capture. It predicted Eastern Cottontail at 99.99% against the Eastern Gray Squirrel label. |
| 308431502 | A single box at detector confidence 0.1001 spanned several turtle-like subjects. The crop still agreed with the Painted Turtle label. |
| 124378000 | The selected 0.10 box covered about 1% of a mottled scene. The crop predicted House Sparrow at 20.97%. The full photo agreed with the Virginia Opossum label at 61.30%. |
| 110842526 | The crop isolated a bird in dense branches and agreed with the American Robin label. The full photo predicted Mourning Dove. |

The primary validation results support the hypothesis of weak frog and turtle coverage. Green Frog → American Bullfrog occurred six times at the current crop setting, including four at 90% confidence or above. The reverse occurred eleven times, six at 90% or above. The full-image confusion counts were 21 and 12 respectively, on the larger full population. The padded crop still made four Green Frog → Bullfrog and ten reverse mistakes. No mode predicted House Sparrow for a Canada Goose label. Crowded scenes still produced extremes such as the 56-box case and the smoke-run flock. These results cannot establish how many individually visible animals were missed in a scene.

Confidence can be high for an incorrect species even in a visually plausible crop. At the descriptive 90% cutoff there were 64 full-image errors, 63 current-crop errors and 48 padded-crop errors, on different successful-prediction denominators. Conditional ECE was 0.0762 for the current crop and 0.0596 with padding. The prior full-image confidence recommendation requires separate validation before any transfer to crop inference.

### Recommendations

1. **Use the full-image classifier as the recognition reference and preferred standalone approach.** Every tested crop gate reduced all-image Top-1 and Top-3. The best crop Top-1 was 14.32 percentage points below full image. Retain MegaDetector as an optional source of localization where the application benefits from boxes. A mandatory detection gate has a substantial recognition cost with these models.
2. **When evaluating a crop-dependent path, prioritize 0.20 with 15% padding for Top-1 and macro F1.** At zero padding, 0.10 had the strongest coverage and end-to-end recognition. Its additional multi-box scenes make localization review important. The 0.10 plus padding combination was outside this comparison and merits a separately predefined test if crop-first inference remains a requirement.
3. **Investigate full-image scoring on detector misses as a future experiment.** Retrospectively combining padded-crop correctness with the 336 correct full-image predictions on its detector misses gives 2,028/2,500 (81.12%). A detector-then-fallback approach still adds inference cost. The residual 22-match deficit and conditional cases where cropping helps are reasons to test a policy with explicit latency and recognition evaluation.
4. **Prioritize detection alternatives or a focused localization audit for amphibians and turtles.** If localization is a product requirement, investigate detectors with better coverage on those groups and collect representative labeled boxes before comparing object-level results. Compare crop-aware training against the frozen reference if maintaining a crop path. This experiment supports investigating the distribution shift but cannot isolate all of its mechanisms.

These validation estimates support selecting settings for subsequent evaluation. The frozen general and DMV test splits remain reserved for an independent estimate of final performance. The photo-level summaries are descriptive, and photographs from the same observation can be correlated. The bounded visual review is suited to identifying failure mechanisms, while estimating their frequency would require a probability sample with consistent annotation.

## CPU and GPU benchmark results

The standalone runs used the same 100 photos, the current 0.20 zero-padding configuration and three unscored warm-up passes. Both devices classified 86 crops and returned no accepted box for 14 photos. The benchmark processes ran sequentially on the same EC2 host with an AMD EPYC 7R32 (four logical CPUs, two PyTorch threads) and NVIDIA A10G (23,028 MiB, driver 595.99.02). The environment used Python 3.13.14, PyTorch 2.13.0+cu130, torchvision 0.28.0+cu130, Pillow 12.2.0, SPARROW 0.1.32 and ONNX Runtime GPU 1.25.1. The isolated CPU SPARROW wheel used the ONNX Runtime CPU provider. The GPU process reported `cuda:0` for SPARROW and synchronized the CUDA classifier. SPARROW reported CPU decoding of its temporary PNG inputs. GPU detection timing includes that CPU work and its temporary file overhead.

| Stage | Samples per device | CPU mean / median / p95 (ms) | A10G mean / median / p95 (ms) |
| --- | ---: | ---: | ---: |
| Preparation | 100 | 7.58 / 6.86 / 13.61 | 7.52 / 6.88 / 13.79 |
| Detector adapter | 100 | 4,277.27 / 4,263.31 / 4,510.97 | 309.03 / 303.69 / 446.75 |
| Crop selection and extraction | 86 | 0.12 / 0.10 / 0.25 | 0.12 / 0.10 / 0.24 |
| Classifier | 86 | 25.01 / 24.65 / 28.06 | 11.15 / 10.84 / 13.64 |
| Standalone end to end | 100 | **4,306.50 / 4,291.68 / 4,556.03** | **326.49 / 319.82 / 463.62** |

The A10G reduced median end-to-end latency by a factor of 13.4 on this host. The detector adapter dominates elapsed latency on both devices. In the full multi-configuration run the median component-sum estimate was 21.53 ms for full-image recognition and 308.92 ms for the current crop. The dedicated benchmarks provide the contiguous end-to-end measurements.

| Startup and memory | CPU process | A10G process |
| --- | ---: | ---: |
| Classifier initialization | 250.14 ms | 371.27 ms |
| Detector runtime initialization | 15.96 ms | 136.92 ms |
| First detector call | 4,882.75 ms | 1,246.25 ms |
| First classifier call | 145.11 ms | 261.89 ms |
| First end-to-end attempt after setup | 5,040.32 ms | 1,521.55 ms |
| Peak process RSS | 1,793,080 KiB | 2,262,560 KiB |
| Peak PyTorch CUDA allocation | — | 35,964,928 bytes |
| GPU process memory at end | — | 1,410 MiB |

The checkpoint is 25,744,727 bytes and the detector ONNX file is 118,484,529 bytes. These results characterize warm serialized requests and one first photo per process on this host. Expect multi-second CPU requests with the current detector and additional first-request cost on both devices. Deployment latency will also depend on concurrency, image sizes, storage and hardware. In a latency-sensitive deployment, retaining the detector for selective localization limits the dominant inference cost.

## Recorded run locations

| Run | Directory |
| --- | --- |
| Completed GPU smoke, 100 photos × 5 configurations | `outputs/cv_validation/smoke-gpu-v2/` |
| Full A10G experiment, 2,500 photos × 5 configurations | `outputs/cv_validation/full-val-gpu-v1/` |
| Matched CPU and A10G benchmarks | `outputs/cv_validation/bench-cpu-v1/` and `outputs/cv_validation/bench-gpu-v1/` |
| Cross-device latency CSV and figures | `outputs/cv_validation/bench-cpu-vs-gpu-v1/` |

Each completed run's post-run hash check matched its initial hashes. The full run and benchmarks used the same checkpoint, frozen configuration and detector bundle hashes. The experiment code was run from the working tree on `ce781b60cf55c6397719278ec981e10a51731780`. Defensive error handling for failed CUDA synchronization and malformed boxes was strengthened during the full run. That change leaves successful predictions, detector settings and crop geometry equivalent. The dedicated benchmarks used the final timing code.
