# Independent review of WildQuest classifier candidates

**Recommendation for the A10G deployment.** Select ConvNeXt-Small 384 for standalone photo identification and adaptive discovery. It improved standalone Top-1 by 10.36 percentage points over C1 and adaptive Top-1 by 8.60 points over the original V2 classifier. The development-fitted 95% policies achieved 95.80% accepted accuracy at 95.97% coverage for standalone and 95.61% at 93.67% coverage for adaptive on comparison. Exact policy values are in [selected_policies.json](selected_policies.json).

**Review scope.** PR #35 was reviewed at `ce79fac30897717cbb0b74f47fcc41ee01b0b2cd` against approved main `0b71a517cff05364479e9296b8ca46299fd264dc`. All corrections are local and uncommitted. The 1,284-photo development and 1,216-photo comparison partitions are both reused validation evidence. The General and DMV partitions were consulted through frozen manifest metadata only. [PR #35](https://github.com/ibrahimhamza01/WildQuest/pull/35) · [Issue #32](https://github.com/ibrahimhamza01/WildQuest/issues/32)

## Checkpoints and frozen inputs

| Artifact | SHA-256 | Bytes | Parameters | Best epoch / recorded epochs |
| --- | --- | ---: | ---: | ---: |
| Original EfficientNet-B0 | `4064fa607c19dba134becf5fef2ed2cf95df176595b8406db02c3dcc9c9f8646` | 25,744,727 | 4,039,573 | 11 / original |
| C1 EfficientNet-B0 | `8e5bdb0bd978b37f73360969665d298d0867feee37633f014f09eaa1b2fbf2a2` | 46,378,483 | 4,039,573 | 5 / C1 |
| Improved EfficientNet-B0 | `b51d7d378c2237b0db12c2ed000fe620d3ccde38121f8d494b3796e7f051cdb1` | 16,438,383 | 4,039,573 | 9 / 14 |
| ConvNeXt-Small 224 | `dd8d1493de2370190081fc8a783fee15b02ae92ac74dcb226e613962aebb4fd9` | 198,002,127 | 49,473,913 | 4 / 9 |
| ConvNeXt-Small 384 | `110f4846f6faf33284fb344cc4d7f390d80c450135b15301414e8a3c48a74e6f` | 198,002,959 | 49,473,913 | 12 / 15 |

The audit hashed all 33 received files and verified the nine PNGs. For each run, the configuration agreed with the checkpoint. The best epoch was the first maximizer of development Top-1 and matched the checkpoint history, full CSV, provenance and log. Best development Top-1 was 85.67%, 88.79%, and 92.99%, respectively. Reported elapsed training was 1,863.11 s, 1,257.46 s, and 3,292.94 s. The sum of recorded epoch timings was 1,860.02 s, 1,219.53 s, and 3,223.35 s, respectively. Elapsed time includes work outside the per-epoch interval.

The received training records declare Python 3.13.14, PyTorch 2.13.0+cu130, NVIDIA A10G, AMP and channels-last. They omit exact TorchVision, Pillow, and driver versions. TorchVision architecture and ImageNet weight-enum declarations were checked against the model metadata and training recipe. The saved `train_acc` measured predictions against the original target on mixed batches. The original loader selected frozen manifest rows but did not validate file bytes when it read them. This review verifies the present local training and validation populations and the author’s recorded provenance. The historical training machine’s image bytes cannot be independently attested from the transferred artifacts. Exact original-run continuation is unavailable because `last.pt` and the corresponding optimizer, scheduler and RNG state were absent.

The frozen manifest SHA-256 is `077add77be30fd2766e3b955b04eec3b2c7dd5f737adba50cd7b8b1474e2d9e9`. The class-mapping SHA-256 is `61af9ba52a7947a55139b8b0791577b35bb22e3319896a121f1396351cb0f42a`. All 18,750 train files and 2,500 validation files matched the manifest bytes. Both splits contained all 25 ordered species, with 750 and 100 photographs per class respectively. Checks of photo IDs, byte hashes and observation UUIDs found no within-split duplicates or cross-split overlap in the frozen metadata, including across the two validation partitions.

The original and C1 adapters used their legacy and explicitly declared ImageNet center-crop transforms respectively. Experimental models use EXIF-oriented RGB, bicubic shorter-edge resize to 256 or 439, center crop to 224 or 384, and ImageNet mean and standard deviation. The transferred checkpoints omit embedded dataset hashes and a preprocessing identifier. The adapter binds those declarations to each original checkpoint hash through the hash-pinned provenance and known recipe. Full artifact digests, sizes, and training/configuration records are exported in `artifacts.json`.

## Corrected implementation

| Review finding | Correction |
| --- | --- |
| Training and evaluation opened manifest paths directly | Canonical manifest and mapping pins, inventory and leakage checks, supervised no-follow byte reads, and failure on altered or missing inputs |
| Evaluation and inference had independent permissive checkpoint loaders | Shared hash and provenance validation, restricted deserialization, strict tensor loading, exact class ordering, and explicit architecture and preprocessing |
| Experimental inference exposed implicit temperature scaling only | Raw V2 probability adapter plus explicitly calibrated standalone inference with finite logits, scores and temperatures |
| Resume silently started fresh on a missing checkpoint, allowed unsafe deserialization and reset randomness | Validated continuation, protected run directories, exclusive writer lock, recoverable checkpoint pair promotion, restricted loading and RNG restoration |
| Training accuracy, learning rates and architecture knobs could mislead | Weighted mix-target agreement, actual epoch learning rates, working configured stochastic depth, and explicit continuation limits |
| Evaluation and benchmark defaulted to checkpoint directories, with unequal timing boundaries | Fresh output paths, controlled verified-byte timing, and separate experimental artifacts |

All inference evidence retains V2 pending verification and automatic XP ineligibility. Application and production inference files remain at approved main behavior.

## Batch-32 reproduction

The three candidate rows in the author summary reconcile with the detailed metrics, benchmark and training records. Fresh A10G inference over all 2,500 photos matched all photo IDs, labels and partitions, all Top-1 and ranked Top-3 results, and every probability rounded to the six decimal places the author exported. The independent evaluation also preserved unrounded logits. [Author-reported comparison](comparison.csv)

| Candidate | Author Top-1 / Top-3 / macro F1 | Independent batch-32 Top-1 / Top-3 / macro F1 | Development temperature |
| --- | --- | --- | ---: |
| Improved EfficientNet-B0 | 85.80% / 95.36% / 0.8584 | 85.80% / 95.36% / 0.8584 | 0.70 |
| ConvNeXt-Small 224 | 89.12% / 96.08% / 0.8917 | 89.12% / 96.08% / 0.8917 | 0.80 |
| ConvNeXt-Small 384 | 93.00% / 97.04% / 0.9299 | 93.00% / 97.04% / 0.9299 | 0.85 |

Batch-1 predictions agreed with batch 32 at Top-1 and ordered Top-3 for both ConvNeXts. Maximum raw elementwise deltas were 0.0000764 at 224 and 0.0000355 at 384. Improved EfficientNet had 11 ranked Top-3 differences, including one near-tied Top-1 swap between two incorrect classes, and one fewer correct Top-3. The complete maximum raw probability delta was 0.003917. The 11-case diagnostic reproduced the saved scores with default cuDNN TF32 enabled and eliminated all 11 ranking differences by disabling TF32 for that diagnostic. The reported matched comparisons retain the original protocol rather than changing precision mid-review.

## Matched single-image recognition

Top-1 is shown by partition. The other columns use all 2,500 photos. Weighted and macro F1 coincide on aggregate because each class has 100 photographs. Evaluation recorded zero runtime failures and zero missing predictions across the five models.

| Model | Dev Top-1 | Comparison Top-1 | All Top-1 | All Top-3 | All F1 | Correct / incorrect |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original EfficientNet-B0 | 82.48% | 81.50% | 82.00% | 92.84% | 0.8205 | 2,050 / 450 |
| C1 EfficientNet-B0 | 83.41% | 81.83% | 82.64% | 93.20% | 0.8270 | 2,066 / 434 |
| Improved EfficientNet-B0 | 85.67% | 85.94% | 85.80% | 95.32% | 0.8584 | 2,145 / 355 |
| ConvNeXt-Small 224 | 88.79% | 89.47% | 89.12% | 96.08% | 0.8917 | 2,228 / 272 |
| ConvNeXt-Small 384 | 92.99% | 93.01% | 93.00% | 97.04% | 0.9299 | 2,325 / 175 |

## Adaptive recognition

The retained detector trace matched the exact 2,500-photo validation inventory and frozen image hash manifest. The review verified the originating source-byte validation code, detector settings, recorded detector wrapper code, model manifest, label file and ONNX weights. The trace metadata and response SHA-256 hashes are `bcd8b9e06193ed9932d0e55393e4a4085ee776c339fbf61eefd6af8e981ad48d` and `9545fe85ea23c92ad200d4003712fc4c1429e763496d0e78c9ffba0060bb1e6a`. The detector ONNX SHA-256 is `9a9f22b85046496fb3b8cdb9b8ad27a4485bf6daf1f43de7fb10f9b44e702c13`.

Each model performed fresh inference on the full photograph and every padded crop through the production `AdaptivePipeline`. Settings were MDV6-yolov10-e at threshold 0.20, padding 0.15, equal-weight raw fusion for exactly one accepted detection, independent crop suggestions for multiple detections, and box-free whole-image suggestions. The existing label-independent image-level rule uses localized evidence for a single animal when available and the whole-image evidence otherwise.

| Classifier | Dev Top-1 | Comparison Top-1 | All Top-1 | All Top-3 | All F1 | Correct / incorrect |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original EfficientNet-B0 | 84.58% | 83.96% | 84.28% | 93.64% | 0.8435 | 2,107 / 393 |
| Improved EfficientNet-B0 | 86.99% | 87.17% | 87.08% | 95.64% | 0.8716 | 2,177 / 323 |
| ConvNeXt-Small 224 | 89.49% | 90.13% | 89.80% | 96.12% | 0.8990 | 2,245 / 255 |
| ConvNeXt-Small 384 | 92.83% | 92.93% | 92.88% | 97.24% | 0.9288 | 2,322 / 178 |

The baseline replay exactly matched all 2,500 previous responses including vectors, detector geometry, IDs and gates. Its published policy reproduced 94.50% accepted accuracy, 79.32% acceptance coverage, and 80.76% localization coverage. Each candidate had the same 2,019 localized photos and zero runtime failures or missing predictions. For localization diagnostics, the highest detector confidence chooses one crop per localized photo, breaking ties by detection index. All-attempts localized scores count photo attempts without localized evidence as misses.

| Model | Zero-box image Top-1 (481) | Single-box image Top-1 (1,577) | Multi-box image Top-1 (442) | Raw primary crop Top-1 (2,019) | Conditional localized Top-1 | All-attempts localized Top-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original EfficientNet-B0 | 69.85% | 88.84% | 83.71% | 83.80% | 86.97% | 70.24% |
| Improved EfficientNet-B0 | 74.43% | 91.25% | 85.97% | 84.70% | 89.25% | 72.08% |
| ConvNeXt-Small 224 | 78.38% | 92.96% | 90.95% | **86.87%** | 91.13% | 73.60% |
| ConvNeXt-Small 384 | 82.54% | 95.37% | 95.25% | 85.64% | 92.32% | 74.56% |

The 224 model led raw single-crop recognition (87.51% versus 86.81%) and raw primary-crop recognition on multi-box photos (84.62% versus 81.45%). The 384 model led after single-animal fusion and under whole-image routing. The multi-box image metric scores the whole image, while the localized rows use the photo label as a proxy for a detector-selected crop. Bounding-box annotations would be required to measure per-animal species accuracy or detection mAP.

### Live detector confirmation

The complete live A10G pipeline processed all 2,500 photos with ConvNeXt-Small 384 and the frozen policy. The persisted live and cached-detector runs agree exactly for every detection box, confidence, ID, full-image and crop probability vector, evidence ranking and review decision. The pipeline made 2,500 detector calls and 5,472 classifier calls, including 2,972 actual padded crops. The live run produced 2,322 correct image-level Top-1 predictions, 2,431 Top-3 hits and zero runtime failures. The policy accepted 2,322 responses at 95.31% accuracy and 92.88% coverage. Counting abstentions as misses yields 88.52% Top-1 and 91.28% Top-3 over all attempts. The first agreement export compared in-memory tuples with parsed JSON lists and overcounted disagreements. The comparison now normalizes the representation and the persisted-response audit verifies the actual inference output independently.

## Calibration, acceptance and selection

The predeclared development rules required at least a one-point Top-1 gain, preserved Top-3 and macro F1, no runtime failures, and GPU P95 within twice the respective incumbent. Adaptive candidates also had to preserve localization and improve accepted accuracy at the matched development coverage. All three passed these screens. Highest development Top-1 selected ConvNeXt-Small 384 for both modes. Models within one percentage point of the leader would have been ranked by lower GPU P95 and then smaller checkpoint. The comparison partition checked the frozen choices. [Development selection protocol](review_protocol.json)

Ten equal-width confidence bins define ECE. Development NLL selected each temperature on the 0.50–2.50 grid. Adaptive full-image, padded-crop and fused scores each used their own fit. The single-box subset supplies the crop proxy labels. Confidence and margin were selected together on development, using the actual V2 minimum crop size. Target coverage and target accuracy thresholds were frozen before comparison. V2 calibrates each evidence vector once, after raw fusion where applicable.

| Mode / classifier | All raw → calibrated ECE | All raw → calibrated NLL | Comparison accuracy / coverage at matched development coverage | Comparison accuracy / coverage at 95% development target |
| --- | ---: | ---: | ---: | ---: |
| Standalone original | .0589 → .0140 | .664 → .602 | 92.62% / 79.11% | 94.72% / 73.19% |
| Standalone C1 | .0538 → .0180 | .652 → .593 | 91.35% / 80.84% | 93.19% / 77.30% |
| Standalone improved B0 | .1095 → .0175 | .581 → .504 | 95.40% / 80.51% | 93.01% / 85.86% |
| Standalone ConvNeXt 224 | .0716 → .0293 | .438 → .399 | 97.86% / 80.76% | 94.67% / 89.56% |
| Standalone ConvNeXt 384 | .0683 → .0214 | .361 → .343 | 98.29% / 81.66% | 95.80% / 95.97% |
| Adaptive original | .0306 → .0181 | .586 → .553 | 94.16% / 78.87% | 94.62% / 76.40% |
| Adaptive improved B0 | .1431 → .0213 | .570 → .453 | 96.55% / 81.09% | 93.35% / 87.83% |
| Adaptive ConvNeXt 224 | .0879 → .0132 | .442 → .382 | 97.36% / 81.09% | 93.72% / 91.61% |
| Adaptive ConvNeXt 384 | .0775 → .0230 | .385 → .352 | 98.60% / 81.99% | 95.61% / 93.67% |

The chosen 95% policies abstained on 4.03% of standalone and 6.33% of adaptive comparison photos. Their target-coverage diagnostics used 79.28% development coverage, the closest attainable to 79.32%. Coverage shifted on comparison without threshold changes. Calibrated NLL favored 384. Adaptive ConvNeXt 224 achieved the lowest pooled calibrated ECE. At 0.90 confidence the selected adaptive model made 31 high-confidence errors before calibration and 58 after calibration on aggregate. Source calibration reduced NLL and pooled ECE, but sharpening the full-image and fused scores also moved some errors above 0.90. The selected model's all-validation raw → calibrated ECE was .0683 → .0214 on full images, .0838 → .0838 for the single-box padded-crop proxy, and .1067 → .0317 for fusion. V2 acceptance is a confidence decision. Every suggestion remains pending review and ineligible for automatic XP.

### Approved development examples

The six already-approved examples were hash-verified and run through all five standalone and four live adaptive configurations using their frozen policies. The selected 384 model abstained on the blank frame, cat, and butterfly in both modes. It suggested an in-taxonomy label for the empty forest scene at 79.28% in both modes and for the unsupported dog at 93.47% standalone and 97.42% adaptive. The forest suggestion was box-free, and the dog had one accepted animal box. The selected policies therefore permit confident false suggestions outside the 25 supported species. Original, C1, improved B0 and ConvNeXt 224 standalone policies abstained on all five negative examples. ConvNeXt 224 adaptive accepted the dog at 81.76%. Every result retained pending verification and automatic XP ineligibility. The six examples illustrate failure modes with limited coverage of open-set conditions.

## Paired species and wildlife outcomes

All-validation paired Top-1 results use C1 for standalone and original V2 for adaptive. Confidence intervals use 2,000 paired resamples clustered by observation UUID.

| Mode / candidate | Newly correct | Newly incorrect | Net gain | 95% CI |
| --- | ---: | ---: | ---: | ---: |
| Standalone improved B0 | 163 | 84 | +3.16 pp | +1.92 to +4.36 pp |
| Standalone ConvNeXt 224 | 240 | 78 | +6.48 pp | +5.08 to +7.84 pp |
| Standalone ConvNeXt 384 | 295 | 36 | +10.36 pp | +9.04 to +11.72 pp |
| Adaptive improved B0 | 157 | 87 | +2.80 pp | +1.60 to +4.00 pp |
| Adaptive ConvNeXt 224 | 216 | 78 | +5.52 pp | +4.20 to +6.84 pp |
| Adaptive ConvNeXt 384 | 261 | 46 | +8.60 pp | +7.28 to +9.96 pp |

*Didelphis virginiana* recall fell three points versus C1 standalone and two points versus original V2 adaptive. Standalone recall rose 19 points for *Chelydra serpentina* and *Sturnus vulgaris*, and 18 points for *Zenaida macroura*. Adaptive recall rose 22 points for *Sturnus vulgaris*, 20 for *Zenaida macroura*, and 14 for *Lithobates catesbeianus*. The outputs include every class's precision, recall, F1, support, paired gain and regression counts, and confusion matrices with an explicit missing-prediction column.

| Wildlife group | Standalone C1 → selected | Adaptive original → selected |
| --- | ---: | ---: |
| Amphibian (200) | 80.00% → 90.00% | 76.50% → 90.00% |
| Bird (1,100) | 83.55% → 94.27% | 85.82% → 94.27% |
| Mammal (800) | 79.38% → 89.88% | 82.13% → 89.75% |
| Reptile (400) | 88.00% → 97.25% | 88.25% → 96.75% |

## A10G efficiency

The nine configurations used the same raw evidence policy for timing and a common 100-photo validation inventory (four per species, seed 42), a separate process per configuration, the same first photo for all three warm-ups, batch 1, two Torch intra-op threads, float32 inputs and model weights, and synchronized request timing. Default cuDNN TF32 convolution was enabled and Torch CUDA matmul TF32 was disabled. Decode, orientation, preprocessing, inference and ranking were timed from preloaded verified bytes. Adaptive timing additionally includes the actual detector, crop generation and aggregation. A detector PNG-decode fallback to CPU occurred in the GPU runtime without inference failures.

Independent environment was Python 3.13.14, PyTorch 2.13.0+cu130, TorchVision 0.28.0+cu130, Pillow 12.2.0, SPARROW-Engine GPU 0.1.32, ONNX Runtime GPU 1.25.1, and driver 595.99.02. Torch peak is allocator-measured. Process GPU memory is the maximum post-request NVML sample and includes ONNX where used.

| Mode / model | Classifier load ms | First request ms | Median / P95 ms | Torch peak / sampled GPU process MiB |
| --- | ---: | ---: | ---: | ---: |
| Standalone original | 282 | 427 | 22.14 / 30.00 | 34.30 / 362 |
| Standalone C1 | 329 | 418 | 22.18 / 28.99 | 34.30 / 362 |
| Standalone improved B0 | 251 | 382 | 22.52 / 29.43 | 34.30 / 362 |
| Standalone ConvNeXt 224 | 1,059 | 397 | 23.82 / 30.70 | 211.50 / 536 |
| Standalone ConvNeXt 384 | 1,061 | 420 | 26.32 / 33.29 | 234.49 / 578 |
| Adaptive original | 264 | 2,158 | 346.71 / 496.55 | 34.30 / 1,410 |
| Adaptive improved B0 | 236 | 1,515 | 349.68 / 508.75 | 34.30 / 1,410 |
| Adaptive ConvNeXt 224 | 1,049 | 1,566 | 354.81 / 496.30 | 211.50 / 1,584 |
| Adaptive ConvNeXt 384 | 1,038 | 1,564 | 356.79 / 503.57 | 234.49 / 1,626 |

The original and C1 checkpoints include training state, so the file-size ratio compares the actual received deployment artifacts. Compared with C1, the 384 checkpoint is 4.27 times larger and consumed 6.84 times the Torch peak standalone memory. Its standalone P95 was 4.30 ms higher. Adaptive P95 increased by 7.03 ms and sampled GPU process memory by 216 MiB compared with original V2. Cold detector initialization ranged from approximately 193 to 1,720 ms. Warm 384 adaptive medians were 276.00 ms for 14 zero-box photos, 353.92 ms for 59 single-box photos, and 377.48 ms for 17 two-box photos. The 17-box case took 434.50 ms for 18 classifier calls. Counts above two have sparse support and varying image sizes.

## CPU efficiency

The CPU-only benchmark used the same validation IDs, byte-to-response timing, isolated processes, and warm-up procedure on the host's four-vCPU AMD EPYC 7R32. The separate environment used Torch 2.13.0+cpu, TorchVision 0.28.0+cpu, SPARROW-Engine 0.1.32 and ONNX Runtime 1.25.1.

| Standalone model | Classifier load ms | First request ms | Median / P95 ms |
| --- | ---: | ---: | ---: |
| Original EfficientNet-B0 | 261 | 51.95 | 34.88 / 43.41 |
| C1 EfficientNet-B0 | 309 | 51.59 | 35.91 / 41.83 |
| Improved EfficientNet-B0 | 231 | 61.41 | 36.64 / 46.70 |
| ConvNeXt 224 | 1,006 | 203.83 | 179.81 / 195.42 |
| ConvNeXt 384 | 1,006 | 475.36 | 451.34 / 467.25 |

All five standalone configurations completed the CPU benchmark without errors. ConvNeXt 384 incurs roughly 12.6 times C1's median CPU latency. Improved EfficientNet-B0 has a comparable CPU latency and a measurable recognition gain on the matched A10G validation. The final 384 selection applies to the A10G deployment.

| Adaptive model | Classifier load ms | Detector initialization ms | First request ms | Median / P95 ms |
| --- | ---: | ---: | ---: | ---: |
| Original EfficientNet-B0 | 257 | 42 | 4,934 | 4,345.88 / 4,516.94 |
| Improved EfficientNet-B0 | 231 | 42 | 4,993 | 4,361.47 / 4,549.19 |
| ConvNeXt 224 | 1,002 | 42 | 5,562 | 4,655.65 / 5,161.55 |
| ConvNeXt 384 | 1,016 | 42 | 6,582 | 5,202.60 / 6,531.59 |

All four CPU adaptive runs completed without errors. With 384, the CPU median was 4.66 s at zero detections, 5.19 s at one, and 5.62 s at two. The 17-box case took 12.05 s. CPU and A10G measurements combined covered 18 configurations and 1,800 successful timed requests using exactly the same photo IDs. The CPU cost and negative example errors are material deployment tradeoffs alongside the accuracy gains.

## Verification and merge readiness

The full 404-test regression suite passed in a clean Git checkout with a separate CPU-only virtual environment, no local datasets or weights, and AWS credential variables unset. Focused checks passed for the experimental classifier (11), adaptive inference and live V2 (25), application (67), persistent identification sessions (20), observations (15), gamification (28), and final evaluation tooling (64). The clean CPU profile, dependency consistency, GPU profile with the selected bundle, repository integrity, Python syntax, JSON, Git object and whitespace checks also passed. The first clean verification used a source archive, and the repository test needs a Git index. The same checks passed after switching to a clean local clone.

The remote PR head was mergeable and its existing CI passed. The unmodified PR head still has the reviewed integrity and evaluation gaps. The corrected working tree is ready for another PR review and CI against the proposed changes. Those changes are uncommitted and the current remote CI run covers the original PR head. [PR #35](https://github.com/ibrahimhamza01/WildQuest/pull/35) · [Original head CI](https://github.com/ibrahimhamza01/WildQuest/actions/runs/47704403261)

## Handoff and limitations

The proposed SHA-256 for both A10G modes is `110f4846f6faf33284fb344cc4d7f390d80c450135b15301414e8a3c48a74e6f`. Standalone uses a full-image temperature of 0.85, minimum confidence of 0.7624612054683995, and minimum margin of 0. Adaptive uses full-image, crop and fusion temperatures of 0.85, 1.0 and 0.75, minimum confidence of 0.6085495976827207, minimum margin of 0, and minimum crop side of 16 pixels after padding. [Exact candidate configuration](selected_policies.json)

Issue #31 should reuse loaded instances through the V2 interface, wire the pinned model descriptor and mode-specific policy into the application, preserve the incumbent fallback, and exercise reruns, retries, partial results and verification in Streamlit. Freeze the selected inference configuration before the separate formal evaluations. Display whole-image suggestions and localized animals with their distinct scopes. Confidence-accepted suggestions still require review and must remain ineligible for automatic XP until the existing verification workflow authorizes it. [Issue #31](https://github.com/ibrahimhamza01/WildQuest/issues/31)

Reuse of frozen validation, proxy labels for crops, a small negative example set, and one A10G runtime limit external claims. Neither checkpoint ranking nor calibration constitutes held-out proof. The runs also differ in training choices and input transforms, so the aggregate differences quantify the operating configurations. No classifier retraining, held-out photo access, formal final evaluation, or production configuration activation was performed.

Detailed evidence resides in the Git-ignored `outputs/classifier_review/independent-20261207/`. `population/` contains matched per-photo results and raw probabilities, `comparison/` contains partition, class, group, and failure-aware scorecards, `figures/` contains raw/calibrated source reliability plots, and `gpu_bench/` and `cpu_bench/` contain per-request timings and resource evidence. `live/` contains detector traces, persisted agreement, recognition metrics and the approved examples. `checks/` contains environment, integrity and regression logs. Reproduction commands are in the [experimental README](../README.md).
