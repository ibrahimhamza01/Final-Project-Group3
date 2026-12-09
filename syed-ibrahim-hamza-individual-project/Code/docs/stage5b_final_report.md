# WildQuest V2 formal held-out evaluation

Stage 5B evaluated the selected production inference system on the frozen General and DMV test populations. Each population was run once per mode, with a separate run ID and complete outcome reconciliation. General and DMV are reported separately. [Issue #31](https://github.com/ibrahimhamza01/WildQuest/issues/31) · [PR #37](https://github.com/ibrahimhamza01/WildQuest/pull/37)

## Authorization and reproducibility

The user authorized the four Stage 5B runs under the prepared protocols. Authorization was recorded at `2026-12-08T23:35:07+00:00`. The reviewed scientific source was `c9249c9e5ce46174d9fee8a130fed8aade45eeba` and the pushed candidate revision was `345c2909e9d325996667c5651ada9e6f289ce2e9`. The clean evaluated revision `b354d8d4f07e11d003f8de5a5f6457013adf1862` changes only the two `final_model_selected` flags.

| Authorized configuration | File SHA-256 |
|---|---:|
| `Code/configs/final_evaluation_v2_standalone_v1.json` | `387f13ef48197d23c0c5075e6302657ee290205f58175a6aad9b323e318bf966` |
| `Code/configs/final_evaluation_v2_adaptive_v1.json` | `4cf5257b1f602926ff97ae46d6f14a6528ed3c95889074713459ffe5c64d9579` |

The runs shared source fingerprint `7a648e20f1c8560922adc49ecd67a8d0d7bce6b9dd4e1c9373f9e7eb4736805e` and runtime fingerprint `b44b4ec9b18740a1cc52635ce4723685d5022d409617e607a385b6f272135e82`. They used an NVIDIA A10G at `cuda:0`, driver `595.99.02`, Python `3.13.14`, PyTorch `2.13.0+cu130`, CUDA build `13.0`, cuDNN `9.24.0`, SPARROW-Engine GPU `0.1.32` and ONNX Runtime GPU `1.25.1`. The classifier uses FP32 without autocast, cuDNN TF32, two Torch intra-op threads and single-image requests. The adaptive snapshot also records the detector device, ONNX artifact and available providers. [Frozen settings and reproduction commands](final_evaluation.md)

## Methodology

Standalone applies ConvNeXt-Small 384 to the EXIF-oriented RGB image after a bicubic shorter-edge resize to 439 pixels, a 384-pixel center crop and ImageNet normalization. Adaptive runs live MegaDetector V6 with the same classifier. With exactly one accepted detection and usable localized evidence, the evaluator selects the localized result. Otherwise it uses the whole-image record when available. Selection precedes reading the true species. The production pipeline applies the frozen routing, calibration and abstention. Standalone uses temperature 0.85 and confidence floor 0.7624612054683995. Adaptive uses detector floor 0.20, 15% crop padding, equal-weight single-animal fusion and temperatures 0.85 (whole image), 1.00 (crop) and 0.75 (fusion). Its confidence floor is 0.6085495976827207 and its minimum padded crop side is 16 pixels. Both class margins have a floor of zero. [Selected model and policies](../experiments/classifier_improvement/results/selected_policies.json)

Raw Top-1 and Top-3 divide by all attempts. Abstentions retain their ranks. Abstention-aware recognition counts accepted hits only, also over all attempts. An unavailable result contributes no hits and adds a true-class false negative. Macro F1 weights all 25 classes equally, and weighted F1 weights by true-class support. Accepted accuracy divides by accepted selections, while coverage divides by all attempts. Localization coverage counts any usable localized evidence. ECE uses 15 fixed bins and NLL clips the true-class probability at `1e-12`. Both calibration metrics use available selections, including abstentions. Gameplay acceptance is governed by a separate policy. [Metric definitions](final_evaluation.md#metrics-and-uncertainty) · [Discovery XP policy](discovery_acceptance.md)

The 95% intervals use 2,000 observation-cluster bootstrap draws, seed 42 and nearest-rank endpoints. Matched comparisons draw the same observations for both methods. Regional intervals use independent draws only when observation IDs are disjoint.

## Validation before authorization

Standalone reproduced 93.00% Top-1, 97.04% Top-3 and 0.9299 macro F1. Adaptive reproduced 92.88%, 97.24% and 0.9288. Both modes matched the verified Stage 4 probabilities and evidence across all 2,500 validation photos. The strict matched validation comparison used the same source and runtime. [Reviewed-commit validation](final_evaluation.md#reviewed-commit-protocol-candidates)

## Held-out recognition and calibration

| Population and mode | Images | Raw Top-1 | Raw Top-3 | Raw macro F1 | Raw weighted F1 | Abstention-aware Top-1 | Abstention-aware Top-3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| General standalone | 2,500 | 92.52% | 97.04% | 0.9252 | 0.9252 | 90.68% | 93.88% |
| General adaptive | 2,500 | 92.32% | 97.04% | 0.9232 | 0.9232 | 87.12% | 90.08% |
| DMV standalone | 1,250 | 94.16% | 97.92% | 0.9416 | 0.9416 | 92.80% | 95.12% |
| DMV adaptive | 1,250 | 94.24% | 97.76% | 0.9424 | 0.9424 | 91.28% | 94.08% |

| Population and mode | Accepted | Accepted Top-1 | Accepted Top-3 | Acceptance coverage | Detection coverage | Localization coverage | ECE | NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| General standalone | 2,389 | 94.89% | 98.24% | 95.56% | — | — | 0.0240 | 0.3565 |
| General adaptive | 2,292 | 95.03% | 98.25% | 91.68% | 81.40% | 81.40% | 0.0226 | 0.3511 |
| DMV standalone | 1,202 | 96.51% | 98.92% | 96.16% | — | — | 0.0303 | 0.2761 |
| DMV adaptive | 1,188 | 96.04% | 98.99% | 95.04% | 81.20% | 81.20% | 0.0238 | 0.2765 |

| Population and mode | Top-1 95% interval | Macro F1 95% interval | Observation clusters |
|---|---:|---:|---:|
| General standalone | 91.52% to 93.56% | 0.9148 to 0.9351 | 2500 |
| General adaptive | 91.28% to 93.40% | 0.9121 to 0.9333 | 2500 |
| DMV standalone | 92.80% to 95.44% | 0.9272 to 0.9537 | 1250 |
| DMV adaptive | 92.80% to 95.52% | 0.9279 to 0.9545 | 1250 |

Every attempt produced a selected prediction. Conditional and all-attempt raw recognition agree.

The aggregate tables give precision, recall, F1 and support for every species across the conditional, raw and abstention-aware views. Group-level metrics are in the summary. [Per-class results](results/wildquest_v2_formal_v1/per_class.csv) · [Confusion counts](results/wildquest_v2_formal_v1/confusion_counts.csv) · [Reliability bins](results/wildquest_v2_formal_v1/calibration_bins.csv) · [Aggregate JSON and checksums](results/wildquest_v2_formal_v1/summary.json)

## Four comparisons

Regional deltas are DMV minus General within each mode. Matched deltas are adaptive minus standalone on exactly the same images. Deltas marked pp are percentage points.

| Comparison | Raw Top-1 Δ | Raw Top-3 Δ | Macro F1 Δ | Gated Top-1 Δ | Acceptance Δ | Top-1 Δ 95% interval | Macro F1 Δ 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standalone, DMV − General | +1.64 pp | +0.88 pp | +0.0163 | +2.12 pp | +0.60 pp | -0.08 pp to +3.40 pp | -0.0010 to +0.0337 |
| Adaptive, DMV − General | +1.92 pp | +0.72 pp | +0.0192 | +4.16 pp | +3.36 pp | +0.20 pp to +3.64 pp | +0.0022 to +0.0358 |
| General, adaptive − standalone | -0.20 pp | +0.00 pp | -0.0020 | -3.56 pp | -3.88 pp | -0.68 pp to +0.24 pp | -0.0070 to +0.0025 |
| DMV, adaptive − standalone | +0.08 pp | -0.16 pp | +0.0008 | -1.52 pp | -1.12 pp | -0.40 pp to +0.56 pp | -0.0042 to +0.0062 |

| Matched population | Both correct | Standalone correct only | Adaptive correct only | Both miss |
|---|---:|---:|---:|---:|
| General | 2292 | 21 | 16 | 171 |
| DMV | 1172 | 5 | 6 | 67 |

## Latency and failure analysis

Request latency in milliseconds covers decode through synchronized inference. It excludes integrity hashing and serialization, includes the first request, and uses nearest-rank P95. Adaptive can load the detector during its first request. The detector logs record successful CPU fallback when nvJPEG could not decode the oriented PNG input. These decode fallbacks are included in adaptive request timings.

| Population and mode | First | Mean | Median | P95 | Max |
|---|---:|---:|---:|---:|---:|
| General standalone | 434.67 | 26.55 | 26.07 | 32.43 | 434.67 |
| General adaptive | 1656.78 | 338.65 | 338.26 | 467.92 | 1656.78 |
| DMV standalone | 432.80 | 27.07 | 26.59 | 32.48 | 432.80 |
| DMV adaptive | 1654.55 | 342.82 | 342.68 | 470.06 | 1654.55 |

| Population and mode | Unavailable | Runtime errors | Partial errors | Abstentions | Incorrect with confidence ≥ 0.90 |
|---|---:|---:|---:|---:|---:|
| General standalone | 0 | 0 | 0 | 111 | 83 |
| General adaptive | 0 | 0 | 0 | 208 | 55 |
| DMV standalone | 0 | 0 | 0 | 48 | 28 |
| DMV adaptive | 0 | 0 | 0 | 62 | 23 |

- General standalone most frequent raw confusion was *Lithobates clamitans* → *Lithobates catesbeianus* (7 photos).
- General adaptive most frequent raw confusion was *Lithobates clamitans* → *Lithobates catesbeianus* (7 photos).
- DMV standalone most frequent raw confusion was *Lithobates clamitans* → *Lithobates catesbeianus* (5 photos).
- DMV adaptive most frequent raw confusion was *Branta canadensis* → *Anas platyrhynchos* (4 photos).

The run directories contain confusion figures, per-class plots, reliability plots, confidence and latency distributions, failure-stage summaries and sealed evidence. The comparison directories include comparative plots, per-class deltas and failure-stage tables.

| Preserved output | Directory |
|---|---:|
| General standalone | `outputs/final_evaluation/v2-standalone-formal-v1-test/test` |
| General adaptive | `outputs/final_evaluation/v2-adaptive-formal-v1-test/test` |
| DMV standalone | `outputs/final_evaluation/v2-standalone-formal-v1-dmv_test/dmv_test` |
| DMV adaptive | `outputs/final_evaluation/v2-adaptive-formal-v1-dmv_test/dmv_test` |
| Standalone, DMV − General | `outputs/final_evaluation/v2-standalone-regional-v1` |
| Adaptive, DMV − General | `outputs/final_evaluation/v2-adaptive-regional-v1` |
| General, adaptive − standalone | `outputs/final_evaluation/v2-general-matched-v1` |
| DMV, adaptive − standalone | `outputs/final_evaluation/v2-dmv-matched-v1` |

The full archives stay outside Git. The aggregate JSON records each run's metadata, summary, status and output-hash inventory digests, plus every comparison summary hash. The run checked every image against the canonical manifest during preflight and again before decoding. The sealed outcomes were reconciled with the exact selected inventory after inference.

## Limitations and conclusions

- General, adaptive − standalone changed paired raw Top-1 by -0.20 pp. Its 95% interval included zero.
- DMV, adaptive − standalone changed paired raw Top-1 by +0.08 pp. Its 95% interval included zero.

The regional contrasts describe the frozen populations and cannot isolate a geographic effect. The paired contrasts compare complete inference policies, including different calibration and gating. The dataset is closed-set and has image-level labels. Coverage measures available localization evidence. Object-level accuracy, mAP, open-set error and gameplay reward validity require different evidence. Observation-cluster intervals do not capture all correlations across observations, sites or photographers.

The frozen results quantify the recognition, acceptance and latency tradeoffs of gallery identification and adaptive Discovery. Discovery supplies localized observations, and the gallery offers a faster whole-image suggestion. The held-out measurements were used for reporting with the preselected models and policies. [Run the application](app_setup.md) · [Issue #31 acceptance checklist](issue31_pr_summary.md)
