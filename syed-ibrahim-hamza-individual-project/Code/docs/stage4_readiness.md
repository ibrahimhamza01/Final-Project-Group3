# WildQuest Stage 4 readiness and Stage 5 handoff

The verification workflow below records the original Stage 4 run. The later Discovery reward change has its own evidence, checks and proposed Issue #31 revisions. [Current Discovery XP policy](discovery_acceptance.md)

This document records Stage 4 evidence and its handoff. The model and inference settings became the Stage 5 freeze candidate. At Stage 4, both held-out populations remained untouched. Stage 5 subsequently received authorization and completed the four formal runs. The physical webcam check remains part of deployment verification. [Stage 5B formal results](stage5b_final_report.md) [Issue #31](https://github.com/ibrahimhamza01/WildQuest/issues/31) · [Issue #21](https://github.com/ibrahimhamza01/WildQuest/issues/21)

Tested on December 8, 2026, from `feat/wildquest-v2-final` at `391922599f8c6445824245ab0fbb9e6eb9b8cc52` plus the uncommitted Stage 4 changes. The final freeze record must use the SHA of the reviewed commit. The inference implementation fingerprint remained `84d7892c727e2f613b97d5aaf7764b4aa5228a92bf67a5f21f0a5b5e9934e235`.

## Findings by severity

| Severity | Finding and disposition |
|---|---|
| High | An all-invalid detector response stored a count of `2` with no animal plan. Retrying with one valid animal reproduced an immutable-evidence SQLite failure. Failed attempts now keep the committed detection count unset. In a single SQLite write transaction, schema v4 clears stale counts only for failed discovery sessions without animal rows and reinstalls the same immutability trigger. Whole-image evidence, successful plans and observations remain protected. Tests cover retry counts of `1` and `0`, migration, and both orders of competing failure and success. |
| Medium | Reopening a saved discovery could display a different, valid image with the original boxes if the retained file was replaced. The preview now checks the original dimensions and pixel digest, as review does, before displaying it. Persisted predictions remain readable. |
| Medium | A journal copied under the other mode’s filename could reach sidebar totals and non-identification views before the existing mode guard. Startup now checks the journal mode before rendering any journal data. |
| Medium | Streamlit inherited its default listening address. The repository now binds to `127.0.0.1` by default. The EC2 launch and SSH forwarding commands use explicit loopback addresses. |
| Low | The environment checker could report an EfficientNet checkpoint as available and the production MegaDetector bundle as missing. Its default presence checks now use the selected production paths. The app and CLI continue to verify artifact content on load. |

## Issue #31 coverage

| Area | Stage 4 result |
|---|---|
| Production classifier and adaptive routing | Both configs use ConvNeXt-Small 384 with pinned artifacts and the frozen 25-class order. Gallery makes zero detector calls. Adaptive evidence preserves original detector indices and geometry, uses equal raw-probability fusion for one animal and independent padded crops for multiple animals. CPU and CUDA runs match the same-device production CLI. Explicit EfficientNet configs remain available. |
| App modes and persistent recovery | Real CPU and A10G AppTest runs covered gallery, one/three/zero detections, shared classifier and detector loading, resumed saved submissions and journal state after restart. Fixture tests exercise per-stage failures, provisional single-crop evidence, original pixels, interrupted commits, retries and concurrent submissions. |
| Verification, provenance and gamification | Explicit approval, correction and rejection were exercised with real models. Tests cover retained photo loss or alteration, unsupported and low-confidence results, immutable requests and terminal review provenance, concurrency, first discoveries, encounter matching, daily caps, duplicate rewards, and consistency across History, Collection and Profile. |
| Deployment and repository checks | Fresh Python 3.13 environments passed the demo-only install and the CPU CI installation sequence. Demo-only AppTest processed a gallery upload without model dependencies. `pip check`, both CPU environment profiles, the A10G environment profile, repository integrity, syntax, JSON and whitespace checks passed. The CPU suite discovered 445 tests in a checkout without data, checkpoint files or detector files. It passed 444 and skipped the CUDA-only test. All 445 passed on the A10G. |
| Browser and camera | Headless Chrome reached the real app over loopback, uploaded a gallery photo, captured and submitted simulated camera video and stopped the server cleanly on both CPU and CUDA. The app health endpoint responded in about 0.51 s and 0.80 s, respectively. Physical webcam, workstation camera permissions, and end-to-end SSH forwarding remain manual checks. [Commands and checklist](app_setup.md#access-an-ec2-deployment) |
| Hosted CI | GitHub reported no pull-request, push or workflow-dispatch runs for the published Stage 3 tip. The workflow triggers on PRs to `main`, pushes to `main`, and manual dispatch. |
| Optional agent and final evaluation | The core app runs without the optional agent. The legacy formal runner’s synthetic and authorization checks passed. ConvNeXt support in that runner, protocol freeze, both held-out runs, final plots and report delivery are Stage 5 work. |

## Fresh validation and parity

Both rows are from fresh inference on all 2,500 hash-verified validation photos on the A10G. The population combines the 1,284-photo development partition and the 1,216-photo comparison partition. The adaptive run called the live detector on every photo and issued 5,472 classifier calls. Standalone issued 2,500 classifier calls and zero detector calls. Both modes produced image evidence for every photo with zero inference failures.

| Mode | Top-1 | Top-3 | Macro F1 | Accepted accuracy | Acceptance coverage | Localization coverage |
|---|---:|---:|---:|---:|---:|---:|
| Standalone | 93.00% | 97.04% | 0.9299 | 95.41% | 95.84% | — |
| Adaptive | 92.88% | 97.24% | 0.9288 | 95.31% | 92.88% | 80.76% |

For numerical comparison, the independent review’s stored standalone raw vectors were replayed through the frozen standalone policy. Its adaptive reference came from its archived live detector and classifier run. Fresh results matched both references across all 2,500 photos, including Top 3, thresholds and abstention reasons. Maximum probability delta was `0` across every returned evidence vector. The live adaptive comparison also matched detector confidences, IDs, boxes and crop geometry exactly. [Independent review protocol and methods](../experiments/classifier_improvement/results/experiment_summary.md)

Separately, app-versus-CLI checks used seven inputs on each device and ran both modes per input. These covered verified development validation photos with zero, one and three animals, a generated EXIF-orientation case and three approved development examples including a blank photo, a cat and a butterfly. App and CLI outputs matched exactly within each device. Across CPU and A10G, the 20 evidence records kept the same boxes, Top 3 and acceptance flags. The largest probability difference was `0.00011520` and the largest detector-confidence difference was `0.00136605`. Real missing and deliberately corrupted checkpoint and ONNX files produced setup warnings and no reward. Unsupported examples demonstrate why suggested species still require human review. The closed-set classifier can also return confident suggestions for unsupported inputs.

Reproduce the validation inference with fresh output directories. The Stage 4 run used the two paths below with a `-20261208` suffix. Use `--device cpu --samples 1` instead for the 25-image per-mode CPU latency smoke. The JSONL files carry per-image evidence and the `runtime.json` files carry timing and resource details.

```bash
OMP_NUM_THREADS=2 python Code/scripts/evaluate_improved_pipeline.py benchmark \
  --config Code/configs/identification_v2.json --device cuda:0 --samples 0 \
  --output outputs/classifier_review/stage4-cuda-standalone
OMP_NUM_THREADS=2 python Code/scripts/evaluate_improved_pipeline.py benchmark \
  --config Code/configs/inference_v2.json --mode adaptive --device cuda:0 --samples 0 \
  --output outputs/classifier_review/stage4-cuda-adaptive
```

Score the fresh records using the same label-independent selection rule as the independent validation. `summarize` reports accuracy and macro F1, and `operating_point` reports coverage and accepted accuracy.

```bash
PYTHONPATH=Code/src python - <<'PY'
import json
from pathlib import Path

from wildquest.evaluation.improvement import summarize
from wildquest.evaluation.live_v2 import operating_point, score_response
from wildquest.evaluation.pipeline_validation import validation_selection

rows, _, _ = validation_selection(Path("Code/configs"))
root = Path("outputs/classifier_review")
for branch, mode in (("standalone", "full_image"), ("adaptive", "adaptive")):
    with (root / f"stage4-cuda-{branch}/{mode}.jsonl").open() as stream:
        attempts = [json.loads(line) for line in stream]
    assert [attempt["photo_id"] for attempt in attempts] == [row["photo_id"] for row in rows]
    records = [score_response(row, {"response": attempt})
               for row, attempt in zip(rows, attempts, strict=True)]
    print(mode, summarize(records), operating_point(records))
PY
```

### Runtime measurements

Development runs used the EC2 `g5.xlarge` with four AMD EPYC 7R32 logical CPUs, about 15 GiB host RAM and the NVIDIA A10G. Times include image decode and warm inference, with file integrity and byte reads ahead of timing. Adaptive first request includes the detector’s lazy model load. CUDA context initialization was 142 ms for standalone and 224 ms for adaptive, measured separately. Peak host RSS includes preloaded benchmark images. The CPU and A10G runs used different sample sizes, and shared-host load varied. These are observations for the tested environment.

| Mode and device | Photos | Classifier init | Detector init | First request | Warm median / P95 | Peak host RSS | GPU process memory at end |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standalone CPU | 25 | 2.17 s | — | 0.74 s | 0.718 / 0.732 s | 695 MiB | — |
| Adaptive CPU | 25 | 2.01 s | 0.13 s | 8.63 s | 5.166 / 6.029 s | 1,418 MiB | — |
| Standalone A10G | 2,500 | 1.96 s | — | 0.53 s | 25.20 / 31.76 ms | 2,485 MiB | 578 MiB |
| Adaptive A10G | 2,500 | 1.96 s | 0.30 s | 1.62 s | 344.93 / 532.70 ms | 3,175 MiB | 1,626 MiB |

Peak PyTorch allocation was 234.49 MiB for each CUDA run. Process GPU memory was sampled at the end and includes detector runtime allocations. SPARROW used the CPU decoder for the lossless PNG inputs and ran MegaDetector on CUDA. This fallback is expected with the current adapter and contributes to request latency.

On the same 100 validation photo IDs used by the independent review, fresh A10G P95 was 34.30 ms for standalone and 504.11 ms for adaptive. The archived review measured 33.29 ms and 503.57 ms respectively. Reproduce the matched timing by using `--samples 4` with the commands above and fresh output directories.

## Proposed frozen configuration

| Item | Freeze candidate |
|---|---|
| Classifier | `convnext_small_384_v1`, torchvision ConvNeXt-Small, 384 × 384, 25 output classes, single-request FP32 inference |
| Checkpoint SHA-256 | `110f4846f6faf33284fb344cc4d7f390d80c450135b15301414e8a3c48a74e6f` |
| Classifier provenance SHA-256 | `b66aaee1b3f5c7be137bd725648d31b5fa87ba76b74d743c71a7392df71f6443` |
| Detector | MegaDetector V6 `MDV6-yolov10-e`, Sparrow Model Zoo `0.33.0`, ONNX 1280 × 1280 letterbox, animal threshold `0.20` |
| Detector ONNX SHA-256 | `9a9f22b85046496fb3b8cdb9b8ad27a4485bf6daf1f43de7fb10f9b44e702c13` |
| Detector manifest SHA-256 | `56ecf2dc6f43442d8710ea4d3d4b239b3032373fe6b85298a5befede3bb207fe` |
| Detector labels SHA-256 | `71bd370ed7edc514c5acfc2fc352363b17585fe6ea7934a32f8933776ba94171` |
| Frozen class mapping SHA-256 | `61af9ba52a7947a55139b8b0791577b35bb22e3319896a121f1396351cb0f42a` |
| Frozen dataset manifest SHA-256 | `077add77be30fd2766e3b955b04eec3b2c7dd5f737adba50cd7b8b1474e2d9e9` |
| Authoritative selected policies SHA-256 | `30051bbf60114409bf7becfb45225aa533e36abb2084b943dce7585e91836d31` |
| Preprocessing and ranking | EXIF-oriented RGB, bicubic resize shorter side to `439`, center crop `384 × 384`, ImageNet mean `(0.485, 0.456, 0.406)` and std `(0.229, 0.224, 0.225)`. Compute raw 25-way softmax once and rank in descending probability with ascending class ID as tie-breaker. |
| Gallery policy | Whole image only. Temperature `0.85`, confidence threshold `0.7624612054683995`, minimum margin `0`. |
| Adaptive policy | Preserve original boxes and indices, pad by `0.15` on each side and clip to the oriented image. Use whole-image fallback at zero boxes, fuse raw full and crop vectors at `0.50` each for a single box, and classify multiple crops independently with separate whole-image evidence. Temperatures `0.85` full image, `1.00` crop and `0.75` fusion. Confidence threshold `0.6085495976827207`, minimum margin `0`, and minimum padded crop side `16` pixels. Apply source calibration once after routing and fusion. |
| Inference acceptance at Stage 4 | Confidence and margin minima are inclusive. Small crops abstain. The current application governs automatic rewards under a separate eligible-evidence policy. [Discovery acceptance](discovery_acceptance.md) |
| Deployment runtime | Linux x86-64 `7.0.0-1018-aws`, Python `3.13.14`, A10G driver `595.99.02`, CUDA build `13.0`, cuDNN `9.24.0`, PyTorch `2.13.0+cu130`, torchvision `0.28.0+cu130`, `sparrow-engine-gpu==0.1.32`, `onnxruntime-gpu==1.25.1`, detector and classifier `cuda:0`, two Torch intra-op threads, matmul precision `highest`, cuDNN TF32 enabled. |
| Shared packages | Pillow `12.2.0`, NumPy `2.4.4`, pandas `3.0.5`, matplotlib `3.11.1`, Streamlit `1.67.0`, SQLite `3.46.1`. CPU uses PyTorch `2.13.0+cpu`, torchvision `0.28.0+cpu`, `sparrow-engine==0.1.32` and `onnxruntime==1.25.1`. |

## Hosted CI and operations

After approval and publication to the feature branch, a PR targeting `main` starts **CPU Tests & Integrity Checks**. Alternatively, run the checked-in workflow manually with repository write access. [GitHub workflow dispatch](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow)

```bash
gh workflow run ci.yml --repo ibrahimhamza01/WildQuest --ref feat/wildquest-v2-final
gh run list --repo ibrahimhamza01/WildQuest --workflow ci.yml --branch feat/wildquest-v2-final
```

The app is a single-installation journal. All browsers share its local profile and reviewers can approve their own captures. The server should stay behind the SSH tunnel. Camera testing with real hardware remains an operator task. Retention is local and optional. A missing original capture prevents approval, and SQLite and photo backups must travel together. [EC2 access and manual verification](app_setup.md#access-an-ec2-deployment)

## Stage 5 handoff

These were the Stage 4 handoff requirements. The completed freeze and held-out results are recorded in the [formal report](stage5b_final_report.md).

1. Keep the Issue #21 manifest, file-integrity, split authorization and no-overwrite safeguards. Add two explicit, versioned V2 modes to `Code/scripts/evaluate_final_model.py` and `final_runner.py`, using the shared production config, artifact and pipeline loaders. Preserve `classifier` and `pipeline` as legacy modes. V2 standalone needs the approved ConvNeXt preprocessing and probability adapter. V2 adaptive needs the original detector inventory, whole-image, crop and fused evidence, and inspection of every pinned detector file.
2. Freeze an image-level selection rule before loading either held-out split. The development rule selects the localized evidence when exactly one detector box was accepted and its localized result is available. Otherwise it selects independent whole-image evidence, including zero or multiple animals. Decide and record how partial responses and unavailable evidence affect denominators. Preserve per-stage errors and per-animal evidence even when there is a usable image-level result. A low-confidence result counts as abstained for the operating-point report and still contributes its ranking to raw recognition metrics.
3. Version the formal protocol, ledger exports and comparison checks to record the reviewed commit, runtime, loaded artifact and config hashes, V2 routing, calibration, labels and acceptance reasons. Validate the effective protocol before held-out image reads. Compare runs only when effective mode and protocol match. Keep a separate run ID per mode, with General and DMV results in separate immutable split directories.
4. Extend the formal report with raw and abstention-aware Top-1/Top-3, macro and weighted F1, per-class and wildlife-group tables, confusion matrices, accepted accuracy, acceptance and localization coverage, calibrated ECE and reliability plots, NLL, timing and failures. Export full 25-class probabilities, prediction source, review flags, and per-image diagnostics. Image-label localization coverage is the fraction with usable localized evidence. Object-level metrics require annotated boxes.
5. Exercise both V2 formal modes with synthetic fixtures and the frozen validation population. Reproduce the Stage 4 result and test the unchanged held-out guard, partial and missing outcomes, artifact mismatches and run comparison. Review the resulting candidate commit and the exact four formal run commands with the team. Authorization from the team is required before running either held-out split or delivering final scientific results.
