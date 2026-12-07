# WildQuest V2 computer vision

Streamlit uses the legacy crop pipeline and the existing observation and XP
workflow. V2 is available through the backend library and CLI. Runtime checks
use the frozen validation population. Formal V2 evaluation and Streamlit
integration are pending.

## Inference contract

Issue #20 found that requiring a detector box reduced end-to-end Top-1 from 82.00% to 63.48%. Fifteen percent crop padding recovered 105 correct predictions. Full-image classification correctly identified 336 of the 481 photographs without an accepted detection. V2 uses the full image for identification and requires detector evidence for localized suggestions.

- `full_image` executes the classifier alone and returns a whole-image suggestion.
- `legacy_crop` classifies individual unpadded detector boxes.
- `padded_crop` gives each box 15% context on each side.
- `crop_fallback` uses padded crops and returns a whole-image suggestion on zero detections.
- `adaptive` returns a separate whole-image suggestion and classifies every usable padded crop. A single accepted animal can use equal-weight probability fusion. For multiple animals every localized classification uses its own crop.

Localization returns the original half-open EXIF-oriented XYXY box, effective crop box and original detector confidence. The response exposes `status`, `localization_status`, `whole_image`, `localized`, call counts and stage-specific errors. Prediction records provide evidence source, all 25 probabilities, operational Top-3, class margin and review reasons. Detection IDs associate records inside one response. Independent detector executions can reorder or change the boxes. A future encounter service needs its own reconciliation across requests.

Keep one loaded `AdaptivePipeline` per reusable runtime. The CLI loads a fresh instance per invocation. V2 supplies `verification_status=pending_review` and `automatic_xp_eligible=false`. A whole-image fallback always remains a suggestion. Low score and small margin can flag a possible unsupported species for review. High confidence does not establish that a localized animal belongs to the 25 supported classes.

## V2 runtime

The default V2 configurations resolve model identity and the target-95%-accuracy
operating points from the [selected policies](../experiments/classifier_improvement/results/selected_policies.json).
Both use ConvNeXt-Small at 384 × 384 pixels. Preprocessing applies EXIF
orientation, RGB conversion, bicubic short-edge resize to 439 pixels, center
crop to 384 × 384, and ImageNet normalization in the frozen 25-species order.

| Workload | Temperature by source | Confidence cutoff | Minimum margin |
| --- | --- | ---: | ---: |
| Standalone identification | Full image 0.85 | 0.7624612054683995 | 0 |
| Adaptive discovery | Full image 0.85, crop 1.00, fusion 0.75 | 0.6085495976827207 | 0 |

Adaptive discovery uses MegaDetector V6 `MDV6-yolov10-e` at 0.20, with 15% crop
padding and a 16-pixel minimum padded crop side. The classifier emits raw
softmax scores for all classes. The pipeline averages the raw full-image and
crop vectors equally for single-animal fusion, then applies the fusion
temperature once. Whole-image evidence and individual crops use their own
temperatures once. Thresholds apply to the calibrated evidence.
Unsupported species and empty scenes can still receive high-confidence
suggestions. The selected zero minimum margin leaves the unsupported-species
status unassessed.

### Artifacts and CLI

Request the approved `best.pt` and matching `provenance.json` from the team.
Place both under `outputs/classifier_experiments/convnext_small_384_v1/`.
The default loader checks the checkpoint and sidecar before constructing the
model, verifies the frozen class order and preprocessing metadata, and loads
the state dictionary strictly.

| Artifact | SHA-256 |
| --- | --- |
| `best.pt` | `110f4846f6faf33284fb344cc4d7f390d80c450135b15301414e8a3c48a74e6f` |
| `provenance.json` | `b66aaee1b3f5c7be137bd725648d31b5fa87ba76b74d743c71a7392df71f6443` |
| MegaDetector `1/model.onnx` | `9a9f22b85046496fb3b8cdb9b8ad27a4485bf6daf1f43de7fb10f9b44e702c13` |
| MegaDetector `manifest.toml` | `56ecf2dc6f43442d8710ea4d3d4b239b3032373fe6b85298a5befede3bb207fe` |
| MegaDetector `labels.txt` | `71bd370ed7edc514c5acfc2fc352363b17585fe6ea7934a32f8933776ba94171` |

Place the unpacked detector at the path named in
[inference_v2.json](../configs/inference_v2.json). See the detector setup
for the CPU and CUDA runtime packages. [Detector setup](inference_pipeline.md)

```bash
photo=outputs/cv_improvement/negatives/mixed.jpg
python Code/scripts/predict_image_v2.py --mode full_image --image "$photo"
python Code/scripts/predict_image_v2.py --image "$photo"
```

Supply your own photograph or use the approved mixed scene above. The default
device is `cuda:0`. Pass `--device cpu` with the CPU runtime. Standalone
identification skips detector initialization. Exit code 3 means partial
evidence with an inference failure, and exit code 1 means an error without a
usable result. An adaptive detector setup failure can still return whole-image
evidence.

Use the corresponding EfficientNet configuration for an explicit rollback or
baseline reproduction. The existing crop-only CLI modes and the benchmark
command without `--config` continue to default to the historical EfficientNet
configuration.

```bash
python Code/scripts/predict_image_v2.py --config Code/configs/identification_v2_efficientnet.json --image "$photo"
python Code/scripts/predict_image_v2.py --config Code/configs/inference_v2_efficientnet.json --image "$photo"
```

### Reuse a classifier and verify the runtime

Load the V2 configuration with `load_v2_config` and create one classifier per
device with `load_v2_classifier`. Pass the same classifier and its `species`
to both pipelines. Each pipeline owns its mode-specific policy. The adaptive
pipeline receives a detector from `load_v2_detector(adaptive["detector"], device)`.
Keep the loaded pipelines across
requests and use `AdaptivePipeline.predict(...).to_dict()` for the response.
When running from a source checkout, put `Code/src` on `PYTHONPATH`. Include the
selected policies file and both default configs with the backend deployment.

```python
from wildquest.inference.adaptive import AdaptivePipeline, AdaptivePolicy
from wildquest.inference.v2 import load_v2_classifier, load_v2_config

identification = load_v2_config("Code/configs/identification_v2.json")
classifier = load_v2_classifier(identification, device="cpu")
standalone = AdaptivePipeline(
    classifier, classifier.species, policy=AdaptivePolicy(**identification["policy"]),
)
result = standalone.predict("photo.jpg", mode="full_image").to_dict()
```

For a matched runtime check, use the default V2 configs and four frozen
validation photos per species. Use fresh output directories for each command.
Pass `--samples 0` for the full frozen validation population.

```bash
python Code/scripts/evaluate_improved_pipeline.py benchmark --config Code/configs/identification_v2.json \
  --device cuda:0 --samples 4 --mode full_image --output outputs/cv_improvement/stage1-identification
python Code/scripts/evaluate_improved_pipeline.py benchmark --config Code/configs/inference_v2.json \
  --device cuda:0 --samples 4 --mode adaptive --output outputs/cv_improvement/stage1-discovery
```

Stage 1 reproduced the independent validation results on the NVIDIA A10G.
Both modes matched all 2,500 reference results with a maximum probability
delta of zero. This comparison used the verified detector trace for adaptive
inference. A separate live adaptive run matched all 100 responses on the
fixed latency sample, including detector confidences and boxes.

| Mode | Validation Top-1 | Validation Top-3 | Macro F1 | Live P95 / PR #35 P95 |
| --- | ---: | ---: | ---: | ---: |
| Standalone | 93.00% | 97.04% | 0.9299 | 34.50 / 33.29 ms |
| Adaptive | 92.88% | 97.24% | 0.9288 | 499.91 / 503.57 ms |

Adaptive accepted accuracy was 95.31% at 92.88% acceptance coverage.

### Subsequent Streamlit integration

- Add an explicit V2 provider and route for identification and adaptive localization. Reuse the loaded models for each configured runtime. Keep existing sessions on their recorded backend and model provenance, including checkpoint and detector identities and their effective settings.
- Render `whole_image` as photo-level evidence. Create animal cards only from entries in `localized` with a valid original detector box. Use `detection.box` for the source outline and `crop_box` for the classifier view. Both use EXIF-oriented pixels. Normalize by the oriented width and height at the UI boundary. Keep source, detector index, calibration metadata, probabilities, abstention and errors with the evidence. Handle `not_requested`, zero detections and detector failure as distinct localization outcomes.
- Keep every V2 suggestion in a review-only flow until independently confirmed, including high-confidence localized suggestions. `ObservationService.record` uses confidence to determine immediate verification and XP and does not read V2 review flags. Gate submissions before that call. Preserve the calibrated confidence and use the existing verification and XP rules. Whole-image suggestions alone cannot create localized animals or enter the automatic observation path.
- Persist the detection plan before classification or recording so recovery can reuse stable submission and animal IDs. Retain the full-image evidence needed to resume fusion against the same oriented upload and selected model settings. Preserve the app-generated observation request ID and exact payload across retries. A fresh inference can reorder detections. Its response-local `detection_id` and detector index are association keys within that response.

### Subsequent V2 final evaluation

- Add explicit V2 modes to the formal runner and version the protocol and prediction schema so existing classifier and pipeline runs retain their original meaning. The legacy CV and final evaluation protocols require the ImageNet center-crop transform they report. Compare experimental transforms through the dedicated candidate evaluation.
- Freeze the selected checkpoint, detector bundle and label hashes, manifest and mapping hashes, EXIF preprocessing, runtime and numeric precision. Record the routing, box padding, fusion, calibration, abstention and tie handling. Verify the effective configuration through the existing held-out authorization and image-integrity gates before opening authorized images.
- Use one label-blind image prediction per sample. The V2 validation rule chooses the sole localized suggestion when exactly one accepted box produced usable evidence and uses the whole-image suggestion otherwise. Freeze the denominator and handling of unavailable, partial and abstained results. Report raw Top-1, Top-3 and macro F1 alongside acceptance accuracy and coverage, localization coverage and runtime errors. Keep source and scope auditable. Image-level annotations support image recognition scoring, while object-level localization metrics require box annotations.
- Validate schemas and protocol checks with synthetic fixtures and approved validation data before a separate authorized formal run. Keep General and DMV reports separate and compare only runs with matching protocols.

## Frozen validation protocol

All parameter updates use the 18,750 training photographs. The SHA-256 of `wildquest-v2:42:<observation UUID>` assigns an observation to development or comparison using the parity of its first eight bytes. The partitions contain 1,284 and 1,216 photographs. Development validation selects candidate epochs, routing and confidence thresholds. The comparison partition checks those choices. Issue #20 and baseline training already used the entire validation population. All results here are development evidence. The general and DMV test photos remain reserved for Issue #21.

The replay checks Issue #20 artifact digests, the complete selection, attempt settings and provenance, and all frozen photo IDs and probabilities against the prediction CSV. Candidate scoring decodes the selected validation files, checks their SHA-256 and EXIF dimensions, then reuses the historical detector boxes after verifying geometry and the primary crop. Crop conditional metrics divide by successful classifications. End-to-end metrics count every attempted photograph. Image-level adaptive scoring uses fusion on single-box photos and the whole-image suggestion on zero or multiple boxes. Multi-animal species results cannot be scored individually from image-level labels.

Prioritize development Top-1 and macro F1, then check that the comparison partition supports the change and that group and confidence results are acceptable. Judge detectors on downstream recognition, group coverage, manual localization examples and runtime. Image-level coverage measures the presence of an accepted box. Object-level recall, precision and mAP require object annotations.

## Historical probability replay

| Policy | Development Top-1 | Comparison Top-1 | All Top-1 | All Top-3 | All macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full image and full-first | 82.48% | 81.50% | 82.00% | 92.84% | 0.821 |
| Mandatory zero-padding crop | 63.24% | 63.73% | 63.48% | 72.04% | 0.696 |
| Mandatory padded crop | 67.68% | 67.68% | 67.68% | 74.68% | 0.741 |
| Padded crop with zero-detection fallback | 80.53% | 81.74% | 81.12% | 91.48% | 0.813 |
| Single-box fusion, 25% full image | 82.79% | 82.57% | 82.68% | 93.60% | 0.828 |
| Single-box fusion, 50% full image | **84.58%** | **83.96%** | **84.28%** | 93.64% | **0.844** |
| Single-box fusion, 75% full image | 83.64% | 82.81% | 83.24% | 93.76% | 0.833 |
| Equal fusion when full margin < 0.60 | 84.27% | 83.63% | 83.96% | 93.56% | 0.840 |

Equal fusion added 57 correct Top-1 suggestions over the original full-image path. The replay uses cached probabilities. The runtime benchmark executes the backend and times decode, detection and classification.

## Detector comparison

Grounding DINO uses official Transformers 5.14.1, the compatible version already installed in `dl-venv`, and local safetensors from `IDEA-Research/grounding-dino-tiny` revision `a2bb814dd30d776dcf7e30523b00659f4f141c71`. The weights are Apache 2.0. Credit goes to Liu et al. and IDEA-Research. The run uses CUDA FP32, box threshold 0.35, text threshold 0.25 and deterministic cross-prompt NMS at 0.50 IoU. Each photo receives the same labels through the upstream processor. The fixed labels are animal, mammal, bird, reptile, amphibian, frog, turtle, snake and lizard. The adapter uses only pixels and its fixed prompt inventory. The model file hashes are in `grounding-dino-tiny/provenance.json`. [Model card](https://huggingface.co/IDEA-Research/grounding-dino-tiny) · [Transformers reference](https://huggingface.co/docs/transformers/model_doc/grounding-dino)

| Same 250 photos | Coverage | Conditional Top-1 | End-to-end Top-1 | End-to-end Top-3 | End-to-end F1 | Multi-box |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MegaDetector, 15% padding | 81.6% | 83.33% | 68.00% | 77.20% | 0.741 | 55 |
| Grounding DINO Tiny, 15% padding | 62.0% | 82.58% | 51.20% | 58.00% | 0.620 | 19 |

DINO detected 12 of 20 amphibian photos versus 9 for MegaDetector. The reptile counts were 24 of 40 versus 25. On the A10G, median DINO detector latency was 197.67 ms and median end-to-end primary-crop latency was 213.66 ms. The first matched attempt exposed a pinned processor edge case where zero boxes returned one empty decoded label. The adapter handles empty boxes before matching labels. The clean matched run completed 250 attempts with zero model or input errors.

The matched manual audit includes a well-isolated small frog, a recognizable frog crop confused with the other species, a tiny subject among floating vegetation and a white-waterbird detection in a Painted Turtle-labeled photo. The audited images are a targeted unblinded sample. See `dino-matched-v2/audit/manual_review.csv`.

The complete 2,500-photo comparison confirmed the coverage trade-off. DINO detected
1,541 photos (61.64%), classified 1,257 correctly for Top-1 (50.28%), reached
56.48% Top-3 and 0.615 end-to-end macro F1. The padded MegaDetector path detected
2,019 (80.76%), correctly classified 1,692 (67.68%), reached 74.68% Top-3 and
0.741 macro F1. DINO covered 100/200 amphibian photos and 215/400 reptile photos.
MegaDetector covered 99/200 and 251/400. The matched amphibian gain shrank to
one photo and both detectors got 79 amphibian labels correct. DINO made 39
fewer correct reptile predictions.

After NMS, DINO produced 195 multi-box images. Twelve had ten or more boxes and
the maximum was 46. Its accepted boxes had median confidence 0.404 and p95
0.500. MegaDetector at 0.20 produced 442 multi-box images, 18 with at least ten
and a maximum of 33. Its accepted boxes had median confidence 0.824 and p95
0.966. DINO had zero accepted pairs with IoU at least 0.50 compared with 148
MegaDetector images with such a pair. Overlap can arise from adjacent animals
or duplicates. The confidence scales are detector-specific. The full DINO
pass resumed after 741 attempts and finished with no infrastructure failures.
Its 304.46 ms full-run median included contention from other experiments. The
short matched run gives a cleaner DINO speed estimate. MegaDetector remains
the selected localization detector.

DINO localized the cat and butterfly, assigning supported wildlife
suggestions to their crops. It emitted zero boxes on the photographed dog,
blank frame and forest trail. It independently suggested Canada Goose and
Mallard for two localized animals in the external mixed scene. The smoke
set demonstrates the distinction between localization and verified supported
species. Its size precludes estimating open-set or false-positive rates.

## Continuation and crop eligibility

Both EfficientNet-B0 candidates load the epoch 11 WildQuest checkpoint, including the head. Both train the last four backbone blocks and head, with frozen earlier BatchNorm statistics. Optimization uses AdamW, head LR 0.0001, backbone LR 0.00003, weight decay 0.0001, batch size 32, seed 42, cosine learning-rate decay and patience 3 within an eight-epoch budget. CUDA training uses AMP and channels-last. Development validation uses FP32. The transform is the existing mild random resized crop and horizontal flip for training and the deterministic ImageNet center crop for evaluation.

C1 uses full training images. C2 keeps the same image population and samples a padded alternate with probability 0.5 when an eligible cache entry exists. The crop cache uses one MegaDetector animal box at threshold 0.20, confidence at least 0.45, original side lengths at least 64 pixels and area from 2.5% to 85% of the oriented photo. This removes ambiguous multiple boxes. The cache stores geometry so training extracts crops from the same verified image pixels without a detector call per epoch. Difficult images remain full views. No classifier agreement filter biases crop selection. Image labels provide weak crop supervision.

The 250-photo pilot took 91.97 seconds and yielded 127 candidates. The extrapolated full training cache would take about 115 minutes on the observed runtime. The extension used 80 training photos per class and yielded 965 eligible crops out of 2,000. The active continuation of the cache took 735 seconds to process the remaining 1,490 records. Pilot audit pairs showed recognizable frogs, turtles, snake and skink and also documented blur, infrared saturation and secondary animals. Per-photo cache entries retain source checksums, class IDs, box and crop geometry, eligibility, exclusion reason and detector configuration fingerprint. Candidate artifacts include best and last checkpoints plus scheduler, optimizer, Torch and data-loader RNG state. Resume skips fully recorded crops and restarts training at the last completed epoch.

## Preprocessing

Aspect-ratio-preserving bicubic resize fits the full image into a 224-pixel square
and centers it on rounded ImageNet-mean RGB fill. A full validation pass of the
baseline checkpoint measured 73.72% Top-1, 88.96% Top-3 and 0.738 macro F1, versus
82.00%, 92.84% and 0.821 from the original center crop. The observed Top-1 drop
is 207 images. Both continuations keep center cropping. New checkpoints declare
their preprocessing and legacy checkpoints default to the original transform.

## Completed training and configuration selection

| Candidate | Completed epochs | Best epoch | Best development Top-1 | Completed epoch time | Best checkpoint |
| --- | ---: | ---: | ---: | ---: | --- |
| C1, full images | 8 | 5 | 83.41% | 27m 20s | `outputs/cv_improvement/c1/best.pt` |
| C2, mixed views | 5 | 2 | 82.48% | 16m 19s | `outputs/cv_improvement/c2/best.pt` |

C1 resumed twice after SIGTERM, using the last complete epoch. The durations
sum completed training and development-validation epochs and exclude interrupted
work. Training throughput ranged from 77–151 images/s for C1 and 83–129 images/s
for C2 under varying host contention. Recorded peak Torch allocations were
about 414 MiB for both. The run directories retain `last.pt`, `history.csv` and
`learning_curves.png`. C1's training accuracy rose to 94.01% as development
Top-1 peaked at 83.41% and development loss flattened. C2's training accuracy
rose to 93.32% while development Top-1 declined after epoch 2, which triggered
patience-based stopping after epoch 5.

C2 used 446–497 crop views per epoch, 2.38–2.65% of the entire training population.
The cache admitted 52/160 amphibian and 130/320 reptile photos. All remaining
training examples retained full-image views. This is a limited crop-exposure
experiment. It does not establish that a substantial full-image and crop
training mixture is ineffective. The result applies to the actual eligibility
policy and cache.

| Classifier or policy on all 2,500 photos | Top-1 | Top-3 | Macro F1 | Coverage |
| --- | ---: | ---: | ---: | ---: |
| Original checkpoint, full image (matched batch) | 82.00% | 92.80% | 0.821 | — |
| C1, full image | **82.64%** | **93.24%** | **0.827** | — |
| C2, full image | 81.84% | 92.92% | 0.819 | — |
| Original checkpoint, zero-padding primary crop | 63.48% | 72.04% | 0.696 | 80.76% |
| Original checkpoint, padded primary crop | 67.68% | 74.68% | 0.741 | 80.76% |
| C1, padded primary crop | 66.24% | 74.28% | 0.724 | 80.76% |
| C2, padded primary crop | 66.64% | 74.48% | 0.728 | 80.76% |
| DINO + original checkpoint, padded primary crop | 50.28% | 56.48% | 0.615 | 61.64% |
| Original checkpoint, equal-weight adaptive | **84.28%** | 93.60% | **0.844** | 80.76% |
| C1, equal-weight adaptive | 84.24% | 94.28% | 0.842 | 80.76% |
| C2, equal-weight adaptive | 84.24% | 93.64% | 0.843 | 80.76% |

Matched classifier comparisons use batch 32 per view with the same transforms
and boxes. Issue #20 used batch one and recorded 92.84% Top-3 for the full
path and 93.64% for the replayed equal-weight adaptive path. The batched repeat
preserved Top-1 and changed one Top-3 membership per path.

The PR #30 identification baseline uses C1 through
`Code/configs/identification_v2_efficientnet.json`. It gained 16 Top-1 matches over the
baseline, including four on the comparison partition. It gained five
amphibian and three reptile matches overall. The PR #30 adaptive baseline uses the original checkpoint
with MegaDetector at 0.20 for localized requests through
`Code/configs/inference_v2_efficientnet.json`. Both fine-tuned models lost conditional
padded-crop accuracy (83.80% original, 82.02% C1, 82.52% C2). In adaptive
mode, C1 tied the original on comparison Top-1 and improved Top-3 while
its isolated crop accuracy and reptile group result were weaker. C2 led
the single-model adaptive options on development but trailed the original
by five Top-1 matches on comparison.

A bounded cross-checkpoint replay used C1 for full images and the original
checkpoint for crops. It reached 85.00% Top-1 and 0.850 macro F1 on aggregate
validation. It added three comparison Top-1 matches, with one fewer comparison
Top-3 match than the original adaptive policy. The small comparison gain
did not justify loading both classifier checkpoints for one localization
request.

The selected adaptive policy added 520 correct suggestions and 20.80
percentage points over the original required crop. It increased amphibian
Top-1 from 37.00% to 76.50% and reptile Top-1 from 54.25% to 88.25%.
Coverage for localization stays at 80.76%, with 49.50% amphibian and 62.75%
reptile coverage. The architecture recovers unsupported-by-detector
photographs as suggestions, leaving localization quality and coverage
as separate goals. The 85% full-image Top-1 and 94% full-image Top-3 targets
were missed. The selected adaptive recognition met overall Top-1 and macro
F1 targets.

## Calibration and review

The development partition fits one temperature by minimizing negative
log-likelihood over a fixed 0.65–1.75 grid in 0.05 increments. The same
development data selects the lowest tested confidence threshold with at
least 95% supported-class accepted accuracy. The comparison measurements
below apply the frozen development choices. ECE uses ten bins. Crop
statistics are conditional on having a classified primary crop. Fusion
statistics use the single-detection photos where fusion runs.

| Source | Temperature | Review cutoff | Comparison ECE before → after | Accepted accuracy | Coverage | Review rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 full-image identification | 1.50 | 0.65 | 0.0635 → 0.0157 | 93.35% | 76.73% | 23.27% |
| Original whole-image suggestion | 1.50 | 0.70 | 0.0617 → 0.0135 | 95.22% | 72.20% | 27.80% |
| Original padded primary crop | 1.60 | 0.65 | 0.0611 → 0.0239 | 95.87% | 78.74% | 21.26% |
| Original equal-weight fusion | 1.00 | 0.50 | 0.0290 → 0.0290 | 92.45% | 89.60% | 10.40% |

Temperatures change scores and preserve the operational rank. On full
validation, the original full-image classifier made 64 mistakes above the
descriptive 0.90 score cutoff. C1 made 60 at the same raw cutoff and 19
after temperature scaling. The drop from 60 to 19 concerns confidence on
errors. The underlying predicted classes are unchanged. C2 made 65 raw
high-confidence errors. Reliability and confidence plots are in the
`confidence-*` directories. The runtime surfaces the calibrated score,
raw confidence, source, full/crop disagreement where available, and
small-margin or geometry flags. Its review policy also checks margin
and geometry, so the table isolates the score cutoff alone.

A future application reviewer should independently verify that the
box contains the supported species before awarding XP. Use the score,
margin, disagreement and box size to prioritize review. Whole-image
suggestions remain pending. A high closed-set score can still
misidentify an unsupported animal. The verification status, localization
outcome, and identification abstention are separate fields.

## Full live validation, December 3, 2026

The verification ran the selected CUDA backend on all 2,500 validation
photos, in the same order as the replay. Each input was opened from the frozen
validation inventory and checked against its recorded SHA-256 before decoding.
The scorer selects the sole localized suggestion when the detector reports
exactly one accepted box and that suggestion exists. Otherwise it selects the
whole-image suggestion. It makes this decision before reading the class label,
without ranking the animals against one another. If the chosen evidence is
unavailable, the photo remains in the denominator.

| Recognition policy | Correct Top-1 | Top-1 | Correct Top-3 | Top-3 | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical equal-fusion replay | 2,107 | 84.28% | 2,341 | 93.64% | 0.84350 |
| Live, raw recognition | 2,107 | 84.28% | 2,341 | 93.64% | 0.84350 |
| Live, abstention-aware | 1,874 | 74.96% | 1,951 | 78.04% | 0.83402 |

Raw recognition scores the selected ranking including flagged suggestions.
Abstention-aware recognition counts reviewed and unavailable suggestions as
misses across the full population. In the following table, accepted accuracy
scores only selected suggestions with no review reasons. Coverage and review
rate divide by all attempted photos. Acceptance is an offline recognition
metric. All V2 suggestions remain pending verification.

| Partition | Attempted | Accepted | Accepted Top-1 | Coverage | Review rate | Localization coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All validation | 2,500 | 1,983 | 94.50% | 79.32% | 20.68% | 80.76% |
| Development | 1,284 | 1,018 | 95.19% | 79.28% | 20.72% | 80.69% |
| Comparison | 1,216 | 965 | 93.78% | 79.36% | 20.64% | 80.84% |

Accepted Top-3 was 98.39% overall and 98.34% on comparison. All 2,500 photos
produced image-level evidence. The backend made 2,500 detector calls and
5,472 classifier calls with zero runtime errors. There were 481 zero-box
whole-image suggestions, 1,577 single-box fusion selections, and 442
multi-box photos with independently classified crops and a separate
whole-image selection. The 2,019 photos with localized evidence contained
2,972 crop suggestions, of which 794 abstained. These counts measure evidence
availability. The labels are per photo, so they cannot measure individual
animal recognition or object-level localization quality.

| Wildlife group | Photos | Raw Top-1 / Top-3 | Raw macro F1 | Abstention-aware Top-1 / Top-3 | Abstention-aware macro F1 | Accepted accuracy | Acceptance coverage | Localization coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Amphibian | 200 | 76.50% / 97.50% | 0.761 | 65.00% / 75.00% | 0.739 | 86.67% | 75.00% | 49.50% |
| Bird | 1,100 | 85.82% / 93.36% | 0.862 | 76.73% / 78.55% | 0.851 | 95.91% | 80.00% | 89.27% |
| Mammal | 800 | 82.13% / 92.25% | 0.818 | 71.50% / 75.25% | 0.808 | 92.86% | 77.00% | 85.88% |
| Reptile | 400 | 88.25% / 95.25% | 0.885 | 82.00% / 83.75% | 0.888 | 97.33% | 84.25% | 62.75% |

Group macro F1 averages the full-population class F1 scores in each
group. The 25-class report includes counts, raw and gated Top-1/Top-3,
precision, recall, F1, and coverage. The audit artifacts are under
`outputs/cv_improvement/live-validation-v2/`. See `species.csv`,
`wildlife_groups.csv`, `partitions.csv`, `selected_sources.csv`, and the
raw and abstention-aware confusion matrices.

### Replay reconciliation and policy checks

There were zero differences in box counts, ordered boxes and detector scores,
oriented image sizes, selected evidence source, Top-1 class IDs, or ordered
Top-3 IDs. All full-image vectors, all 1,577 comparable single-crop vectors,
and all selected pre-calibration vectors matched the historical values exactly.
The verification independently recomputed each accepted crop's clipped padded
box, checked its detection association, checked the 50/50 fusion against the
traced model outputs, and checked source-specific calibration, review reasons
and scope. There were zero audit mismatches. The per-photo evidence is in
`live_responses.jsonl` and `paired.csv`. The previous batched evaluation's
one-photo Top-3 change remains separate from this single-image comparison.

The association fix rejects all records with a duplicated detector index.
An unambiguous detection keeps its own ID, box and score even when a different
crop fails. The guard was added after collection. Feeding the captured live
model outputs through the final policy reproduced all 2,500 responses
exactly, and a focused partial-failure test checks a failure between two
successful crops. This check uses the captured outputs to verify equivalence
after the fix. The live metrics above are from the actual GPU sweep.

### Frozen calibration verification

Refitting the calibration artifacts with the designated development IDs
reproduced all four shipped operating points. The 1,216-photo comparison
partition was used only for evaluation. These are confidence-cutoff results
for each calibration population. The complete live policy also checks margin
and crop geometry.

| Calibration source | Temperature | Cutoff | Comparison accepted accuracy | Coverage | Review rate | Comparison mistakes at ≥0.90, raw → returned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original full-image scores | 1.50 | 0.70 | 95.22% | 72.20% | 27.80% | 30 → 9 |
| Original padded primary crops | 1.60 | 0.65 | 95.87% | 78.74% | 21.26% | 25 → 8 |
| Original single-box fusion | 1.00 | 0.50 | 92.45% | 89.60% | 10.40% | 7 → 7 |
| C1 full-image identification | 1.50 | 0.65 | 93.35% | 76.73% | 23.27% | 31 → 10 |

The live comparison partition fell below the previous 95% target at
905 correct out of 965 accepted. Acceptance coverage was similar to
development. At the frozen fusion cutoff alone, accepted fusion mistakes
increased from 30/726 on development to 52/689 on comparison. With the full
live review rules, fusion mistakes increased from 25/712 to 43/670. The
development target describes the data used to select the cutoff. Its
comparison performance depends on the errors in that partition. No cutoff
was revised in response. The selected live predictions made 37 raw
high-confidence mistakes at the descriptive 0.90 cutoff and 21 after
calibration. Comparison counts were 16 and 9.

Run a fresh historical EfficientNet verification sweep using the provisioned
models and host CUDA access. This command reads only the validation image
split. Use a fresh output directory. `--resume` continues an interrupted
sweep with matching inputs, and `--report-only` regenerates reports without
model execution. Archived reports can resolve the original config hash to
the byte-identical EfficientNet config at its new path.

```bash
source ~/dl-venv/bin/activate
python Code/scripts/evaluate_live_v2.py --config Code/configs/inference_v2_efficientnet.json \
  --output outputs/cv_improvement/live-validation-repro
```

### Backend integration reproduction, December 6, 2026

The integrated adaptive backend reproduced all 2,500 original responses and
model traces on the NVIDIA A10G, with zero runtime failures and zero policy
audit mismatches. The new run is in
`outputs/cv_improvement/v2-backend-integration-live-20261206`. The live
runner verifies the complete selected policy and records code and artifact
hashes for resumption.

The separate detector-free C1 run is in
`outputs/cv_improvement/v2-backend-integration-c1-20261206`. It classified
the same 2,500 photos with zero detector calls and zero runtime failures.
Single-photo inference reached 82.64% Top-1, 93.20% Top-3, and 0.8270 macro F1.
The earlier batch-32 run had one additional correct Top-3 prediction.
All 100 overlapping responses matched the earlier single-photo C1 benchmark.

## Selected backend runtime and external checks

The final benchmarks ran on the A10G with four validation photos per species,
a shared seed and photo order, three unscored warm-ups and two Torch CPU
threads. Latencies include EXIF decode and model execution. They exclude
file integrity I/O and JSON serialization. Full and adaptive requests were
timed in different fresh processes, including a first request after setup.
Padded and fallback modes share the warmed detector process after the unpadded
crop benchmark. SPARROW decoded temporary PNGs on the CPU when NVJPEG could
not decode them. Its model executed on the A10G.

| Mode over 100 photos | Median | P95 | First request | Detector calls | Classifier calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| C1 identification | 22.73 ms | 29.95 ms | 441.87 ms | 0 | 100 |
| Unpadded legacy crop | 332.23 ms | 479.58 ms | 1,551.09 ms | 100 | 155 |
| Padded crop | 332.16 ms | 479.22 ms | 357.50 ms, warmed model | 100 | 155 |
| Crop with full fallback | 334.16 ms | 482.49 ms | 356.47 ms, warmed model | 100 | 169 |
| Selected adaptive | 347.46 ms | 494.11 ms | 1,566.72 ms | 100 | 255 |

The selected localization process spent 225 ms initializing CUDA, 262 ms
loading EfficientNet and 314 ms setting up its detector runtime. The
identification process spent 235 ms initializing CUDA and 318 ms loading
EfficientNet. Process GPU memory at the end was 362 MiB for identification
and 1,412 MiB for adaptive. Peak allocated Torch CUDA memory was 34.3 MiB
for both, which excludes SPARROW. Peak RSS was 1.51 GiB and 2.19 GiB
respectively. The adaptive run returned 86 images with detections, 14 with
whole-image fallback, nine abstained localization outcomes and zero runtime
errors. Review flags leave ranking available for recognition analysis.

On the external smoke set, MegaDetector returned zero boxes on the blank
image, empty trail and butterfly. It localized the real cat and dog. The
cat received a red fox suggestion and the dog triggered abstention after an
incorrect Northern Cardinal suggestion. Neither animal is a supported class.
In the mixed image, localized crops independently suggested Canada Goose
and Mallard correctly. A vegetation-heavy third box received an abstained
groundhog suggestion. The CLI and reusable library both produced structured
results; all suggestions were pending review and ineligible for automatic XP.

## Artifact integrity

`outputs/cv_improvement/integrity.json` records frozen artifact and model
SHA-256 values. The final values for the historical artifacts matched Issue
#20. Image work used exact verified training and validation paths or the
external smoke set. Split counts were checked from metadata. No held-out
image files were opened or hashed. Output folders are Git-ignored.

| Model artifact | SHA-256 |
| --- | --- |
| `outputs/baselines/efficientnet_b0_v1/best.pt` | `4064fa607c19dba134becf5fef2ed2cf95df176595b8406db02c3dcc9c9f8646` |
| `outputs/cv_improvement/c1/best.pt` | `8e5bdb0bd978b37f73360969665d298d0867feee37633f014f09eaa1b2fbf2a2` |
| `outputs/cv_improvement/c2/best.pt` | `ae50e6ff35ebd4afdd7f8ac01d0118144d973fb79ae429c27aa57e28c3e9db4d` |
| `outputs/detection/model-zoo-0.33.0.ciHmFu/MDV6-yolov10-e/1/model.onnx` | `9a9f22b85046496fb3b8cdb9b8ad27a4485bf6daf1f43de7fb10f9b44e702c13` |
| `outputs/cv_improvement/grounding-dino-tiny/model.safetensors` | `1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3` |

The manifest is `077add77be30fd2766e3b955b04eec3b2c7dd5f737adba50cd7b8b1474e2d9e9`.
The class mapping is `61af9ba52a7947a55139b8b0791577b35bb22e3319896a121f1396351cb0f42a`.
The follow-up passed 152 focused tests across nine suites and all 237
regression tests, with zero failures or skips. The tests use synthetic
images and model doubles or locally initialized test models.

The implementation review also corrected the benchmark's detector-free
default for identification configurations and moved CLI policy validation
before model initialization so configuration errors report at the input stage.
Confidence reporting now uses the development recommendation already returned
by the shared evaluator. The recomputed parameters match the shipped values.
The final adaptive CLI smoke test ran against the existing mixed-species
photo on the A10G. The detector-free identification benchmark default also
ran on CPU with zero detector calls.


## Reproduce

From the repository root activate the existing environment with `source ~/dl-venv/bin/activate`. Commands use new ignored directories. Use host CUDA access when the sandbox hides the GPU.

```bash
base=outputs/baselines/efficientnet_b0_v1/best.pt
out=outputs/cv_improvement
python Code/scripts/evaluate_improved_pipeline.py retrospective --output "$out/repro-replay"
python Code/scripts/evaluate_improved_pipeline.py benchmark --samples 1 --checkpoint "$base" --output "$out/repro-smoke"
python Code/scripts/provision_grounding_dino.py
python Code/scripts/evaluate_wildlife_detector.py --output "$out/repro-dino-matched"
python Code/scripts/evaluate_wildlife_detector.py --samples 0 --output "$out/repro-dino-full"
python Code/scripts/prepare_training_crops.py --samples 10 --output "$out/repro-crops"
python Code/scripts/prepare_training_crops.py --samples 80 --output "$out/repro-crops"
python Code/scripts/train_improved_classifier.py --output "$out/c1"
python Code/scripts/train_improved_classifier.py --output "$out/c2" --crop-cache "$out/repro-crops"
python Code/scripts/evaluate_classifier_candidates.py --checkpoint "$base" --full-only --letterbox --output "$out/repro-letterbox"
python Code/scripts/evaluate_classifier_candidates.py --checkpoint "$out/c1/best.pt" --output "$out/repro-eval-c1"
python Code/scripts/evaluate_classifier_candidates.py --checkpoint "$out/c2/best.pt" --output "$out/repro-eval-c2"
python Code/scripts/evaluate_classifier_candidates.py --checkpoint "$base" --output "$out/repro-eval-baseline"
python Code/scripts/evaluate_improved_pipeline.py cross-checkpoint --full-attempts "$out/repro-eval-c1/full_image/attempts.jsonl" --crop-attempts "$out/repro-eval-baseline/crop_t020_p015/attempts.jsonl" --output "$out/repro-cross"
python Code/scripts/analyze_improved_confidence.py --attempts "$out/repro-eval-c1/full_image/attempts.jsonl" --output "$out/repro-c1-confidence"
python Code/scripts/analyze_improved_confidence.py --attempts "$out/repro-eval-baseline/fusion_050/attempts.jsonl" --prediction-source fusion --output "$out/repro-fusion-confidence"
python Code/scripts/analyze_improved_confidence.py --attempts "$out/repro-eval-baseline/crop_t020_p015/attempts.jsonl" --output "$out/repro-crop-confidence"
python Code/scripts/evaluate_improved_pipeline.py benchmark --config Code/configs/identification_v2_efficientnet.json --samples 4 --mode full_image --output "$out/repro-full-runtime"
python Code/scripts/evaluate_improved_pipeline.py benchmark --samples 4 --mode adaptive --output "$out/repro-adaptive-runtime"
python Code/scripts/evaluate_improved_pipeline.py benchmark --samples 4 --mode legacy_crop --output "$out/repro-legacy-runtime"
python Code/scripts/evaluate_improved_pipeline.py benchmark --samples 4 --mode legacy_crop --mode padded_crop --mode crop_fallback --output "$out/repro-crop-runtime"
python -m unittest discover -s Code/tests -v
```

Reuse an interrupted detector or training run directory with `--resume`. Crop preparation resumes automatically with the same settings. If Transformers is absent elsewhere, provision `transformers==5.14.1` and its compatible dependencies in an isolated environment or package directory. The base GPU stack needs no upgrade.

The experiment scripts have distinct entry points. `predict_image_v2.py` serves
one photo. `evaluate_improved_pipeline.py` replays historical policies and times
real modes. `provision_grounding_dino.py` and `evaluate_wildlife_detector.py`
prepare and compare the optional detector. `prepare_training_crops.py` and
`train_improved_classifier.py` prepare training geometry and continue the
original classifier. `evaluate_classifier_candidates.py` scores validation
views and `analyze_improved_confidence.py` fits and assesses review options.

The independent smoke photographs came from Wikimedia Commons and the
existing local blank image. Download the originals using the links below and
use the filenames shown. The generated `negatives/sources.json` records the
download URLs, SHA-256 values and attribution. The examples and any annotated
derivatives stay in ignored outputs.

| Local file | Attribution and source |
| --- | --- |
| `forest.jpg` | Steve Hillebrand, USFWS, public domain. [Forest trail](https://commons.wikimedia.org/wiki/File:Forest_trail_road_in_forest.jpg) |
| `cat.jpg` | Halved sandwich, public domain. [Domestic cat](https://commons.wikimedia.org/wiki/File:Domestic_Cat.jpg) |
| `dog.jpg` | Manofsteel, public domain. [Labrador retriever](https://commons.wikimedia.org/wiki/File:Labradorretriever.jpg) |
| `butterfly.jpg` | Ron Holmes, USFWS, public domain. [Monarch butterfly](https://commons.wikimedia.org/wiki/File:Monarch_butterfly_insect_danaus_plexippus.jpg) |
| `mixed.jpg` | Ryan Hodnett, CC BY-SA 4.0. [Canada Goose and Mallards](https://commons.wikimedia.org/wiki/File:Canada_Goose_%28Branta_canadensis%29_and_Mallards_%28Anas_platyrhynchos%29_Female_and_Male_-_Kitchener%2C_Ontario.jpg) |
| `blank.jpg` | Existing local `outputs/app_review/test_images/23_blank.jpg`. |

With these inputs available under `outputs/cv_improvement/negatives`, rerun
the external suites as follows.

```bash
out=outputs/cv_improvement
external=()
for file in blank forest cat dog butterfly mixed; do
  external+=(--external "$out/negatives/$file.jpg")
done
python Code/scripts/evaluate_wildlife_detector.py --external-only --output "$out/repro-dino-external" "${external[@]}"
python Code/scripts/evaluate_wildlife_detector.py --config Code/configs/inference_v2_efficientnet.json --external-only --output "$out/repro-v2-external" "${external[@]}"
```
