# Classifier Confidence Analysis (Issue #14)

This analysis checks how well the EfficientNet-B0 classifier's confidence predicts whether it is correct. From that, it recommends the confidence threshold below which an observation is stored as `NEEDS_REVIEW` (no XP until approved). The current value, 0.70 in `Code/configs/gamification.json`, is provisional.

## How to run

From the repository root. The export needs PyTorch (`Code/requirements.txt`), the trained checkpoint, and the 2,500 **validation** images in `data/raw/images/val/`. The analysis itself needs only the standard library plus matplotlib for the plots.

```bash
# 1. Export validation predictions (runs on CPU or GPU; the checkpoint is only read)
python Code/scripts/export_validation_predictions.py \
  --checkpoint outputs/baselines/efficientnet_b0_v1/best.pt

# 2. Analyze confidence
python Code/scripts/analyze_confidence.py

# Optional: score the same CSV with the shared evaluation framework (#6)
python Code/scripts/evaluate_predictions.py \
  --predictions outputs/confidence_analysis/val_predictions.csv \
  --output-dir outputs/evaluation/efficientnet_b0_v1_val

# Tests (synthetic data; no model or images needed)
python -m unittest Code/tests/test_confidence_analysis.py -v
```

All outputs go to `outputs/confidence_analysis/`, which Git ignores.

## What the export does

`export_validation_predictions.py` reads only the `val` split. Its split is fixed in the code, and `WildlifeDataset` refuses the test splits, so no general or DMV test image is ever loaded. It checks that the checkpoint's manifest hash and class mapping match the frozen repository versions, then writes `val_predictions.csv` with one row per image:
- `sample_id` and `local_path`;
- `true_class_id` and `pred_class_id`;
- `confidence`, the softmax probability of the predicted class;
- `prob_0` to `prob_24`, in frozen class-ID order.

This is the evaluation framework's CSV contract. `evaluate_predictions.py` accepts the file directly, and the tests confirm that.

## What the analysis reports

| Output | Contents |
|---|---|
| `thresholds.csv` | For each candidate threshold *t* (0.30–0.99), predictions with confidence ≥ *t* are auto-accepted and the rest go to review. Reported per threshold: coverage, accuracy of the accepted predictions, accepted errors, review rate, share of all errors caught by review, and share of correct predictions unnecessarily sent to review. |
| `reliability.csv`, `reliability_diagram.png` | Accuracy versus mean confidence in ten confidence bins, plus the expected calibration error (ECE). A well-calibrated model's bars sit on the diagonal. |
| `confidence_histogram.png` | Confidence distributions of correct versus incorrect predictions. |
| `threshold_tradeoff.png` | Coverage and accepted accuracy across thresholds, with the current and recommended values marked. |
| `high_confidence_errors.csv` | Every mistake made with confidence ≥ 0.90: image, true and predicted species, confidence, and Top-1 / Top-2 margin. |
| `per_class.csv` | Per species: accuracy, mean confidence, review rate, and confident errors at the recommended threshold. |
| `summary.json` | Headline numbers, the recommended and current thresholds, and the most common (high-confidence) error pairs. |

**How the threshold is recommended.** The analysis picks the lowest candidate threshold whose auto-accepted predictions reach the target accuracy (default 95%, set with `--target-accuracy`). The lowest such threshold sends the fewest correct predictions to review. The final policy in the Results section weighs this number against the review rate and the species that produce high-confidence errors.

## Results (efficientnet_b0_v1, epoch 11, 2,500 validation images)

### Overall

| Metric | Value |
|---|---|
| Top-1 accuracy | 82.0% (2,050 / 2,500) |
| Mean confidence, correct predictions | 93.2% |
| Mean confidence, incorrect predictions | 63.4% |
| Mean Top-1 / Top-2 margin, correct vs. incorrect | 0.887 vs. 0.438 |
| Expected calibration error (10 bins) | 0.059 |
| Errors made with confidence ≥ 0.90 | 64 (14% of the 450 errors; 2.6% of images) |

Confidence separates right from wrong reasonably well. Correct predictions are usually very confident, and wrong ones usually are not. The weighted average gap between confidence and accuracy (ECE) is 0.059; per-bin detail is in `reliability.csv` and `reliability_diagram.png`. So confidence is a usable signal for deciding what to review.

### Accuracy / coverage trade-off

Predictions with confidence ≥ threshold are auto-accepted. The rest are marked `NEEDS_REVIEW`.

| Threshold | Auto-accepted (coverage) | Accuracy of auto-accepted | Errors caught by review | Sent to review |
|---|---|---|---|---|
| 0.50 | 92.5% | 86.2% | 29.3% | 7.5% |
| 0.60 | 86.6% | 89.0% | 46.9% | 13.4% |
| **0.70 (current)** | 81.4% | 91.8% | 62.9% | 18.6% |
| 0.80 | 76.8% | 93.3% | 71.6% | 23.2% |
| 0.85 | 73.1% | 94.7% | 78.4% | 26.9% |
| **0.90 (recommended)** | 69.4% | 96.3% | 85.8% | 30.6% |
| 0.95 | 63.5% | 97.5% | 91.3% | 36.5% |
| 0.99 | 51.7% | 98.9% | 96.9% | 48.3% |

Full table: `thresholds.csv`; chart: `threshold_tradeoff.png`.

### High-confidence errors

About half of the 64 mistakes made at ≥ 0.90 confidence (31 of 64, counted by true species) involve two groups of species. The most frequent pairs:

| True species | Predicted as | Errors at ≥ 0.90 | All errors |
|---|---|---|---|
| Green Frog (*Lithobates clamitans*) | American Bullfrog (*L. catesbeianus*) | 6 | 21 |
| American Bullfrog | Green Frog | 2 | 12 |
| Virginia Opossum (*Didelphis virginiana*) | Raccoon (*Procyon lotor*) | 5 | 15 |
| Raccoon | Virginia Opossum | 3 | 7 |
| Red Fox (*Vulpes vulpes*) | Virginia Opossum | 3 | 8 |
| White-tailed Deer (*Odocoileus virginianus*) | Raccoon / Red Fox | 2 / 2 | 6 / 6 |
| House Sparrow (*Passer domesticus*) | Red-tailed Hawk (*Buteo jamaicensis*) | 2 | ≤ 5 |
| Eastern Gray Squirrel (*Sciurus carolinensis*) | Eastern Cottontail (*Sylvilagus floridanus*) | 2 | ≤ 5 |

1. **Look-alike frogs.** Green Frog and American Bullfrog are the most confused pair overall (33 errors in both directions). They are genuinely similar species, and the model is often confidently wrong between them.
2. **Medium-sized mammals.** Opossum, Raccoon, Red Fox and White-tailed Deer are confused with each other, sometimes at high confidence. Deer and Raccoon do not look alike, so these errors most likely come from photos where the animal is small, partly hidden or poorly lit. That matches the small-subject issue in `dataset_quality.md` (#4), which MegaDetector cropping (#11) is meant to address.

Other notable confusions below 0.90 include Painted Turtle → Common Snapping Turtle (8) and Mallard → Canada Goose (5).

**Per species** (`per_class.csv`, review rates at 0.90):
- **Most reviews:** American Bullfrog 47%, Green Frog 46%, Raccoon 43%, Virginia Opossum 42%, White-tailed Deer 42%, European Starling 42%.
- **Fewest reviews:** Five-lined Skink 7%, Great Blue Heron 12%, Eastern Rat Snake 15%.
- **Lowest accuracy:** Red Fox 71%, European Starling 72%, Green Frog 73%, Mourning Dove 74%, White-tailed Deer 75%.

## Recommended NEEDS_REVIEW policy

**Set `review_threshold` to 0.90 for full-image inference.** That means:
- **Confidence ≥ 0.90:** auto-accept; the observation is `VERIFIED` and earns XP.
- **Confidence < 0.90:** `NEEDS_REVIEW`; no XP until approved. The review screen should show the Top-3 alternatives (already in the UI, #13). Many low-confidence errors are between two similar species, so the right answer is often the second choice.

**Why 0.90.** It is the lowest candidate threshold whose auto-accepted predictions reach at least 95% accuracy (96.3%), so XP and discoveries are rarely granted for the wrong species. It also sends 86% of all mistakes to review, compared with 63% at the current 0.70. At 0.70, about 1 in 12 auto-accepted predictions is wrong (167 of 2,035 images); at 0.90, about 1 in 27 (64 of 1,735).

**Cost.** About 31% of observations go to review, up from 19% at 0.70. About 18% of correct predictions are reviewed unnecessarily. If that load is too high for the MVP,
**0.85** is the fallback: 94.7% accepted accuracy with 27% sent to review.

**What a threshold cannot fix.** 64 errors (2.6% of images) are made at ≥ 0.90 confidence, so no reasonable threshold catches them. About half involve the frog pair and the four medium-sized mammals. Possible follow-ups:
- always review Green Frog / American Bullfrog predictions, regardless of confidence;
- recheck the mammal confusions after crop-based inference.

This recommendation is a proposal only. `Code/configs/gamification.json` is unchanged (the issue keeps observation storage out of scope); the team can apply the new value there.

## Caveats

- The threshold applies to **full-image** inference, which is how the classifier was validated. Once MegaDetector crops feed the classifier (#11), the confidence distribution will change, so this analysis must be rerun on crop-based predictions. 
- Validation images come from the same sources as training. Real user photos may be harder, so the recommended threshold should be revisited with app data.