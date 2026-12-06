# Classifier Improvement Experiment Summary (Issue #32)

## 1. Objective & Controlled Ablation Design

To isolate the contributions of **training strategy**, **backbone architecture**, and **input resolution** on the frozen 25-species WildQuest validation set (2,500 images: 1,284 `development` / 1,216 `comparison`), we conducted three controlled experiments keeping `seed=42`, batch size (`32`), optimizer (`AdamW`, `wd=0.05`, differential LR), warmup cosine schedule, and augmentations (`RandAugment`, `MixUp=0.2`, `CutMix=0.5`, `Label Smoothing=0.1`) fixed:

1. **`efficientnet_b0_224_recipe`**: `EfficientNet-B0 @ 224px` with the new full-network fine-tuning and regularization recipe.
2. **`convnext_small_224_v1`**: `ConvNeXt-Small @ 224px` with the identical recipe.
3. **`convnext_small_384_v1`**: `ConvNeXt-Small @ 384px` with the identical recipe.

## 2. Quantitative Comparison (Frozen 2,500-Image Validation Set)

| Run | Backbone & Size | Dev Top-1 | Cmp Top-1 | All Top-1 | All Top-3 | Macro F1 | Cal. ECE | Median Latency (A10G) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline C1 (legacy) | EfficientNet-B0 @ 224px | 83.41% | — | 82.64% | 93.20% | 0.8270 | 0.0157 | 22.73 ms |
| Baseline V2 Adaptive | EfficientNet-B0 + MDv6 | — | — | 84.28% | 93.64% | 0.8435 | — | 347.46 ms |
| `efficientnet_b0_224_recipe` | EfficientNet-B0 @ 224px | 85.67% | 85.94% | 85.80% | 95.36% | 0.8584 | 0.0175 | 21.27 ms |
| `convnext_small_224_v1` | ConvNeXt-Small @ 224px | 88.79% | 89.47% | 89.12% | 96.08% | 0.8917 | 0.0293 | 22.23 ms |
| **`convnext_small_384_v1`** | **ConvNeXt-Small @ 384px** | **92.99%** | **93.01%** | **93.00%** | **97.04%** | **0.9299** | **0.0214** | **25.00 ms** |

### Gain Decomposition (vs. C1 `82.64%`)
- **Training & regularization recipe** (`efficientnet_b0_224_recipe` vs. C1): **+3.16%** Top-1 (`82.64%` -> `85.80%`).
- **Backbone capacity** (`convnext_small_224_v1` vs. `efficientnet_b0_224_recipe`): **+3.32%** Top-1 (`85.80%` -> `89.12%`).
- **Input resolution 224px -> 384px** (`convnext_small_384_v1` vs. `convnext_small_224_v1`): **+3.88%** Top-1 (`89.12%` -> `93.00%`).
- **Total gain**: **+10.36%** Top-1, **+3.84%** Top-3, **+0.1029** Macro F1, with only **+2.27 ms** median latency on A10G.

## 3. Wildlife Group & Confidence Calibration Breakdown

| Run | Amphibian | Bird | Mammal | Reptile | Accepted Acc @ 0.65 | Coverage @ 0.65 |
|---|---:|---:|---:|---:|---:|---:|
| Baseline V2 Adaptive | 76.50% | 85.82% | 82.13% | 88.25% | 94.50% (policy) | 79.32% |
| `efficientnet_b0_224_recipe` | 83.50% | 86.45% | 83.12% | 90.50% | 94.06% | 84.88% |
| `convnext_small_224_v1` | 85.50% | 89.27% | 87.12% | 94.50% | 94.08% | 90.60% |
| **`convnext_small_384_v1`** | **90.00%** | **94.27%** | **89.88%** | **97.25%** | **94.70%** | **97.44%** |

## 4. Recommendation

**Recommend `convnext_small_384_v1` as the primary standalone identification candidate** to replace C1:
- Exceeds all Issue #32 stretch targets (`>=85%` Top-1, `>=94%` Top-3, `>=0.85` Macro F1) by a wide margin (`93.00%` Top-1, `97.04%` Top-3, `0.9299` Macro F1).
- Exhibits virtually zero generalization gap between `development` (`92.99%`) and `comparison` (`93.01%`).
- Improves the weakest wildlife group (`Amphibian`) from `76.50%` (V2) to `90.00%`.
- Maintains near-identical inference latency to C1 (`25.00 ms` vs. `22.73 ms` median on A10G) and well-calibrated confidence (`ECE=0.0214` with `T=0.85`).
