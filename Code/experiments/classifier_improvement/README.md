# Experimental Classifier Improvement (Issue #32)

Isolated experimental implementation for investigating improved 25-species wildlife
classification models without modifying production WildQuest modules or frozen datasets.

## Structure

- `configs/`: Experiment hyperparameters and model architecture configs.
- `model/`: Architecture registry (`architecture.py`), EXIF-safe frozen split loader (`dataset.py`),
  and resolution/augmentation transforms (`transforms.py`).
- `train.py`: Reproducible training with AdamW, warmup cosine LR, AMP, MixUp/CutMix,
  label smoothing, early stopping on the `development` validation partition, and `--resume`.
- `evaluate.py`: Evaluation across `development` (1,284), `comparison` (1,216), and full
  validation (2,500) splits with temperature calibration, ECE, and confusion/reliability plots.
- `predict.py`: Standalone `ExperimentalClassifier` inference interface.
- `benchmark.py`: Latency, parameter count, checkpoint size, and GPU memory benchmark.

## Quick Commands

```bash
python Code/experiments/classifier_improvement/train.py \
  --config Code/experiments/classifier_improvement/configs/convnext_small_384.json

python Code/experiments/classifier_improvement/evaluate.py \
  --checkpoint outputs/classifier_experiments/convnext_small_384_v1/best.pt

python Code/experiments/classifier_improvement/benchmark.py \
  --checkpoint outputs/classifier_experiments/convnext_small_384_v1/best.pt
```
