# WildQuest experimental classifiers

This directory covers the [Issue #32](https://github.com/ibrahimhamza01/WildQuest/issues/32) classifier experiments and independent review of [PR #35](https://github.com/ibrahimhamza01/WildQuest/pull/35). The [review report](results/experiment_summary.md) records the decision for each mode. The adjacent CSVs distinguish [author-reported results](results/comparison.csv) and the [independent matched comparison](results/independent_comparison.csv). The [selected inference policies](results/selected_policies.json) supply the production V2 defaults introduced under [Issue #31](https://github.com/ibrahimhamza01/WildQuest/issues/31).

## Inference contract

`ExperimentalClassifier` loads once and exposes `species` and `predict_probabilities(image)` for `AdaptivePipeline`. It wraps the shared `CheckpointClassifier` and returns raw scores in the frozen class order and a deterministic Top-3. V2 fuses raw full-image and padded-crop vectors with equal weight for a single accepted animal, then applies the temperature for the evidence source. Standalone callers can opt into temperature scaling through `predict(image, temperature=...)`.

The three received artifacts are pinned by checkpoint and provenance SHA-256 in `model/artifacts.py`. A checkpoint from the revised trainer requires an explicit SHA-256 and embedded frozen dataset and preprocessing metadata. Every checkpoint load uses `weights_only=True` and strict state loading. The runner verifies the exact train and validation populations with the frozen manifest and reads only authorized supervised image bytes.

## Reproduce the review

Run from a repository checkout with the PR #30 merge commit available for the
historical trace source checks. Use the documented A10G environment, the original and C1 checkpoints, the three transferred run directories, and the verified detector bundle and trace. Set `review_run` to a fresh directory under `outputs/classifier_review/`. `review.py verify` takes a JSON output path. The other stages create new destinations.

```bash
review_run=outputs/classifier_review/independent-reproduction
mkdir -p "$review_run"

python Code/experiments/classifier_improvement/review.py verify \
  --output "$review_run/dataset.json"
python Code/experiments/classifier_improvement/review_artifacts.py \
  --output "$review_run/artifacts.json"
python Code/experiments/classifier_improvement/review.py batch32 \
  --output "$review_run/batch32"
python Code/experiments/classifier_improvement/review.py population \
  --output "$review_run/population"
python Code/experiments/classifier_improvement/review.py bench-suite \
  --output "$review_run/gpu_bench"
python Code/experiments/classifier_improvement/review_results.py \
  --run "$review_run" --phase development
python Code/experiments/classifier_improvement/review_results.py \
  --run "$review_run" --phase comparison
python Code/experiments/classifier_improvement/review_results.py \
  --run "$review_run" --phase figures
python Code/experiments/classifier_improvement/review_results.py \
  --run "$review_run" --phase paired
python Code/experiments/classifier_improvement/review.py live \
  --run "$review_run" --output "$review_run/live"
python Code/experiments/classifier_improvement/review_results.py \
  --run "$review_run" --phase live
python Code/experiments/classifier_improvement/review.py investigate \
  --run "$review_run" --output "$review_run/batch_numerics.json"
```

Run `review.py bench-suite --device cpu --output "$review_run/cpu_bench"` with the CPU CI dependencies in a separate environment. The suite runs each configuration in a separate process. CPU and A10G benchmarks use the same fixed 100 photos and two Torch intra-op threads. Benchmarks decode preloaded, hash-verified bytes inside the timed request.

## Training tooling

The three received directories contain inference checkpoints. Exact continuation requires a training state that the transfer did not include. The revised trainer supports epoch-boundary continuation from its own `last.pt` and verified checkpoint progress records. It restores Python, NumPy, Torch CPU/CUDA and loader generator state, uses fresh workers each epoch, and checks configuration, dataset, runtime and checkpoint identities. Deterministic equivalence across runs remains unverified.

Start training only into a fresh output directory. `--resume` continues an incomplete revised run with its original settings and scheduled stopping point. Training logs label MixUp/CutMix agreement against weighted targets separately from plain development Top-1. Reviewed checkpoints retain their original bytes and metadata.
