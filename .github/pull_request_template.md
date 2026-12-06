## Related Issue

Closes #

## Summary of Changes

-

## Testing Performed

- [ ] `python Code/scripts/check_environment.py --profile cpu-ci`
- [ ] `python Code/scripts/check_repository.py --check-python`
- [ ] `python -m unittest discover -s Code/tests -v`
- [ ] `git diff --check` and `git diff --cached --check`
- Additional manual or GPU checks (if applicable):

## Reproducibility Impact

- [ ] No changes to dependency pins, or dependency updates are documented and verified.
- [ ] CPU CI passes without AWS credentials, datasets, or model weights.

## Dataset and Model Integrity Confirmation

- [ ] Frozen `Code/configs/dataset_manifest.csv`, `dataset_manifest.sha256`, and `class_mapping.json` are unmodified.
- [ ] No raw images, held-out test data, model checkpoints, local databases, or secrets are included.

## Known Limitations

-

## Documentation Updates

- [ ] Updated relevant docs / README (or not applicable).
