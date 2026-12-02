# Contributing to WildQuest

Thank you for contributing to WildQuest! Follow these guidelines to keep the repository reproducible, clean, and safe.

## Workflow

1. Start from an assigned GitHub issue.
2. Create a descriptive branch from `main` (e.g., `feat/<topic>`, `fix/<topic>`, `docs/<topic>`).
3. Make focused, minimal changes scoped to your issue.
4. Run all local checks before pushing:
   ```bash
   python Code/scripts/check_environment.py
   python Code/scripts/check_repository.py
   python -m unittest discover -s Code/tests -v
   ```
5. Open a Pull Request targeting `main` using the PR template and link the related issue.

## Branch Hygiene & Rules

- **Never push directly to `main`.** All changes must go through a Pull Request.
- **Never force-push (`git push --force`) to `main` or shared branches.**
- Keep PRs small and reviewable; avoid unrelated edits to other components.

## Protecting Data, Models, and Secrets

- **Never commit** raw or held-out images (`data/`), model weights/checkpoints (`outputs/`, `*.pt`, `*.pth`, `*.ckpt`, `*.onnx`), local SQLite databases (`*.db`, `*.sqlite`), or credentials (`.env`, `*.pem`, `*.key`, AWS keys).
- **Never modify** the frozen dataset manifest (`Code/configs/dataset_manifest.csv`, `Code/configs/dataset_manifest.sha256`) or class mapping (`Code/configs/class_mapping.json`).
- **Never access held-out test splits** (`general` / `dmv` test sets) during development or automated testing.

## Recommended Repository Protection Settings

For the repository owner (`main` branch protection rules):

- Require a Pull Request before merging.
- Require status check `CPU Tests & Integrity Checks` (`.github/workflows/ci.yml`) to pass before merging.
- Disallow force pushes and branch deletions on `main`.
