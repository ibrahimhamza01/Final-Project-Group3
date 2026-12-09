# Final Submission Checklist

Use this checklist before tagging the final submission commit and creating the final GitHub Release. **Do not create the final release until all deliverables are complete and approved.**

## 1. Repository Structure

Verify all required top-level directories and deliverables are present:

- [ ] `Code/` — Complete source code, configs, scripts, docs, and passing tests.
- [ ] `Group-Proposal/` — Finalized Group Proposal PDF.
- [ ] `Final-Group-Project-Report/` — Final Group Project Report PDF.
- [ ] `Final-Group-Presentation/` — Final Group Presentation PDF.
- [ ] Each member supplies the exact individual folder structure below.

```text
firstname-lastname-individual-project/
├── Code/
└── Individual-Final-Project-Report/
    └── firstname-lastname-final-project.pdf
```

The professor requires the group project's code under `Code/`. The Streamlit implementation lives in the top-level `app/` directory. Confirm the final submission packaging for that directory with the team and course staff before approving the deliverables.

## 2. Deliverable & Reproducibility Verification

- [ ] Group proposal, group report, and group presentation PDFs are finalized and readable.
- [ ] Individual reports and code are placed in the required individual folders with exact required naming.
- [ ] Root `README.md` and `Code/README.md` execution instructions are accurate and verified from a clean clone.
- [ ] [Attributions and external resources](attributions.md) cover the data, models, and software used in the submission.
- [ ] All team members and course staff (if required) are added as repository collaborators, and the repository link is accessible.
- [ ] Frozen manifest (`Code/configs/dataset_manifest.csv` + `.sha256`) and 25-class mapping (`Code/configs/class_mapping.json`) are intact.
- [ ] No raw/held-out images, local SQLite databases, model checkpoints, or secrets are committed.
- [ ] All checks and tests pass on `main`:
  ```bash
  python Code/scripts/check_environment.py --profile cpu-ci
  python Code/scripts/check_repository.py --check-python
  python -m unittest discover -s Code/tests -v
  ```
- [ ] GitHub Actions CI (`CPU Tests & Integrity Checks`) is green on the final `main` commit.

## 3. Tagging & Creating the Final GitHub Release

Only after every item above is checked and approved by the team:

1. Ensure `main` is up to date and clean:
   ```bash
   git checkout main
   git pull origin main
   git status
   ```
2. Tag the exact final submission commit:
   ```bash
   git tag -a v1.0.0-final -m "WildQuest final course submission"
   git push origin v1.0.0-final
   ```
3. On GitHub, go to **Releases → Draft a new release**, select tag `v1.0.0-final`, summarize the final deliverables, and publish the release.
