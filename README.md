# WildQuest

WildQuest identifies common wildlife photographed in Washington, D.C., Maryland, and Northern Virginia. It combines a pretrained MegaDetector V6 animal detector, a 25-class EfficientNet-B0 species classifier, an SQLite observation/XP gamification backend, and a Streamlit web interface.

## Repository Structure

- `Code/` — Core Python modules (`src/wildquest/`), CLI scripts (`scripts/`), frozen configs (`configs/`), documentation (`docs/`), and `unittest` suite (`tests/`).
- `app/` — Streamlit application (`streamlit_app.py`), rendering helpers, and deterministic demo providers.
- `Group-Proposal/` — Group project proposal deliverables.
- `Final-Group-Project-Report/` — Final group report deliverables.
- `Final-Group-Presentation/` — Final group presentation deliverables.

## Quick Start (CPU / Development)

Run all commands from the **repository root** (Python 3.10+ required; CI verifies on Python 3.13):

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r Code/requirements-ci.txt
```

Verify your environment, repository integrity, and automated tests (no AWS credentials, dataset, or model weights required):

```bash
python Code/scripts/check_environment.py
python Code/scripts/check_repository.py
python -m unittest discover -s Code/tests -v
```

For GPU training/inference setup and CPU vs. CUDA package differences, see [Reproducibility & Environment Guide](Code/docs/reproducibility.md).

## End-to-End Execution Order

1. **Download and verify the dataset** (requires AWS CLI v2 and team S3 read access):
   ```bash
   python Code/scripts/get_dataset.py
   python Code/scripts/get_dataset.py --verify-only
   ```
2. **Run automated tests**:
   ```bash
   python -m unittest discover -s Code/tests -v
   ```
3. **Train EfficientNet-B0** (or run `--smoke-test` first):
   ```bash
   python Code/scripts/train_classifier.py --smoke-test
   python Code/scripts/train_classifier.py
   ```
4. **Analyze validation performance**:
   ```bash
   python Code/scripts/analyze_validation.py
   ```
5. **Run integrated detection + classification on a photo**:
   ```bash
   python Code/scripts/predict_image.py \
     --image data/raw/images/train/02/18592269.jpg \
     --model-bundle outputs/detection/models/sparrow-zoo-0.33.0/MDV6-yolov10-e
   ```
6. **Launch the Streamlit app**:
   ```bash
   streamlit run app/streamlit_app.py
   ```

## Documentation

- [Code Overview & CLI Details](Code/README.md)
- [Reproducibility & Environment Guide](Code/docs/reproducibility.md)
- [Inference Pipeline Guide](Code/docs/inference_pipeline.md)
- [Animal Detection Guide](Code/docs/animal_detection.md)
- [Observation & XP System Guide](Code/docs/observation_system.md)
- [App Setup Guide](Code/docs/app_setup.md)
- [Contributing Guidelines](CONTRIBUTING.md)
- [Attributions & Licenses](ATTRIBUTIONS.md)
- [Final Submission Checklist](Code/docs/submission_checklist.md)
Issue → branch → PR → review → merge. Do not commit raw images, model weights, or credentials.

Run classifier checks on validation or synthetic fixtures using the [final evaluation guide](Code/docs/final_evaluation.md). It documents image integrity, failure-aware metrics, and the protocol required for future General and DMV test runs.
