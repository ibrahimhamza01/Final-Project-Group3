<div align="center">

# WildQuest

**Wildlife identification & field journal**  
Washington, D.C. · Maryland · Northern Virginia

<a href="#quick-start"><img src="https://img.shields.io/badge/TRY_THE_DEMO-256D4A?style=for-the-badge&logo=streamlit&logoColor=white" alt="Try the demo"></a>
<a href="Code/docs/app_setup.md"><img src="https://img.shields.io/badge/SETUP_GUIDE-334155?style=for-the-badge&logo=readthedocs&logoColor=white" alt="Setup guide"></a>
<a href="Code/docs/stage5b_final_report.md"><img src="https://img.shields.io/badge/EXPERIMENT_RESULTS-9A6236?style=for-the-badge&logoColor=white" alt="Experiment results"></a>

<img src="https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.13">
<img src="https://img.shields.io/badge/PyTorch-2.13-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.13">
<img src="https://img.shields.io/badge/Streamlit-App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit">
<img src="https://img.shields.io/badge/SQLite-Journal-003B57?style=flat-square&logo=sqlite&logoColor=white" alt="SQLite">
<img src="https://img.shields.io/badge/Species-25-256D4A?style=flat-square" alt="25 species">

</div>

---

WildQuest recognizes 25 selected species of birds, mammals, reptiles and amphibians from photographs. It combines a fine-tuned **ConvNeXt-Small** classifier with **MegaDetector V6** and a persistent wildlife journal. Use it to identify an animal in an existing photo, record a new sighting, and build a personal species collection.

[Supported species & class IDs](Code/configs/class_mapping.json) · [Application architecture](Code/docs/app_integration.md)

## Two ways to explore

| Photo Identification | Wildlife Discovery |
| :--- | :--- |
| Upload a photograph for a whole-image species suggestion. | Upload a photograph or capture one with your camera. |
| ConvNeXt-Small, 384 × 384 input. No detector required. | MegaDetector V6 localizes animals; adaptive inference suggests their species. |
| Top-3 predictions and confidence. | Bounding boxes, crop evidence, predictions and review. |
| No journal entries or XP. | Accepted sightings unlock species and earn eligible XP. |

Discovery classifies padded animal crops and uses whole-image evidence. For a single accepted detection, it combines the raw crop and whole-image probabilities before calibration. With multiple detections, crops are classified independently. If no animal is detected, the whole-image suggestion remains available without creating a journal entry.

Strong single-animal results can be accepted automatically under a separate reward policy. Other localized sightings remain pending review. The journal retains decisions and supports encounter deduplication, species collection and XP across application restarts.

[Adaptive inference](Code/docs/cv_pipeline_improvement.md) · [Discovery acceptance policy](Code/docs/discovery_acceptance.md) · [Observation system](Code/docs/observation_system.md)

## Results

Final held-out evaluation of the selected ConvNeXt-Small 384 checkpoint on the frozen General and DMV test populations. Both inference modes use the same classifier.

| Test population | Inference | Top-1 | Top-3 | Macro F1 | P95 latency |
| :--- | :--- | ---: | ---: | ---: | ---: |
| General · 2,500 photos | Standalone | 92.52% | 97.04% | 0.9252 | 32.43 ms |
| General · 2,500 photos | Adaptive | 92.32% | 97.04% | 0.9232 | 467.92 ms |
| DMV · 1,250 photos | Standalone | 94.16% | **97.92%** | 0.9416 | 32.48 ms |
| DMV · 1,250 photos | Adaptive | **94.24%** | 97.76% | **0.9424** | 470.06 ms |

Adaptive inference produced localized evidence for 81.40% of General and 81.20% of DMV photographs. Its purpose is animal localization, not a demonstrated improvement in image-level recognition over standalone inference.

All four runs used the frozen protocols on an NVIDIA A10G, with batch size one. Latency measures decode through synchronized inference, not browser response time. The dataset has image-level species labels; localization coverage does not measure detection precision or mAP. These are closed-set results, not estimates of open-set or real-world reward accuracy.

[Formal evaluation report](Code/docs/stage5b_final_report.md) · [Independent classifier review](Code/experiments/classifier_improvement/results/experiment_summary.md) · [Per-species results](Code/docs/results/wildquest_v2_formal_v1/per_class.csv)

## Quick start

### 1. Try the demo — no model weights required

From the repository root, using Python 3.13:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r app/requirements.txt
python -m streamlit run app/streamlit_app.py -- --mode mock
```

<a href="http://127.0.0.1:8501"><img src="https://img.shields.io/badge/OPEN_LOCAL_APP-256D4A?style=for-the-badge&logo=streamlit&logoColor=white" alt="Open local app"></a>

Choose a demo scenario in the sidebar. Demo predictions are generated fixtures, and demo observations are stored separately from the real journal.

### 2. Set up real inference

Activate a fresh Python 3.13 virtual environment and follow the CPU installation sequence used by CI:

```bash
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0 torchvision==0.28.0
python -m pip install -r Code/requirements.txt -r app/requirements.txt
python -m pip check
```

Real mode requires the team's approved ConvNeXt checkpoint (`best.pt`) and its provenance. Wildlife Discovery also requires the `MDV6-yolov10-e` detector bundle. Model artifacts are not stored in Git.

[Artifact setup & paths](Code/docs/app_setup.md) · [CPU and CUDA environments](Code/docs/reproducibility.md)

### 3. Run on the provisioned AWS A10G

Activate the course environment, verify GPU dependencies, and launch Streamlit on loopback:

```bash
source ~/dl-venv/bin/activate
python Code/scripts/check_environment.py --profile gpu
umask 077
OMP_NUM_THREADS=2 python -m streamlit run app/streamlit_app.py \
  --server.address 127.0.0.1 --server.port 8501 --server.headless true -- \
  --mode real --classifier-device cuda:0 --detector-device cuda:0
```

Use the [EC2 SSH tunnel instructions](Code/docs/app_setup.md) to access the app from your workstation. Open **Review** for pending sightings and **History** to inspect recorded decisions and XP.

The V2 CLI uses the same production inference backend and supports CPU or CUDA with the approved artifacts. See the [CLI commands and rollback configurations](Code/docs/cv_pipeline_improvement.md#v2-runtime).

## Repository guide

| Path | Contents |
| :--- | :--- |
| [`app/`](app/) | Streamlit interface, inference providers, persistent sessions and review |
| [`Code/src/wildquest/`](Code/src/wildquest/) | Classifier, detection, inference, evaluation and journal backend |
| [`Code/configs/`](Code/configs/) | Frozen dataset manifest, class mapping and experiment configurations |
| [`Code/scripts/`](Code/scripts/) | Dataset acquisition, training, inference and evaluation entry points |
| [`Code/experiments/`](Code/experiments/) | Classifier improvement experiments and independent verification |
| [`Code/tests/`](Code/tests/) | Automated tests and regression checks |
| [`Code/docs/`](Code/docs/) | Technical documentation and aggregate experimental results |

## Reproduce the experiments

The dataset contains 25,000 photographs with a fixed 25-class mapping: 18,750 training, 2,500 validation, 2,500 General test and 1,250 DMV test photographs.

For development, use synthetic fixtures or approved training and validation images. Dataset download and full verification cover both held-out splits and require separate authorization. The four authorized final evaluations are complete; any new held-out run requires separate authorization and a new run ID.

| Experiment | Guide |
| :--- | :--- |
| Dataset acquisition and EfficientNet baseline training | [Execution order](Code/README.md#execution-order) |
| Paired full-image and detector-crop experiments | [CV validation](Code/docs/cv_pipeline_validation.md) |
| Adaptive inference and calibration | [V2 experiments](Code/docs/cv_pipeline_improvement.md) |
| ConvNeXt candidates and independent review | [Classifier experiments](Code/experiments/classifier_improvement/README.md) |
| Frozen General and DMV evaluation protocols | [Formal evaluation](Code/docs/final_evaluation.md) |
| Final results and artifact locations | [Held-out report](Code/docs/stage5b_final_report.md) |

## Contributing

Start from an assigned issue and branch from `main`, for example `fix/<topic>`. Keep changes scoped to the issue, open a pull request using the repository template, and wait for review and the **CPU Tests & Integrity Checks** job to pass. Avoid direct pushes to `main` and force pushes to shared branches.

Run these checks from the CPU environment before opening a pull request:

```bash
python Code/scripts/check_environment.py --profile cpu-ci
python Code/scripts/check_repository.py --check-python
python -m unittest discover -s Code/tests -v
git diff --check
git diff --cached --check
```

Tests use synthetic fixtures and do not require AWS credentials, datasets, model weights or GPU devices. Preserve the frozen manifest, checksum and class mapping. Keep raw images, checkpoints, databases, credentials and generated outputs out of Git.

[Submission checklist](Code/docs/submission_checklist.md) · [Reproducibility guide](Code/docs/reproducibility.md) · [Attributions and licenses](Code/docs/attributions.md)

---

<div align="center">
<sub>WildQuest · Deep Learning and Fundamentals of AI · Final group project</sub>
</div>
