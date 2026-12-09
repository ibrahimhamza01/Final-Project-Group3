# WildQuest

WildQuest is a photo identification tool and wildlife field journal for Washington, D.C., Maryland, and Northern Virginia. It recognizes 25 selected species of birds, mammals, reptiles, and amphibians. [Species and class IDs](Code/configs/class_mapping.json)

In Streamlit, Photo Identification suggests a species from an uploaded image using ConvNeXt-Small 384. Wildlife Discovery accepts an uploaded photograph or live camera capture and uses MegaDetector V6 and the adaptive V2 policy to suggest a species for each localized animal. Strong single-animal results can earn XP through automatic model acceptance. Review shows the photo source and lets you approve, correct or reject each pending observation. [Discovery XP policy](Code/docs/discovery_acceptance.md) · [Application architecture](Code/docs/app_integration.md)

## Try the app

Run these commands from the repository root with Python 3.13. The mock app uses generated predictions and a separate demo database.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r app/requirements.txt
python -m streamlit run app/streamlit_app.py -- --mode mock
```

Open the app and choose a demo scenario in the sidebar. [127.0.0.1:8501](http://127.0.0.1:8501)

## Develop and run real inference

Activate a fresh Python 3.13 virtual environment and use the same CPU installation sequence as CI.

```bash
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0 torchvision==0.28.0
python -m pip install -r Code/requirements.txt -r app/requirements.txt
python -m pip check
```

Real mode uses the team's approved ConvNeXt `best.pt` checkpoint and provenance. Add the `MDV6-yolov10-e` bundle for Wildlife Discovery. [App setup and EC2 SSH tunnel](Code/docs/app_setup.md) · [Environment profiles and CUDA setup](Code/docs/reproducibility.md) · [Formal results](Code/docs/stage5b_final_report.md)

For the provisioned A10G environment, activate the course virtual environment, verify the GPU dependencies, then launch the app on loopback. Use the SSH tunnel in the setup guide when accessing EC2 from a workstation.

```bash
source ~/dl-venv/bin/activate
python Code/scripts/check_environment.py --profile gpu
umask 077
OMP_NUM_THREADS=2 python -m streamlit run app/streamlit_app.py \
  --server.address 127.0.0.1 --server.port 8501 --server.headless true -- \
  --mode real --classifier-device cuda:0 --detector-device cuda:0
```

In **Photo Identification**, upload a photo for a whole-image suggestion. In **Wildlife Discovery**, upload a photo or capture one with your camera. Open **Review** for pending observations and **History** to see persisted decisions and eligible XP.

The V2 backend and CLI use ConvNeXt-Small 384 for standalone identification
and adaptive discovery. The CLI supports CUDA and CPU with the approved model
artifacts. [V2 setup and CLI commands](Code/docs/cv_pipeline_improvement.md#v2-runtime)

## Reproduce experiments

- Use synthetic fixtures or approved train and validation images for development. Dataset download and verification cover both held-out splits and require separate authorization. [Dataset procedures](Code/README.md#dataset-and-reproducibility)
- Find the training, standalone evaluation, and paired full-image and detector-crop validation procedures in the experiment guides. [Training and standalone evaluation](Code/README.md#execution-order) · [CV validation](Code/docs/cv_pipeline_validation.md)
- The authorized V2 runs evaluated General and DMV separately under the frozen protocols. Per-species results, calibration, latency, limitations and artifact references are available in the final report. [Formal results](Code/docs/stage5b_final_report.md) · [Reproduction commands](Code/docs/final_evaluation.md#authorized-execution-and-reproduction)

## Contributing

Start from an assigned issue and branch from `main`, for example `fix/<topic>`. Keep changes scoped to the issue. Open a pull request to `main` using the template, link the issue, and wait for review and the **CPU Tests & Integrity Checks** job to pass. Avoid direct pushes to `main` and force pushes to shared branches.

Keep the frozen manifest, checksum, and class mapping intact. Keep raw images, checkpoints, local databases, credentials, and generated outputs out of Git. Run these checks from the CPU environment before opening the pull request.

```bash
python Code/scripts/check_environment.py --profile cpu-ci
python Code/scripts/check_repository.py --check-python
python -m unittest discover -s Code/tests -v
git diff --check
git diff --cached --check
```

The suite uses synthetic fixtures and runs without AWS credentials, datasets, model weights, or GPU devices. [Submission checklist](Code/docs/submission_checklist.md) · [Attributions and licenses](Code/docs/attributions.md)
