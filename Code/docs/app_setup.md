# WildQuest App: Setup and Use

The WildQuest app is a Streamlit field journal. You upload or take a photo, MegaDetector finds each animal, EfficientNet-B0 names the species, and every identified animal is saved as an observation with XP, a collection entry and a history row.

The app has two modes.

| Mode | Command | Predictions | Database |
|---|---|---|---|
| **Real** (default) | `streamlit run app/streamlit_app.py` | MegaDetector V6 + trained EfficientNet-B0 | `outputs/app/wildquest.db` |
| **Demo** | `streamlit run app/streamlit_app.py -- --mode mock` | Deterministic mock data, labelled on every screen | `outputs/app/demo.db` |

Demo mode needs no model files, so use it to work on the UI. Demo and real observations never mix.

## 1. Install

Run every command from the **repository root** with Python 3.13.

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r Code\requirements.txt -r app\requirements.txt
```

**macOS / Linux / AWS**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r Code/requirements.txt -r app/requirements.txt
```

| File | Packages | Needed for |
|---|---|---|
| `app/requirements.txt` | `streamlit==1.67.0`, `Pillow==12.2.0` | Both modes (demo mode needs only this) |
| `Code/requirements.txt` | `torch==2.13.0`, `torchvision==0.28.0`, `sparrow-engine==0.1.32`, `onnxruntime==1.25.1`, `pandas`, `matplotlib` | Real mode (CPU) |

Demo mode only: `pip install -r app/requirements.txt`.

**GPU (CUDA) setup.** On AWS EC2, the course `dl-venv` can be used as is if it already has the GPU packages. In a fresh environment:

1. Install the CUDA builds of PyTorch and torchvision first.
2. Swap the CPU detector packages for the GPU pair:
```bash
python -m pip install \
  -r <(sed -E '/^(sparrow-engine|onnxruntime)==/d' Code/requirements.txt) \
  sparrow-engine-gpu==0.1.32 onnxruntime-gpu==1.25.1 -r app/requirements.txt
python -m pip check
```
3. Check the GPU is visible. PyTorch must print `True`, and ONNX Runtime must list `CUDAExecutionProvider`:
```bash
nvidia-smi
python -c 'import onnxruntime as ort, torch; print(torch.cuda.is_available()); print(ort.get_available_providers())'
```

More detail: [inference_pipeline.md](inference_pipeline.md#cuda-detector).

## 2. Get the two model files (real mode only)

Both go under `outputs/`, which Git ignores. Do not commit them.

**Species classifier.** Put the trained checkpoint at
`outputs/baselines/efficientnet_b0_v1/best.pt`. Ask the team for the file. If it arrives as `best.pt.zip`, rename it to `best.pt` and do **not** unzip it, because a PyTorch checkpoint is already a zip file.

**Animal detector.** Download MegaDetector `MDV6-yolov10-e` from Zenodo record `23992557` and unpack it.

Windows (PowerShell):
```powershell
New-Item -ItemType Directory -Force outputs\detection\models\sparrow-zoo-0.33.0
Invoke-WebRequest "https://zenodo.org/records/23992557/files/camera_trap__detector__MDV6-yolov10-e.zip" -OutFile outputs\detection\MDV6.zip
Expand-Archive outputs\detection\MDV6.zip -DestinationPath outputs\detection\models\sparrow-zoo-0.33.0 -Force
```

macOS / Linux / AWS: follow the checksum-verified steps in [animal_detection.md](animal_detection.md#set-up-the-isolated-cpu-environment).

Check that all three files are in place. Each command should print `True`:
```powershell
Test-Path outputs\detection\models\sparrow-zoo-0.33.0\MDV6-yolov10-e\manifest.toml
Test-Path outputs\detection\models\sparrow-zoo-0.33.0\MDV6-yolov10-e\1\model.onnx
Test-Path outputs\baselines\efficientnet_b0_v1\best.pt
```

If a file is missing, the app still starts. When you click **Identify animals** it shows which file is missing and suggests `--mode mock`.

**Windows: "Checkpoint manifest hash differs".** Git converted `dataset_manifest.csv` to Windows line endings. Restore the original bytes:
```powershell
Remove-Item Code\configs\dataset_manifest.csv
git -c core.autocrlf=false checkout -- Code/configs/dataset_manifest.csv
```

## 3. Run

```bash
streamlit run app/streamlit_app.py                 # real mode
streamlit run app/streamlit_app.py -- --mode mock  # demo mode
```

The app opens at http://localhost:8501. Stop it with **Ctrl+C**. On AWS, VS Code Remote-SSH forwards port 8501 to your browser.

The first identification in real mode takes 10–30 seconds while the models load. Later ones reuse the loaded models.

### Settings

Every setting can be set with a command-line option after `--`, or with an environment variable. The command line takes precedence.

| Option | Environment variable | Default |
|---|---|---|
| `--mode` | `WILDQUEST_MODE` | `real` (or `mock`) |
| `--checkpoint` | `WILDQUEST_CHECKPOINT` | `outputs/baselines/efficientnet_b0_v1/best.pt` |
| `--detector-bundle` | `WILDQUEST_DETECTOR_BUNDLE` | `outputs/detection/models/sparrow-zoo-0.33.0/MDV6-yolov10-e` |
| `--detector-device` | `WILDQUEST_DETECTOR_DEVICE` | `cpu` |
| `--classifier-device` | `WILDQUEST_CLASSIFIER_DEVICE` | `cpu` |
| `--detector-threshold` | `WILDQUEST_DETECTOR_THRESHOLD` | `0.20` |
| `--gamification-config` | `WILDQUEST_GAMIFICATION_CONFIG` | `Code/configs/gamification.json` |
| `--data-dir` | `WILDQUEST_DATA_DIR` | `outputs/app` |

**Start on CPU (default)**
```bash
streamlit run app/streamlit_app.py
```

**Start on CUDA** (both models on the first GPU)
```bash
streamlit run app/streamlit_app.py -- --detector-device cuda:0 --classifier-device cuda:0
```
If MegaDetector does not start on the requested device, the Identify page says so (for example "requested detector device cuda:0, but SPARROW-Engine is using cpu") instead of quietly running elsewhere. Install the GPU pair above, or start on CPU.

**Models stored somewhere else** (for example, a shared folder on AWS)
```bash
streamlit run app/streamlit_app.py -- \
  --checkpoint /path/to/best.pt \
  --detector-bundle /path/to/sparrow-zoo-0.33.0/MDV6-yolov10-e
```
Relative paths are resolved from the repository root. The same settings work as environment variables, for example `WILDQUEST_CHECKPOINT=/path/to/best.pt`.

The review threshold (70% by default) is read from `Code/configs/gamification.json`, so the app and the observation service always use the same value.

## 4. Pages

| Page | What it does |
|---|---|
| **Identify** | Upload a photo or use the camera. Optional details: keep a copy of the photo (on by default) and a latitude/longitude pair. Shows numbered boxes, and for each animal: species, confidence, a ✅ Verified / 🕒 Needs review badge, the XP earned or the reason for 0 XP, and the top-3 alternatives. |
| **Collection** | All 25 species as field-guide cards grouped by birds, mammals, reptiles and amphibians. Undiscovered species are shown with 🔒. Search by common or scientific name and filter by group or discovery status. |
| **History** | Every observation, newest first, with a photo thumbnail, time, species, confidence bar, status, XP result, encounter number and whether a location was shared. Filter by species and status. Exact coordinates are never displayed. |
| **Profile** | Total XP, species discovered, observation counts, collection progress and recent discoveries. |

Each result card shows the species, its status and the XP first. The classifier and detector confidence and the top-3 alternatives are under **Confidence details**.

Each submission uses the full fingerprint of the original photo bytes. WildQuest saves its detection plan and assigns one permanent ID per animal before writing any journal entries. **Try again** retries only the unfinished stage. It runs detection again only if there is no plan, classifies unfinished crops from the saved boxes and retries journal saves with the exact original events. The result shows entries already recorded and animals still waiting to be classified or saved.

After a restart, re-upload the same file and select **Identify animals**. The original capture or upload time, location and photo preference carry forward. Completed submissions display their existing observations without another XP award. A storage interruption after a journal commit is reconciled on retry. If two browser sessions submit the same file for the same profile, they use the first detection plan accepted by SQLite.

If photo retention fails, the app explains the failure and uses an empty photo reference for the observation. The retry preserves that reference. If a photo was recorded by an older app version, use **History** to see the existing entries. The app cannot safely resume old partial submissions because their original boxes were never saved.

In demo mode, **Demo settings** in the sidebar forces a result: one animal, several animals, uncertain, no animal, or service error.

## 5. Where data is stored

Everything is local and Git-ignored, under `outputs/app/` (or `--data-dir`):

| File | Contents |
|---|---|
| `wildquest.db` / `demo.db` | Observations, encounters, XP awards and resumable identification sessions (SQLite) |
| `photos/` / `demo_photos/` | Downsized copies of kept photos (max 1280 px, JPEG) |
| `profile.json` | This computer's local profile ID |

To start over, stop the app and delete `outputs/app/`.

## 6. Tests

```bash
python -m unittest Code.tests.test_app_integration Code.tests.test_app_contract Code.tests.test_identification_sessions -v
```

These tests need no model files or downloaded images. They use fake pipelines, the mock provider and temporary databases, and run the app headlessly with Streamlit's `AppTest`. The "missing ScriptRunContext" log lines during the UI tests are expected.

To run the whole project suite: `python -m unittest discover -s Code/tests`. On Windows, a few tests in other modules fail unless the terminal runs as Administrator (symlink tests) and because SQLite keeps temporary files open during cleanup. These are environment limits, not app failures.
