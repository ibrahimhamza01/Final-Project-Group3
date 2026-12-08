# WildQuest app setup

WildQuest recognizes 25 supported wildlife species from the Washington, D.C., Maryland, and Northern Virginia region. The app has two activities.

| Activity | Photo source | Result |
|---|---|---|
| Photo Identification | Gallery upload | Detector-free ConvNeXt-Small 384 suggestion, calibrated confidence, alternatives and abstention. Saved separately from the journal. |
| Wildlife Discovery | Camera capture | MegaDetector V6 boxes and localized ConvNeXt suggestions, plus a separate whole-image result. Localized observations enter the journal as pending verification with zero XP. |

Review connects camera captures to the journal, collection and XP. Unsupported species and photographs without wildlife can receive confident model suggestions, so every discovery starts pending.

## Review a discovery

1. Submit a camera capture in **Wildlife Discovery**. Keep the photo if you want to approve a localized observation later.
2. Open the animal’s **Review observation** button or choose **Review** in the sidebar. Inspect the capture, highlighted animal, padded crop and model evidence.
3. Approve the suggested species, choose a different supported species and give a reason, or reject with a category and reason. A missing original capture allows rejection or leaving the observation pending.
4. Check the decision and XP in **History**. **Collection** and **Profile** update from the committed verified species and XP ledger.

Review decisions belong to the shared local profile for this installation. Demo and real observations, photos and rewards use separate journals.

## Install and run

Run from the repository root with Python 3.13 in a virtual environment.

**Demo** uses deterministic predictions and a separate demo journal. The sidebar can force a single, multiple, uncertain, no-animal or error result.

```bash
python -m pip install -r app/requirements.txt
python -m streamlit run app/streamlit_app.py -- --mode mock
```

**CPU** uses the same installation sequence as CI.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0 torchvision==0.28.0
python -m pip install -r Code/requirements.txt -r app/requirements.txt
python -m pip check
python Code/scripts/check_environment.py --profile cpu-ci
python -m streamlit run app/streamlit_app.py
```

**CUDA** uses matching CUDA builds of PyTorch and torchvision and the GPU detector and ONNX Runtime wheels. Use the existing course GPU environment or install the versions in the GPU reproduction guide. [Environment profiles and GPU setup](reproducibility.md)

```bash
python Code/scripts/check_environment.py --profile gpu
python -m streamlit run app/streamlit_app.py -- --classifier-device cuda:0 --detector-device cuda:0
```

The app opens locally on port 8501. On a remote host, forward the port to your local browser and grant camera access for Wildlife Discovery. Browsers require a secure context for camera access. Localhost works for a forwarded port.

## Model artifacts

| Artifact | Default path | SHA-256 |
|---|---|---|
| ConvNeXt-Small 384 checkpoint | `outputs/classifier_experiments/convnext_small_384_v1/best.pt` | `110f4846f6faf33284fb344cc4d7f390d80c450135b15301414e8a3c48a74e6f` |
| MegaDetector V6 model ONNX | `outputs/detection/model-zoo-0.33.0.ciHmFu/MDV6-yolov10-e/1/model.onnx` | `9a9f22b85046496fb3b8cdb9b8ad27a4485bf6daf1f43de7fb10f9b44e702c13` |

Obtain the approved checkpoint and provenance from the team using the documented filenames. For discovery, unpack the approved detector bundle with its manifest and labels. The loaders verify the selected checkpoint and its provenance, class ordering and preprocessing metadata, and the three pinned detector files. Only the classifier is required for gallery identification. [Artifact retrieval and verification](cv_pipeline_improvement.md#v2-runtime) · [MegaDetector bundle setup](animal_detection.md#set-up-the-isolated-cpu-environment)

The first prediction loads the classifier. The first discovery also initializes MegaDetector. Missing or incompatible artifacts are reported when the affected stage runs. Restore the configured artifact and use **Try again**. A completed result can be read without model files.

Command-line options after `--` take precedence over environment variables. Relative paths are resolved from the repository root.

| Option | Environment variable | Default |
|---|---|---|
| `--mode` | `WILDQUEST_MODE` | `real` |
| `--checkpoint` | `WILDQUEST_CHECKPOINT` | Checkpoint from the selected V2 policy |
| `--detector-bundle` | `WILDQUEST_DETECTOR_BUNDLE` | Bundle from `Code/configs/inference_v2.json` |
| `--classifier-device` | `WILDQUEST_CLASSIFIER_DEVICE` | `cpu` |
| `--detector-device` | `WILDQUEST_DETECTOR_DEVICE` | `cpu` |
| `--gamification-config` | `WILDQUEST_GAMIFICATION_CONFIG` | `Code/configs/gamification.json` |
| `--data-dir` | `WILDQUEST_DATA_DIR` | `outputs/app` |

Path overrides still require the selected artifact hashes. Restart Streamlit to change the MegaDetector device or model location. The production configs own the policies, including the detector threshold.

## History and recovery

Use **Saved submissions** on either photo page to reopen a result for that activity. Newest updates appear first. Re-upload the same gallery file to retry a failed identification. During discovery, an optional retained copy allows retry after restart. If retention is off, keep the current camera capture open while retrying inference. Saving a completed prediction can be retried without its photo.

Discovery records EXIF capture time when usable and otherwise uses the submission time. Location is optional and requires both coordinates. The UI indicates whether location was shared.

| Local data | Contents |
|---|---|
| `wildquest.db` / `demo.db` | Observations, review decisions, encounter links, XP ledger, inference sessions and model provenance |
| `photos/` / `demo_photos/` | Lossless oriented PNG captures with photo metadata removed when retention is enabled. Older retained JPEGs are still readable. |
| `profile.json` | Stable local profile ID |

Gallery photos are processed from the upload and only the evidence and submission metadata are persisted. Retained discovery captures can be larger than the old JPEG previews. Keep the local data folder private if photos or coordinates are sensitive.

## Regression checks

```bash
python -m unittest discover -s Code/tests -v
python Code/scripts/check_repository.py --check-python
git diff --check
```

The automated application suite uses generated photos, temporary SQLite databases, fixture models and Streamlit AppTest. [Persistence and verification design](app_integration.md)
