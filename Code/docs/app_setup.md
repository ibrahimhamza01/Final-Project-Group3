# WildQuest app setup

WildQuest recognizes 25 supported wildlife species from the Washington, D.C., Maryland, and Northern Virginia region. The app has two activities.

| Activity | Photo source | Result |
|---|---|---|
| Photo Identification | Gallery upload | Detector-free ConvNeXt-Small 384 suggestion, calibrated confidence, alternatives and abstention. Saved separately from the journal. |
| Wildlife Discovery | Uploaded photograph or live camera capture | MegaDetector V6 boxes and localized ConvNeXt suggestions, plus a separate whole-image result. Eligible model-accepted observations can earn XP. Other localized observations stay pending. |

Strong single-animal predictions with a matching retained photo can qualify for automatic XP. **Model accepted** identifies that decision in Discovery and History. Unsupported species and photographs without wildlife can receive confident model suggestions. Pending observations use the Review workflow. Confidence is displayed to two decimal places. Positive values below `0.01%` appear as `<0.01%`. [Eligibility and limitations](discovery_acceptance.md)

The formal results cover image-label recognition and inference acceptance on the frozen General and DMV populations. The application uses the same selected inference policies. Automatic XP follows the separate Discovery eligibility rules documented above. [Formal results and deployment limitations](stage5b_final_report.md)

## Review a discovery

1. In **Wildlife Discovery**, choose **Upload photograph** or **Live camera capture** and submit the photo. Keep a copy if you want to approve a localized observation later.
2. For a pending observation, open **Review observation** or choose **Review** in the sidebar. Inspect the source, photo, highlighted animal, padded crop and model evidence. Approval verifies the species shown in the submitted photo. Uploaded photographs retain their source label after either kind of decision.
3. Approve the suggested species, choose a different supported species and give a reason, or reject with a category and reason. A missing original capture allows rejection or leaving the observation pending.
4. Check the decision and XP in **History**. **Collection** and **Profile** update from the accepted species and XP ledger. Model-accepted entries are final in this version.

Review decisions belong to the shared local profile for this installation. Anyone with access to this app instance uses the same profile and can review its captures, including their own. Review provenance records the local profile, decision, time, verified species and any required reason. Local review supports the journal and XP. Independent species verification requires a separate reviewer. Demo and real observations, photos and rewards use separate journals.

## Install and run

Run from the repository root with Python 3.13 in a virtual environment.

**Demo** uses deterministic predictions and a separate demo journal. The sidebar can force a single, multiple, uncertain, no-animal or error result.

```bash
python -m pip install -r app/requirements.txt
python -m streamlit run app/streamlit_app.py -- --mode mock
```

**CPU** uses the same installation sequence as CI, in a separate virtual environment from CUDA.

```bash
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0 torchvision==0.28.0
python -m pip install -r Code/requirements.txt -r app/requirements.txt
python -m pip check
python Code/scripts/check_environment.py --profile cpu-ci
python -m streamlit run app/streamlit_app.py
```

**CUDA** uses matching CUDA builds of PyTorch and torchvision and the GPU detector and ONNX Runtime wheels. Use the existing course GPU environment or install the versions in the GPU reproduction guide. [Environment profiles and GPU setup](reproducibility.md)

```bash
source ~/dl-venv/bin/activate  # Existing course EC2 environment
python -m pip check
python Code/scripts/check_environment.py --profile gpu
umask 077
OMP_NUM_THREADS=2 python -m streamlit run app/streamlit_app.py \
  --server.address 127.0.0.1 --server.port 8501 --server.headless true -- \
  --mode real --classifier-device cuda:0 --detector-device cuda:0 \
  --data-dir outputs/app
```

### Access an EC2 deployment

Keep TCP 8501 closed in the EC2 security group and bind Streamlit to loopback as shown above. Allow SSH from your administrative network. Leave Streamlit running on EC2, then open a separate terminal on your workstation. Set `WILDQUEST_EC2_HOST` to the instance address and `WILDQUEST_SSH_KEY` to your private key path. The course Ubuntu instance uses the `ubuntu` login.

```bash
ssh -i "$WILDQUEST_SSH_KEY" -o ExitOnForwardFailure=yes -N \
  -L 127.0.0.1:8501:127.0.0.1:8501 "ubuntu@$WILDQUEST_EC2_HOST"
```

Open `http://127.0.0.1:8501` from your workstation. Keep the SSH command running while you use the app. Confirm the remote process via `curl --fail http://127.0.0.1:8501/_stcore/health` on EC2 or through the tunnel. If port 8501 is already occupied on your workstation, use `-L 127.0.0.1:8502:127.0.0.1:8501` and open `http://127.0.0.1:8502`. Loopback is a secure browser context for `getUserMedia`. Give camera access to the local origin when prompted. [Browser camera permissions](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia)

### Manual browser and camera verification

Use the SSH tunnel above and a browser on a workstation with a physical webcam. Start with a scratch `--data-dir outputs/app-camera-check` if you want a separate journal.

1. Upload a development or personal image in **Photo Identification**. Confirm the species suggestion, calibrated confidence and Top 3. Check that History has no new observation.
2. In **Wildlife Discovery**, choose **Upload photograph** and confirm that the observation has the upload source label. Then choose **Live camera capture**. Check denial behavior and grant access in browser site settings and reload. Confirm that the physical camera preview works and you can take and submit a photo.
3. Check a photo with an easily visible supported animal and an empty scene. Verify that the animal box aligns with the visible subject and the review uses the same capture and crop. The empty scene should produce a separate whole-image suggestion when no animal is localized.
4. Confirm automatic acceptance and the retained source for a qualifying test photo. Review a second, pending submission and check both decisions in **History**. Restart Streamlit with the same data directory. Reopen the submissions and check that their decisions and rewards persist.
5. Stop Streamlit and the SSH tunnel with `Ctrl+C` in their respective terminals. The forwarded health URL should become unreachable.

## Model artifacts

| Artifact | Default path | SHA-256 |
|---|---|---|
| ConvNeXt-Small 384 checkpoint | `outputs/classifier_experiments/convnext_small_384_v1/best.pt` | `110f4846f6faf33284fb344cc4d7f390d80c450135b15301414e8a3c48a74e6f` |
| ConvNeXt provenance | `outputs/classifier_experiments/convnext_small_384_v1/provenance.json` | `b66aaee1b3f5c7be137bd725648d31b5fa87ba76b74d743c71a7392df71f6443` |
| MegaDetector V6 model ONNX | `outputs/detection/model-zoo-0.33.0.ciHmFu/MDV6-yolov10-e/1/model.onnx` | `9a9f22b85046496fb3b8cdb9b8ad27a4485bf6daf1f43de7fb10f9b44e702c13` |
| MegaDetector manifest | `outputs/detection/model-zoo-0.33.0.ciHmFu/MDV6-yolov10-e/manifest.toml` | `56ecf2dc6f43442d8710ea4d3d4b239b3032373fe6b85298a5befede3bb207fe` |
| MegaDetector labels | `outputs/detection/model-zoo-0.33.0.ciHmFu/MDV6-yolov10-e/labels.txt` | `71bd370ed7edc514c5acfc2fc352363b17585fe6ea7934a32f8933776ba94171` |

Obtain the approved `best.pt` and `provenance.json` through the team’s private artifact transfer and put both files in the checkpoint directory in the table. For discovery, download and verify the approved model archive using the detector guide. Set `detector_model_dir` in that guide to `$PWD/outputs/detection/model-zoo-0.33.0.ciHmFu` for the production default, or pass the unpacked bundle location as `--detector-bundle`. Use `sha256sum` on the five files and compare with the table. The loaders verify these five hashes and check the classifier’s class ordering and preprocessing metadata. Gallery identification requires only the classifier files. [Artifact retrieval and verification](cv_pipeline_improvement.md#v2-runtime) · [MegaDetector bundle setup](animal_detection.md#set-up-the-isolated-cpu-environment)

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

Use **Saved submissions** on either photo page to reopen a result for that activity. Newest updates appear first. Re-upload the same gallery file to retry a failed identification. During discovery, an optional retained copy allows retry after restart. If retention is off, retry with the same photo bytes. Saving a completed prediction can be retried without its photo. Identical photo bytes share one discovery submission across both input options and retain the first saved source.

Discovery records EXIF capture time when usable and otherwise uses the submission time. Location is optional and requires both coordinates. The UI indicates whether location was shared.

| Local data | Contents |
|---|---|
| `wildquest.db` / `demo.db` | Observations, review decisions, encounter links, XP ledger, inference sessions and model provenance |
| `photos/` / `demo_photos/` | Lossless oriented PNG captures with photo metadata removed when retention is enabled. Older retained JPEGs are still readable. |
| `profile.json` | Stable local profile ID |

Gallery photos are processed from the upload and only the evidence and submission metadata are persisted. Retained discovery captures can be larger than the old JPEG previews. Keep the local data folder private if photos or coordinates are sensitive.

Before upgrading an existing journal, stop the app and copy the entire `--data-dir` to a private backup. Keep the database, profile and retained photos together. The first launch applies the SQLite migrations transactionally. Session schema v4 repairs detector retries and v5 records the photo source for new submissions. Session schema v6 and journal schema v4 add automatic acceptance for new real-mode discoveries. Existing pending entries still require review. Check **Saved submissions** and **History** after restarting. If a retained capture is missing or altered, restore its original retained PNG from backup for approval. A submission created without a saved capture can still be rejected or left pending.

## Regression checks

```bash
python -m unittest discover -s Code/tests -v
python Code/scripts/check_repository.py --check-python
git diff --check
```

The automated application suite uses generated photos, temporary SQLite databases, fixture models and Streamlit AppTest. AppTest supplies photo bytes directly to the camera widget. Follow the physical camera checklist for workstation camera permissions and capture. [Persistence and verification design](app_integration.md) · [Stage 4 readiness report](stage4_readiness.md)
