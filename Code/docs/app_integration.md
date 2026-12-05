# App Integration (Issue #19)

This document explains how the Streamlit app connects to the inference pipeline (#11) and the observation and gamification service (#12), the design choices behind it, and the results of end-to-end testing. For installing and running the app, see [app_setup.md](app_setup.md).

## Architecture

```
photo ─► Identify page ─► InferenceProvider ─► InferencePipeline (#11)
                │              (real or mock)     MegaDetector V6 → EfficientNet-B0
                │                    │
                │          adapt_inference_result()  pixel boxes → normalized boxes,
                │                    │               partial → ok + warnings
                │                    ▼
                │            parse_prediction()    one validated contract (app/contracts.py)
                │                    │
                └──────────► ObservationProvider ─► ObservationService (#12) ─► SQLite
                                     │                 status, encounters, XP
                                     ▼
                       Collection · History · Profile pages
```

| File | Role |
|---|---|
| `app/streamlit_app.py` | Shell: sidebar, navigation, demo banner, and the cached model loader |
| `app/config.py` | `AppConfig`: defaults, then `WILDQUEST_*` environment variables, then CLI options |
| `app/providers/inference.py` | Builds the real pipeline, checks model files, and adapts pipeline output to the UI contract |
| `app/providers/observations.py` | Wraps `ObservationService`: request IDs, capture time, history with XP outcomes |
| `app/contracts.py` | The single prediction contract shared by the real and mock providers |
| `app/photos.py` | Optional photo retention, thumbnails and location validation |
| `app/components/` | Theme additions, status badges, labels and formatting |
| `app/views/` | One module per page: `identify`, `collection`, `history`, `profile` |
| `.streamlit/config.toml` | Theme (forest green on warm paper, serif headings) |

## Design decisions

**One contract, two providers.** Real and mock inference both return the dict format in `app/contracts.py`, and `parse_prediction()` validates it before anything is shown or stored. The pages do not know which provider is active. Pipeline statuses are mapped as follows: `no_detection` becomes `no_animal`; `partial` becomes `ok` with a warning for each failed crop; and an `error`, or a `partial` with no successful crops, becomes `error`.

**Models load once.** `get_pipeline()` uses `st.cache_resource`, keyed on the full configuration, so Streamlit reruns never reload the models. Missing files raise `ModelSetupError` with the exact path and a `--mode mock` hint. The error appears on the Identify page instead of crashing the app.

**Stable animal identities.** Each animal's request ID is `{user_id}:{sha256(photo)[:32]}:{detection_index}`. `detection_index` is the animal's position in MegaDetector's output, not its position among the animals that were classified successfully.
- The pipeline lists successful predictions in detector order and reports every failed crop with its `detection_index`. `detector_indices()` in `app/providers/inference.py` recovers each prediction's detector index from those two lists.
- Example: detector animal 0 fails to crop and animal 1 (a raccoon) is saved. On retry both succeed. The raccoon keeps ID `…:1` and comes back as `DUPLICATE_REQUEST`, and animal 0 is recorded as `…:0`. With list positions, the raccoon would have been `…:0` the first time and could have been linked to the wrong animal on retry.
- Regression tests: `TestStableDetectionIdentity` (service level) and `test_retry_after_partial_result_keeps_first_animal_and_adds_second` (UI level). Both fail if the request ID goes back to list positions.

**XP cannot be farmed by repeating a request.**
- Re-uploading the same photo returns `DUPLICATE_REQUEST` with 0 XP, even at a different upload time.
- Results are cached in `st.session_state` per photo, so a page rerun never records twice.

**Retry.** A **🔄 Try again** button appears when identification fails, when some animals fail (`partial`), or when saving fails. A retry runs identification again and replaces the cached result. Already-saved animals come back as `DUPLICATE_REQUEST` with 0 XP ("1 already in your journal"), and only newly identified animals are added.

**Storage errors.** `ObservationProvider` raises `StorageError` with the database path and a suggested fix whenever SQLite or the file system fails. The Identify page shows "identified but not saved" with **Try again**, and other pages show the message instead of a traceback. If keeping a photo copy fails, the observation is still saved without the photo and a notice explains why.

**Only identified animals are stored.** `no_animal`, `error` and unreadable files save nothing: no observation and no photo.

**Uncertain predictions stay pending.** The review threshold comes from `Code/configs/gamification.json` through `GamificationConfig`, so the UI text and the service always agree. Below the threshold an observation is `NEEDS_REVIEW`. It earns no XP, does not unlock the species, and is counted separately as "awaiting review".

**Observation time.** The app uses the photo's EXIF `DateTimeOriginal`, with `OffsetTimeOriginal` when present. It falls back to the upload time when there is no capture time or the capture time is more than 10 minutes in the future. The Identify page says which one was used.

**Privacy.**
- Location is optional. It must be a complete, in-range latitude/longitude pair, and it is only used to separate encounters. The UI shows "📍 Shared" and never the coordinates.
- Keeping a photo copy is optional and on by default. Copies are downsized to 1280 px and stored locally under `outputs/app/photos/`, named by fingerprint.
- `photo_path()` only accepts names the app wrote itself, so a stored `image_ref` cannot point outside the photo folder.

**Demo and real data are separate.** Demo mode uses `demo.db` and `demo_photos/` and shows a banner on every page.

**Threading.** `ObservationService` opens a SQLite connection per operation, because Streamlit runs each session on its own thread.

**Result cards.** Species, status badge and XP come first. Confidence bars, the top-3 table and detector confidence are inside a **Confidence details** expander.

**Accessibility.** Status is always shown as icon plus word (✅ Verified, 🕒 Needs review, ❌ Rejected), never by color alone. Box numbers in the photo match the numbered result cards. The layout stacks into one column on phone-width screens.

## Automated tests

`Code/tests/test_app_integration.py` (48 tests) and `Code/tests/test_app_contract.py` (12 tests): 60 tests, all passing on Linux and Windows. They cover:

- the pipeline adapter: box normalization, all 25 class mappings, `partial`, `no_detection`, `error`
- stable detection indices across partial failures and retries, in both orders
- retry after a partial result, a service error and a database failure
- unreadable database and photo-copy failures shown as messages, not crashes
- configuration precedence, separation of the demo and real databases, and a stable local profile
- observation recording:
  - first discovery, duplicate request, same and new encounters
  - pending review, persistence across restarts, profile separation
- EXIF capture time and the fallback to upload time
- photo saving, thumbnails, path safety and location validation
- collection search and filters, history filters, and that coordinates are never displayed
- headless UI runs of every page and state, including real mode with a fake pipeline and real mode with missing model files

## Manual end-to-end test (real mode)

Run on Windows 11, CPU only, with MegaDetector `MDV6-yolov10-e` and the `efficientnet_b0_v1` checkpoint.

| # | Scenario | Expected | Result |
|---|---|---|---|
| 1 | One animal (raccoon) | Box drawn, correct species, verified | ✅ Raccoon 100%, detector 91% |
| 2 | Several animals (two fawns) | One box and card per animal | ✅ 2 × White-tailed Deer 100%, detector 98% |
| 3 | First discovery | +100 XP, "New in your collection" | ✅ +100 XP, species count rose |
| 4 | Second animal of the same species in the same photo | Same encounter, 0 XP | ✅ +100 total for two deer, not +200 |
| 5 | Same species again within the encounter window | 0 XP with a reason | ✅ "Same encounter as an earlier sighting" |
| 6 | Same photo uploaded again | Duplicate, nothing new saved | ✅ 0 XP, total unchanged |
| 7 | No animal (blank image) | "No animal found", nothing saved | ✅ |
| 8 | Corrupted file (text renamed to `.jpg`) | Clear error, no crash | ✅ "could not be read as an image" |
| 9 | No GPS / no capture time | Upload time used, "location not shared" | ✅ |
| 10 | Restart the app | XP, collection and history still present | ✅ |

## Known limitations

- **Closed set of 25 species.** The classifier always picks one of the 25 DMV species, even for animals outside that list. In testing, a house cat was labelled Raccoon at 90% and verified. The confidence analysis in #14 shows the same pattern: 64 validation errors had high confidence. Raising `review_threshold` to 0.90, as #14 recommends, would send more of these to review. Rejecting out-of-set animals entirely needs an open-set or "other animal" class.
- **No reviewer screen yet.** `NEEDS_REVIEW` observations are stored and shown but cannot be approved or rejected in the app.
- **Single local profile.** Each computer gets one `local-…` profile ID. There are no accounts or sync.
- **CPU speed.** On CPU the first identification takes 10–30 seconds while the models load. Later photos take a few seconds each.