# App Integration (Issue #19)

This document explains how the Streamlit app connects to the inference pipeline (#11) and the observation and gamification service (#12), the design choices behind it, and the results of end-to-end testing. For installing and running the app, see [app_setup.md](app_setup.md).

Real mode uses the legacy MegaDetector and EfficientNet crop pipeline. The
planned adapter for the opt-in V2 backend has separate evidence, review and
persistent session requirements. [V2 Streamlit integration requirements](cv_pipeline_improvement.md#subsequent-streamlit-integration)

## Architecture

```
Photo bytes → Identify → durable submission and detection plan (SQLite)
                           │                 ↑
                           └─► Inference provider → detect once, classify saved crops
                           │
                           └─► immutable event → ObservationService → observations and XP
                                    ↑                                      │
                                    └──────────── request and observation IDs
                                                                           ↓
                                                             Collection · History · Profile
```

| File | Role |
|---|---|
| `app/streamlit_app.py` | Shell: sidebar, navigation, demo banner, and the cached model loader |
| `app/config.py` | `AppConfig`: defaults, then `WILDQUEST_*` environment variables, then CLI options |
| `app/providers/inference.py` | Builds the real pipeline, checks model files, and adapts pipeline output to the UI contract |
| `app/providers/observations.py` | Submits frozen events to `ObservationService` and checks journal links |
| `app/identification_sessions.py` | Resumes detection, classification and saving and assembles the results |
| `app/identification_store.py` | Owns the versioned session tables and transactional state updates |
| `app/contracts.py` | The single prediction contract shared by the real and mock providers |
| `app/photos.py` | Optional photo retention, thumbnails and location validation |
| `app/components/` | Theme additions, status badges, labels and formatting |
| `app/views/` | One module per page: `identify`, `collection`, `history`, `profile` |
| `.streamlit/config.toml` | Theme (forest green on warm paper, serif headings) |

## Design decisions

**Photo and animal identity.** The app identifies a submission by local profile and the full SHA-256 of the original upload bytes. Demo scenarios have separate identities in the demo database. The first usable detector result is published as a single plan with every valid half-open pixel box and a permanent animal ID for each box. All observation request IDs include the submission and animal IDs. The original detector index is kept for diagnostics. Two boxes of the same species have distinct identities and observations, and encounter rewards still come from the journal service.

**Inference and result cards.** The shared pipeline exposes detection and per-box classification on the same oriented RGB pixels. The CLI still runs the whole pipeline and emits its original JSON format. Streamlit initializes models lazily and caches them by configuration. The app renders the persisted boxes on the oriented upload. The response contract checks unique animal and request IDs, and each card uses those IDs to show the matching journal status and XP.

**Retry and restart.** If detection fails before a plan exists, **Try again** retries the detector. A successful empty plan is a completed no-animal result. With a saved plan, retry classifies only unfinished crops using their original boxes. When classification succeeded and saving failed, the retry sends only unfinished journal events using the original user, species, confidence, UTC time, location and image reference. Re-upload the same bytes after a restart. A completed upload restores the results and current journal status without loading models or awarding XP.

**Transactions and concurrency.** The app uses its own additive, versioned SQLite tables for submissions and animals. The existing version 1 journal schema, observation IDs, encounter relationships and XP ledger stay authoritative. Database locks are held only for short state changes. Concurrent workers can both attempt inference. The first persisted plan and the first successful classification for each animal win, and workers read the accepted state before recording. The journal transaction remains responsible for one observation per request and for awarding XP. If the journal commits before the app can save the observation link, a retry sends the identical event, receives a duplicate with zero new XP, and restores the link. A conflicting payload stays an explicit error and gets no badge or reward.

**Older journals.** If a photo has no session and matches a legacy request prefix, the app directs the user to the existing History entries. Old requests identified slots with a truncated fingerprint and did not persist the detection geometry. Legacy partial submissions stay as recorded, with their original journal rows and awards preserved.

**Uncertain predictions stay pending.** The review threshold comes from `Code/configs/gamification.json` through `GamificationConfig`, so the UI text and the service always agree. Below the threshold an observation is `NEEDS_REVIEW`. It earns no XP, does not unlock the species, and is counted separately as "awaiting review".

**Observation time.** The app uses the photo's EXIF `DateTimeOriginal`, with `OffsetTimeOriginal` when present. It falls back to the upload time when there is no capture time or the capture time is more than 10 minutes in the future. The Identify page says which one was used.

**Privacy.**
- Location is optional. It must be a complete, in-range latitude/longitude pair, and it is only used to separate encounters. The UI shows "📍 Shared" and never the coordinates.
- Keeping a photo copy is optional and on by default. Copies are downsized to 1280 px and stored locally under `outputs/app/photos/`. If retention fails, the app explains the failure and freezes the event with an empty image reference. Retrying the observation keeps that reference.
- `photo_path()` only accepts names the app wrote itself, so a stored `image_ref` cannot point outside the photo folder.

**Demo and real data are separate.** Demo mode uses `demo.db` and `demo_photos/` and shows a banner on every page.

**Result cards.** Species, status badge and XP come first. Confidence bars, the top-3 table and detector confidence are inside a **Confidence details** expander.

**Accessibility.** Status is always shown as icon plus word (✅ Verified, 🕒 Needs review, ❌ Rejected), never by color alone. Box numbers in the photo match the numbered result cards. The layout stacks into one column on phone-width screens.

## Automated tests

The app contract, integration and identification-session suites use generated images, fake models, temporary SQLite databases and Streamlit AppTest. They cover detector reordering, failures at any crop position, storage interruptions before and after commit, concurrent workers, changed payload conflicts, legacy uploads and demo isolation. The existing inference and gamification suites also exercise the CLI and journal contracts.

The reordered-detection regression starts with a failed Mallard crop and a saved Raccoon. The retry uses the original Mallard box and records one observation per species for 200 XP total. The fake detector would reverse its output on a second call, and the test asserts that it only runs once.

## Manual end-to-end test (real mode)

Original integration smoke test on Windows 11, CPU only, with MegaDetector `MDV6-yolov10-e` and the `efficientnet_b0_v1` checkpoint.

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

- **Identity applies to one byte-for-byte submission.** Re-encoded or edited uploads start new submissions, as do different photos of the same individual animal.
- **Unfinished classification needs the original upload and model settings.** The history JPEG is a downsized copy. Session provenance records model paths, devices and detector threshold, so keep the original model files in place. Saving already classified animals works without the models.

- **Closed set of 25 species.** The classifier always picks one of the 25 DMV species, even for animals outside that list. In testing, a house cat was labelled Raccoon at 90% and verified. The confidence analysis in #14 shows the same pattern: 64 validation errors had high confidence. Raising `review_threshold` to 0.90, as #14 recommends, would send more of these to review. Rejecting out-of-set animals entirely needs an open-set or "other animal" class.
- **No reviewer screen yet.** `NEEDS_REVIEW` observations are stored and shown but cannot be approved or rejected in the app.
- **Single local profile.** Each computer gets one `local-…` profile ID. There are no accounts or sync.
- **CPU speed.** On CPU the first identification takes 10–30 seconds while the models load. Later photos take a few seconds each.
