# Streamlit and adaptive inference

Photo Identification runs ConvNeXt-Small 384 on the oriented full image using the standalone policy. Wildlife Discovery uses the adaptive policy and MegaDetector V6. Both policies resolve through the production V2 loader. [Setup and artifact locations](app_setup.md) · [Selected policies](../experiments/classifier_improvement/results/selected_policies.json)

| Accepted detections | Discovery evidence |
|---|---|
| Zero | Whole-image suggestion when available. A successful empty plan is saved and creates no observations. |
| One | The original detector box and a separate padded crop. The localized result combines the raw full-image and crop probabilities before calibration. |
| Multiple | Each padded crop is classified independently. Whole-image evidence is stored and displayed separately. |

Both the CLI and the app call the same V2 methods for plan geometry, probability validation, routing inputs, fusion, calibration and acceptance. The app uses the stages separately to commit progress. The shared classifier is cached per verified artifact and device and protected by a lock during inference. The app initializes SPARROW only on a discovery detector call and serializes access to its process-global runtime. Demo requests use fixtures with a separate database and photo directory.

## Session state and recovery

Each submission is keyed by the local profile, the original bytes' SHA-256 and the activity. Demo scenarios add a separate scope. The same original photo can have a gallery result and a discovery. Detection indices, original boxes, padded crop coordinates and the initial detection count persist before classification. SQLite gives each usable box a permanent animal ID and an observation request ID.

The session stores the raw whole-image vector and calibrated photo-level evidence. Each animal stores its raw crop vector and the final scoped evidence with the calibration temperature, source, disagreement and acceptance reasons. The submission pins the resolved policy, model artifact hashes, class ordering, paths, devices and package versions. Unfinished inference resumes with that configuration. If software, paths or devices change, restore the original configuration to continue model work. Saving or viewing committed results needs no model access.

If discovery finds only one animal and the full-image call fails, the successful crop can be displayed as provisional. The app waits for the full image before finalizing the fusion result or creating the journal request. Multiple-animal crop results can be finalized even when the full-image call or other crops fail. If the detector returns a mix of usable and invalid boxes, the usable plan commits and the invalid entries remain warnings. This retains the original routing count and identities.

SQLite keeps transactions short. A concurrent request may do redundant inference, and only the first successful stage output commits. Workers use the committed plan and probabilities when assembling evidence. A journal request freezes the original time, location, image reference, suggested class, calibrated confidence and verification requirement. If a process exits after the journal commits but before the session records the link, replaying the same immutable request recovers the existing observation. A conflicting payload is surfaced and receives no new award.

Saved submissions reopen from SQLite after restart. When photo retention is enabled, a discovery capture is stored as full-size lossless RGB so the app can validate the original pixel digest and resume. If photo retention fails, the observation can still use an empty image reference. Interrupted inference without the original pixels requires the original photo. Processed gallery photos are retained only as evidence. Byte changes from recapture, editing or re-encoding create a separate submission. Encounter rules remain available for explicitly reviewed records.

## Verification and migration

Localized V2 discovery requests carry `requires_verification`. The service records them as `NEEDS_REVIEW` regardless of calibrated confidence. The observation database rejects any new verified V2 request and any XP ledger entry for an unverified observation. The app database additionally requires a matching frozen animal event with localized evidence. A gallery result and a photo-level discovery result cannot create those events. Only verified observations can unlock species or participate in verified encounter rules.

Both SQLite schemas migrate additively under write locks. Existing observation IDs, encounters, rewards, and historical inference sessions remain readable. A previously recorded discovery is recovered as historical when the original bytes are submitted again. Earlier unfinished model stages use a different classifier and are kept as historical records. An already committed journal request can still be linked to its earlier session after an interruption. Earlier observation-only records remain in History. The app provides no reviewer controls in Stage 2.

Stage 3 should attach reviewer decisions and any corrected species to the existing observation while keeping its suggested class and immutable request available for retries. Apply encounter rules, collection updates and ledger writes in the same transaction as an explicit approval. A correction needs a separate verified species field or decision record so an observation still matches its original request.

## Verification runs

The automated suite covers the app, inference contracts, SQLite migration and recovery, and XP invariants. Real-model Streamlit AppTest smoke runs on CPU and NVIDIA A10G used development validation photos `462023620`, `332318791` and `380309604`. The gallery result and each discovery's persisted whole-image and localized evidence matched the production V2 CLI exactly on each device. The discovery photos yielded one, three and zero boxes. Both runs loaded one classifier and one detector and stored four pending observations with zero XP. AppTest supplies image bytes directly to the camera widget. The CUDA detector reported CPU fallback for decoding its oriented PNG input while running the detector on the requested CUDA device.
