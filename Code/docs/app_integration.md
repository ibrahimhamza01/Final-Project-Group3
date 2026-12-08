# Streamlit and adaptive inference

Photo Identification runs ConvNeXt-Small 384 on the oriented full image using the standalone policy. Wildlife Discovery accepts uploads and live camera captures through one persistent workflow using the adaptive policy and MegaDetector V6. Both policies resolve through the production V2 loader. [Setup and artifact locations](app_setup.md) · [Selected policies](../experiments/classifier_improvement/results/selected_policies.json)

| Accepted detections | Discovery evidence |
|---|---|
| Zero | Whole-image suggestion when available. A successful empty plan is saved and creates no observations. |
| One | The original detector box and a separate padded crop. The localized result combines the raw full-image and crop probabilities before calibration. |
| Multiple | Each padded crop is classified independently. Whole-image evidence is stored and displayed separately. |

Both the CLI and the app call the same V2 methods for plan geometry, probability validation, routing inputs, fusion, calibration and acceptance. The app uses the stages separately to commit progress. The shared classifier is cached per verified artifact and device and protected by a lock during inference. The app initializes SPARROW only on a discovery detector call and serializes access to its process-global runtime. Demo requests use fixtures with a separate database and photo directory.

## Session state and recovery

Each submission is keyed by the local profile, the original bytes' SHA-256 and the activity. Demo scenarios add a separate scope. The same original photo can have a gallery result and a discovery. Detection indices, original boxes, padded crop coordinates and the initial detection count persist before classification. SQLite gives each usable box a permanent animal ID and an observation request ID.

The SQLite v5 migration adds an immutable photo source to new Discovery submissions. Discovery, Review and History display the first saved source, including when identical bytes are resubmitted through the other input option. A file upload remains an upload after species acceptance. Earlier submissions keep their review history and display an unrecorded source. The provenance check recognizes the reviewed Stage 4 and upload implementations as compatible with the submission metadata and reward changes. It still requires the original model, inference policy and runtime settings.

The session stores the raw whole-image vector and calibrated photo-level evidence. Each animal stores its raw crop vector and the final scoped evidence with the calibration temperature, source, disagreement and acceptance reasons. The submission pins the policy, model artifact hashes, class ordering, paths, devices, runtime versions and a SHA-256 digest of the inference implementation. The app compares this provenance before running a missing inference stage or building final evidence from previously saved raw vectors. Matching settings and code are required for both operations. Older sessions without an implementation digest can display their committed evidence and reconcile journal writes using finalized localized evidence. Remaining model work in those sessions is unavailable after migration.

If discovery finds only one animal and the full-image call fails, the successful crop can be displayed as provisional. The app waits for the full image before finalizing the fusion result or creating the journal request. Multiple-animal crop results can be finalized even when the full-image call or other crops fail. If the detector returns a mix of usable and invalid boxes, the usable plan commits and the invalid entries remain warnings. This retains the original routing count and identities.

A failed detection attempt with no usable boxes leaves the detection count unset so a later attempt can commit its own plan. A successful zero-detection plan commits `0`. The v4 identification migration clears the stale count only for failed discovery sessions with no animal rows, then restores the existing immutability trigger in the same transaction. This preserves prior captures, evidence, requests and journal rewards.

SQLite keeps transactions short. A concurrent request may do redundant inference, and only the first successful stage output commits. Workers use the committed plan and probabilities when assembling evidence. A journal request freezes the original time, location, image reference, suggested class, calibrated confidence and verification requirement. If a process exits after the journal commits but before the session records the link, replaying the same immutable request recovers the existing observation. A conflicting payload is surfaced and receives no new award.

Saved submissions reopen from SQLite after restart. When photo retention is enabled, a discovery capture is stored as full-size lossless RGB so the app can validate the original pixel digest for recovery and review. The stored copy contains oriented pixels with photo metadata removed. If retention fails or is disabled, the observation can still use an empty image reference. Interrupted inference without retained pixels requires the original upload. Processed gallery photos are retained only as evidence. Byte changes from recapture, editing or re-encoding create a separate submission and remain subject to encounter deduplication.

## Verification and migration

Localized V2 discovery requests carry `requires_verification`. The service starts each at `NEEDS_REVIEW` inside the recording transaction. A new real Discovery can move to automatic model acceptance and earn an eligible award in that same transaction if its persisted, localized evidence and retained photo meet the app’s separate reward rule. Other localized observations remain pending for manual review. Gallery results and photo-level discovery suggestions stay outside the journal. [Discovery XP policy](discovery_acceptance.md)

Open **Review** or use **Review observation** on a pending Discovery result. For each animal the page shows the retained capture with its original box, the padded crop, capture time, optional coordinates, suggested species, calibrated top three, prediction source, and uncertainty. The reviewer can approve the suggestion, select another of the 25 supported species and enter a correction reason, or reject with an unsupported-species or invalid/unidentifiable category and a reason. An approval requires a saved capture that matches the persisted pixel digest and box geometry. When that photo is missing, unreadable or changed, leave the record pending or reject it. The Review queue includes older pending entries, which require the same localized evidence to be eligible for approval.

The review records the owner’s local profile ID, decision, server time, final verified species when applicable, and any reason. A local profile identifies a journal on this installation. Anyone using that profile can review its observations. Local self-review provides neither independent scientific validation nor authenticated expert identification, and its corrections remain journal records.

Model acceptance or human review commits together with the encounter and XP outcome. Discovery and History distinguish the decision sources and display the accepted species. Collection and Profile use the accepted species and committed ledger. Reading a completed submission or a decided observation requires no model access. [Review transactions and XP rules](observation_system.md)

Both SQLite schemas migrate additively under write locks. Existing IDs, historical statuses, encounters and rewards remain intact. Historical terminal records retain their original timestamp and show no invented reviewer. The legacy app recording APIs accept exact replays of existing journal requests. The app can also match an earlier saved capture on resubmission and recover its link to a committed observation. Standalone legacy reproduction remains available through the core observation service with a separate journal.

## Verification runs

The automated suite covers the app, inference contracts, SQLite migrations, recovery, terminal reviews, and XP invariants. Stage 2 compared real-model app evidence with the production V2 CLI on CPU and NVIDIA A10G. Stage 3 exercises pending captures, approval, correction, rejection, profile and collection updates, and recovery after restart. AppTest supplies image bytes directly to the camera widget.
