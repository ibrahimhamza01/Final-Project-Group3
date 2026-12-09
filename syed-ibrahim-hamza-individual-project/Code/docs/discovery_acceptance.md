# Automatic acceptance and Discovery XP

Wildlife Discovery can award XP immediately for strong localized results on uploads and live camera captures. The app shows those results as **Model accepted**. A reviewer can approve, correct or reject any observation in the pending queue. A model decision can be wrong, including for animals outside WildQuest’s 25 supported species. The photo source remains visible independently of the decision.

## Active rule

`discovery-model-acceptance-v1` checks finalized evidence from real-mode Discovery. Every condition must pass:

| Check | Requirement |
|---|---|
| Localization | Exactly one accepted animal detection, with no unresolved detector or classifier errors. MegaDetector confidence at least `0.85`. |
| Localized classification | Single-animal fusion, no frozen inference abstention, and calibrated fused confidence at least `0.9581167520016993`. |
| Corroboration | Full-image and crop Top-1 agree, the separate whole-image result names the same species, and its calibrated confidence is at least `0.9604942471653967`. |
| Original photo | The retained file matches the saved oriented pixels and has usable box geometry. The policy and capture belong to the original immutable submission. |

Minimums are inclusive. We use separate signals and compare them independently. Multi-animal photos, weak or disagreeing predictions, and photos without valid retained evidence stay in manual review when they produce localized observations. Gallery and whole-image-only results create zero journal observations and zero XP. Demo continues to exercise manual review in its separate journal.

These rules govern reward eligibility after inference. The inference detector threshold stays `0.20` and adaptive confidence acceptance stays `0.6085495976827207`. Preprocessing, routing, fusion, temperatures, the taxonomy and scientific evaluation stay as selected. [Frozen inference settings](../experiments/classifier_improvement/results/selected_policies.json)

## Development evidence

On `main` at `0dbf7025a67466c2b165a1b8ae55edbba11de50b`, the legacy observation service automatically verified events with classifier confidence at least `0.70`, then applied encounter and XP rules in the same transaction. Its `record` eligibility check used classifier confidence. The feature branch’s explicit-review implementation deliberately moved all V2 discoveries to the pending queue.

The two classifier floors reuse the previously fitted matched-coverage diagnostic cutoffs for adaptive and standalone classification. Standalone and the whole-image branch use the same ConvNeXt preprocessing and full-image temperature `0.85`. Single-animal fusion was the localized route with a directly comparable image-label proxy in the prior experiments. The full-image corroboration check also addressed a concrete failure. In the archived approved example, a Labrador had detector confidence `0.96520`, fused classifier confidence `0.97425`, and agreeing crop and full-image classes. Its whole-image confidence `0.93471` fell below the added floor. Multiple boxes in the mixed-species example stayed in review. Blank, forest and butterfly examples had no localized result eligible for automatic acceptance. [Independent classifier review](../experiments/classifier_improvement/results/experiment_summary.md)

The detector floor is an application rule selected using the archived Stage 4 live A10G responses for the 1,284-photo development partition. With the other gates fixed, a `0.20` to `0.95` score grid in `0.05` steps measured the number of eligible photos and their Top-1 agreement with the manifest’s photo label. Because an automatic reward is terminal, the product rule favors a conservative operating point. `0.85` had the most eligible development photos among thresholds with a descriptive 95% Wilson lower bound of at least 99% for photo-label agreement. `0.80` retained more photos and fell below that target. `0.90` had fewer examples and a lower bound below the target. The 1,216-photo comparison partition was also available during the audit and provides a descriptive cross-check. [Stage 4 validation run](stage4_readiness.md#fresh-validation-and-parity)

| Detector floor | Development agreement | Development Wilson lower bound | Comparison agreement |
|---|---:|---:|---:|
| `0.20` | 575/579 | 98.24% | 570/571 |
| `0.70` | 483/485 | 98.51% | 480/480 |
| `0.80` | 439/440 | 98.72% | 435/435 |
| `0.85` | 407/407 | 99.06% | 406/406 |
| `0.90` | 343/343 | 98.89% | 337/337 |

The chosen rule matched labels for 813/813 eligible validation photos. It covered 32.52% of all 2,500 photos and 40.27% of the 2,019 photos with localization, before the app’s retained-photo check. These results are an archived evidence replay. Read `adaptive.jsonl` from the Stage 4 run, join each `photo_id` to `validation_selection`, use `wildquest.evaluation.improvement.partition`, and apply the score, count, agreement and inference error checks above. The exact source JSONL digest is `a6e4a7773b2839d231c2936e158198c9e10f505ef12520a57d56bdde3e258e33`.

The frozen validation population contains known supported species with image-level labels. It lacks bounding-box annotations and a representative negative population. The measured agreement gives a species-label proxy for qualifying single-box input. It cannot establish detector precision, true localization accuracy, open-set error rates, or production accuracy. The Wilson calculation is descriptive and treats photos as independent even when some share an observation. The hand-picked unsupported and empty examples are qualitative checks. This audit uses development evidence. The separately authorized formal evaluation reports image-level recognition and inference acceptance, with reward eligibility defined by the policy above. [Formal V2 results](stage5b_final_report.md)

## Transactions, migration and corrections

The journal creates a pending row from the immutable animal request. Within the same SQLite write transaction, it consults the app’s persisted-evidence eligibility view, checks the retained photo, and commits the model decision, encounter link and eligible award together. A failing write rolls back all three. Retries use the original request, and the existing one-award constraints, encounter matching, first-discovery XP, UTC daily caps and other reward values govern both paths.

Journal schema v4 adds `automatic_policy` to record the model decision separately from human reviewer fields. For automatic decisions the decision time is `created_at`, since the row and decision commit together. App session schema v6 pins the policy for newly opened real Discovery submissions. Historical rows retain their decisions, provenance and XP. Pending submissions created before the upgrade remain manual, including when their unfinished inference is resumed. SQLite guards enforce the pending-to-terminal transition, the eligible evidence and the append-only ledger.

Model-accepted entries remain terminal in this release. Changing their effective species would leave an existing award tied to the former species. Later observations may also share that encounter ID, and first-discovery uniqueness and daily limits depend on the committed species and award times. Safe post-acceptance correction would need an auditable adjustment mechanism for the ledger, collection and affected encounter links within a single transaction. Human correction and rejection remain available for pending observations.

## Revised Issue #31 criteria

| Section | Original criterion | Implemented requirement for PR #37 |
|---|---|---|
| §3, Adaptive Inference Integration | “Ensure all predictions remain pending verification until explicitly approved.” | Localized discoveries may be accepted automatically by the separate evidence-based reward rule. Remaining localized predictions stay pending until explicit review. Whole-image suggestions remain journal-ineligible. |
| §5, Observation Verification and Gamification | “Prevent unverified or rejected observations from awarding XP.” “Award XP for eligible, verified wildlife discoveries.” | Award eligible XP after either recorded model acceptance or human approval. Pending and rejected records earn zero XP. Persist the decision source, the policy ID for model acceptance and the reviewer provenance for human decisions. |
| §10, Acceptance Criteria | “Verified wildlife discoveries award XP and unlock species correctly.” “Unverified, rejected and duplicate observations cannot incorrectly award XP.” | Model-accepted and human-approved localized discoveries unlock species and receive eligible XP once. Pending, rejected, duplicate and photo-level-only results earn zero additional XP. History, Collection and Profile must agree with the ledger. |

These changes remove routine review for the highest-evidence results while preserving the manual decision path for uncertainty. The criteria for manual approval, correction, rejection, immutable requests, reward values, deduplication and separate formal evaluation still apply. [Issue #31](https://github.com/ibrahimhamza01/WildQuest/issues/31)

## Verification

The complete suite passed 455 tests on clean CPU with one CUDA-only skip and all 456 on the NVIDIA A10G. It tests both input sources, each confidence gate, disagreement, multiple and empty detections, unavailable retention, historical migrations, immutable provenance, forbidden unqualified or post-acceptance updates, concurrency, rollback, retry, encounter deduplication and daily caps. Real-model AppTest on CPU and NVIDIA A10G used four approved validation photos and the approved Labrador example. Both input paths earned one eligible first-discovery award, exact-byte replay reused the original entry, multiple animals and the Labrador went to Review, and the journal kept 200 XP across a restart. AppTest supplied bytes to the camera widget.
