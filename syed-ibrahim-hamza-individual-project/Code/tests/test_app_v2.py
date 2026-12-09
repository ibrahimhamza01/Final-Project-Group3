"""Regression tests for the durable V2 application paths without external artifacts."""

import io
import json
import sqlite3
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from threading import Barrier, Event, Lock
from unittest.mock import Mock, patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.config import AppConfig
from app.automatic_acceptance import POLICY
from app.identification_sessions import process_v2, read_v2
from app.identification_store import IdentificationStore, SCHEMA as SESSION_V1
from app.inference_compatibility import STAGE_4_IMPLEMENTATION
from app.providers.inference import DetectorResource, V2InferenceProvider
from app.providers.observations import ObservationProvider, StorageError, photo_fingerprint, utc_now
from app.render import load_image
from app.species import SPECIES
from wildquest.detection import Detection
from wildquest.gamification import ObservationService
from wildquest.inference.adaptive import AdaptivePipeline, AdaptivePolicy, rank_probabilities
from wildquest.observations import ObservationError, RequestConflictError, ReviewDecision
from wildquest.observations.models import to_utc_text
from wildquest.observations.store import SCHEMA as JOURNAL_V1

SPECIES_NAMES = tuple(item.scientific_name for item in SPECIES)
DETECTIONS = [
    (12, Detection("animal", .9, (10, 10, 40, 40))),
    (30, Detection("animal", .8, (60, 10, 90, 40))),
]
INVALID_DETECTIONS = [(0, Detection("animal", .9, (40, 40, 10, 10))), (1, None)]


def scores(class_id, top=.94):
    probabilities = [(1 - top) / 24] * 25
    probabilities[class_id] = top
    return rank_probabilities(probabilities, SPECIES_NAMES)


class V2Sessions(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.config = AppConfig(data_dir=self.root)
        self.observations = self.journal()
        image = Image.new("RGB", (100, 60), "black")
        image.paste("red", (0, 0, 50, 60))
        image.paste("blue", (50, 0, 100, 60))
        source = io.BytesIO()
        image.save(source, format="PNG")
        self.data = source.getvalue()
        self.image = load_image(self.data)
        self.classifier = Mock()
        self.classifier.predict_probabilities.side_effect = self.prediction
        self.resource = Mock(return_value=(self.classifier, Lock()))
        self.detector = Mock()
        self.detector.detect.return_value = DETECTIONS[:1]
        self.detector_resource = Mock(return_value=self.detector)

    def journal(self, config=None, user="alex"):
        config = config or self.config
        return ObservationProvider(config.db_path, config.gamification_config, user,
                                   is_mock=config.is_mock)

    def prediction(self, pixels):
        if pixels.size == self.image.size:
            return scores(17, .82)
        return scores(17 if pixels.getpixel((0, 0))[0] else 0)

    def backend(self, provenance):
        return V2InferenceProvider(provenance, self.resource, self.detector_resource)

    def submit(self, activity="discovery", *, config=None, backend=None, **kwargs):
        return process_v2(config or self.config, self.observations, backend or self.backend, activity,
                          data=self.data, image=self.image, filename="photo.png", **kwargs)

    def assert_pending(self, count):
        self.assertEqual(self.observations.summary()["total_xp"], 0)
        self.assertEqual(self.observations.summary()["discovered_species"], 0)
        self.assertEqual([row["status"] for row in self.observations.history()],
                         ["NEEDS_REVIEW"] * count)

    def use_pre_source_schema(self, store, version):
        with store.connection(write=True) as db:
            db.execute("DROP VIEW observation_automatic_candidates")
            db.execute("CREATE VIEW observation_automatic_candidates AS "
                       "SELECT NULL AS request_id, NULL AS user_id, NULL AS policy WHERE 0")
            db.execute("DROP TRIGGER identification_automatic_policy_immutable")
            db.execute("ALTER TABLE identification_sessions DROP COLUMN automatic_policy")
            if version < 5:
                db.execute("DROP TRIGGER identification_discovery_source_immutable")
                db.execute("ALTER TABLE identification_sessions DROP COLUMN discovery_source")
            db.execute("UPDATE identification_schema SET version = ?", (version,))

    def test_gallery_has_no_detector_dependency_and_does_not_block_discovery(self):
        config = replace(self.config, detector_bundle=self.root / "missing")
        gallery = self.submit("gallery", config=config)
        self.detector_resource.assert_not_called()
        self.assertEqual(gallery["whole"]["source"], "full_image")
        self.assertIsNone(gallery["whole"]["detection"])
        self.assertEqual(gallery["animals"], [])
        self.assertNotIn("detector", gallery["provenance"])
        self.assertEqual(gallery["provenance"]["policy"]["confidence_threshold"], .7624612054683995)
        self.assertEqual(gallery["provenance"]["classifier"]["arch"], "convnext_small")
        self.assertEqual(gallery["provenance"]["classifier"]["resize_short_edge"], 439)
        self.assertEqual(len(gallery["provenance"]["classifier"]["checkpoint_sha256"]), 64)
        self.assert_pending(0)

        discovery = self.submit()
        self.assertNotEqual(discovery["submission_id"], gallery["submission_id"])
        self.assertEqual(discovery["provenance"]["policy"]["confidence_threshold"], .6085495976827207)
        self.assertEqual(discovery["provenance"]["detector"]["threshold"], .2)
        self.assertEqual(self.resource.call_args_list[0], self.resource.call_args_list[1])
        self.assertEqual(discovery["animals"][0]["evidence"]["source"], "fusion")
        self.assert_pending(1)

    def test_identical_bytes_keep_one_discovery_and_its_first_source_across_inputs(self):
        for original, alternate in (("upload", "camera"), ("camera", "upload")):
            with self.subTest(original=original):
                self.observations = self.journal(user=original)
                first = self.submit(discovery_source=original, keep_photo=True)
                first_animal, = first["animals"]
                observation_id = first_animal["outcome"]["observation_id"]
                self.assert_pending(1)
                self.observations.review(observation_id, ReviewDecision.APPROVE, self.config.photo_dir)

                no_inference = Mock(side_effect=AssertionError("duplicate must not run inference"))
                self.observations = self.journal(user=original)
                reopened = self.submit(discovery_source=alternate, backend=no_inference)
                no_inference.assert_not_called()
                self.assertEqual(reopened["submission_id"], first["submission_id"])
                self.assertEqual(reopened["discovery_source"], original)
                self.assertEqual(reopened["animals"][0]["request_id"], first_animal["request_id"])
                self.assertEqual(len(self.observations.history()), 1)
                self.assertEqual(self.observations.summary()["total_xp"], 100)
                store = IdentificationStore(self.observations)
                self.assertEqual(store.discovery_sources(original), {first_animal["request_id"]: original})
                with self.assertRaisesRegex(StorageError, "source is immutable"):
                    with store.connection(write=True) as db:
                        db.execute("UPDATE identification_sessions SET discovery_source = ? WHERE id = ?",
                                   (alternate, first["submission_id"]))

    def test_v4_unfinished_discovery_can_resume_with_unrecorded_source(self):
        self.classifier.predict_probabilities.side_effect = lambda _: scores(17, .999)
        self.detector.detect.side_effect = [RuntimeError("detector interrupted"), DETECTIONS[:1]]
        with (patch("app.identification_sessions.INFERENCE_IMPLEMENTATION", STAGE_4_IMPLEMENTATION),
              patch("app.providers.inference.INFERENCE_IMPLEMENTATION", STAGE_4_IMPLEMENTATION)):
            original = self.submit(keep_photo=True)
        self.assertEqual(original["retry_steps"], ["animal detection"])
        self.use_pre_source_schema(IdentificationStore(self.observations), 4)

        reopened = process_v2(self.config, self.journal(), self.backend, "discovery",
                              submission_id=original["submission_id"])
        self.assertIsNone(reopened["setup_error"])
        self.assertFalse(reopened["retry_steps"])
        self.assertIsNone(reopened["discovery_source"])
        self.assertEqual(reopened["provenance"], original["provenance"])
        self.assertEqual(reopened["whole"], original["whole"])
        self.assert_pending(1)

    def test_model_accepted_upload_and_camera_keep_origin_award_and_immutable_prediction(self):
        self.classifier.predict_probabilities.side_effect = lambda _: scores(17, .999)
        for source in ("upload", "camera"):
            with self.subTest(source=source):
                self.observations = self.journal(user=source)
                first = self.submit(keep_photo=True, discovery_source=source)
                saved, = first["animals"]
                outcome = saved["outcome"]
                self.assertEqual(first["discovery_source"], source)
                self.assertEqual((outcome["status"], outcome["automatic_policy"], outcome["xp_awarded"]),
                                 ("VERIFIED", POLICY, 100))
                row, = self.observations.history()
                self.assertEqual(row["verified_class_id"], row["class_id"])
                self.assertIsNone(row["reviewer_id"])
                self.assertIsNone(row["reviewed_at"])
                self.assertIsNone(row["review_decision"])
                with self.assertRaisesRegex(ObservationError, "already VERIFIED"):
                    self.observations.review(row["id"], ReviewDecision.CORRECT_AND_APPROVE,
                                             self.config.photo_dir, corrected_class_id=0, reason="Different species")
                repeated = self.submit(keep_photo=True, discovery_source=source)
                self.assertEqual(repeated["animals"][0]["request_id"], saved["request_id"])
                self.assertEqual(self.observations.history(), [row])
                self.assertEqual(self.observations.summary()["total_xp"], 100)
                self.assertEqual(self.observations.collection()["species"][17]["model_accepted"], 1)
                store = IdentificationStore(self.observations)
                for sql in ("UPDATE observations SET verified_class_id = 0 WHERE id = ?",
                            "UPDATE observations SET automatic_policy = NULL WHERE id = ?",
                            "UPDATE xp_awards SET points = 1 WHERE observation_id = ?"):
                    with self.assertRaises(StorageError):
                        with store.connection(write=True) as db:
                            db.execute(sql, (row["id"],))

    def test_model_acceptance_requires_strong_agreeing_single_animal_and_original_photo(self):
        strong, weak = scores(17, .999), scores(17, .85)
        weak_detection = [(12, Detection("animal", .849, (10, 10, 40, 40)))]
        cases = (
            ("weak-detector", weak_detection, [strong, strong], True, 1),
            ("weak-fusion", DETECTIONS[:1], [strong, scores(17, .62)], True, 1),
            ("weak-whole", DETECTIONS[:1], [weak, strong], True, 1),
            ("disagreement", DETECTIONS[:1], [strong, scores(0, .999)], True, 1),
            ("multi", DETECTIONS, [strong, strong, strong], True, 2),
            ("no-animal", [], [strong], True, 0),
            ("no-retention", DETECTIONS[:1], [strong, strong], False, 1),
            ("partial-plan", [*DETECTIONS[:1], *INVALID_DETECTIONS], [strong, strong], True, 1),
        )
        for user, detections, predictions, keep, count in cases:
            with self.subTest(case=user):
                self.observations = self.journal(user=user)
                self.detector.detect.return_value = detections
                self.classifier.predict_probabilities.side_effect = predictions
                self.submit(keep_photo=keep)
                self.assert_pending(count)

    def test_model_acceptance_without_valid_retained_photograph_stays_pending(self):
        self.classifier.predict_probabilities.side_effect = lambda _: scores(17, .999)
        with patch("app.identification_sessions.save_photo", return_value=f"{'e' * 64}.png"):
            entry = self.submit(keep_photo=True)
        self.assertTrue(entry["image_ref"])
        self.assert_pending(1)

    def test_automatic_award_failure_rolls_back_observation_and_can_retry(self):
        self.classifier.predict_probabilities.side_effect = lambda _: scores(17, .999)
        with patch("wildquest.observations.store.ObservationStore.insert_award",
                   side_effect=sqlite3.OperationalError("write interrupted")):
            failed = self.submit(keep_photo=True)
        self.assert_pending(0)
        self.assertIn("saving the submission", failed["retry_steps"])
        recovered = self.submit(keep_photo=True)
        self.assertEqual(recovered["animals"][0]["outcome"]["xp_awarded"], 100)
        self.assertEqual(self.observations.summary()["total_xp"], 100)
        self.assertEqual(len(self.observations.history()), 1)

    def test_concurrent_automatic_submissions_publish_one_award(self):
        self.classifier.predict_probabilities.side_effect = lambda _: scores(17, .999)
        ready = Barrier(2, timeout=5)

        def submit(source):
            ready.wait()
            return self.submit(keep_photo=True, discovery_source=source)

        with ThreadPoolExecutor(2) as workers:
            results = list(workers.map(submit, ("upload", "camera")))
        self.assertEqual(results[0]["submission_id"], results[1]["submission_id"])
        self.assertEqual(results[0]["discovery_source"], results[1]["discovery_source"])
        self.assertEqual(len(self.observations.history()), 1)
        self.assertEqual(self.observations.summary()["total_xp"], 100)

    def test_database_rejects_automatic_transition_without_eligible_evidence(self):
        result = self.submit(keep_photo=True)
        oid = result["animals"][0]["outcome"]["observation_id"]
        store = IdentificationStore(self.observations)
        with self.assertRaisesRegex(StorageError, "terminal review or model acceptance"):
            with store.connection(write=True) as db:
                db.execute("""UPDATE observations SET status = 'VERIFIED', verified_class_id = class_id,
                              encounter_id = id, review_outcome = 'FIRST_DISCOVERY', automatic_policy = ?
                              WHERE id = ?""", (POLICY, oid))
        self.assert_pending(1)

    def test_automatic_rewards_share_encounter_and_utc_daily_limits(self):
        self.classifier.predict_probabilities.side_effect = lambda _: scores(17, .999)
        start = utc_now() - timedelta(days=10)
        source = self.data
        expected = ["FIRST_DISCOVERY", "SAME_ENCOUNTER", "NEW_ENCOUNTER", "NEW_ENCOUNTER",
                    "NEW_ENCOUNTER", "DAILY_LIMIT_REACHED"]
        for index, (hours, outcome) in enumerate(zip((0, 1, 12, 24, 36, 48), expected, strict=True)):
            self.data = source + bytes([index])
            with patch("app.identification_sessions.capture_time", return_value=start + timedelta(hours=hours)):
                entry = self.submit(keep_photo=True)
            actual = entry["animals"][0]["outcome"]
            self.assertEqual(actual["outcome"], outcome)
            self.assertEqual(actual["automatic_policy"], POLICY)
        self.assertEqual(self.observations.summary()["total_xp"], 130)
        self.assertEqual(self.observations.collection()["species"][17]["encounters"], 5)

    def test_exact_cli_math_and_persisted_coordinates_for_all_routes(self):
        for count in range(3):
            with self.subTest(count=count):
                self.observations = self.journal(user=f"route-{count}")
                detections = DETECTIONS[:count]
                self.detector.detect.return_value = detections
                entry = self.submit()
                detector = Mock()
                detector.detect_indexed.return_value = detections
                classifier = Mock()
                classifier.predict_probabilities.side_effect = self.prediction
                cli = AdaptivePipeline(classifier, SPECIES_NAMES, detector,
                                       AdaptivePolicy(**entry["provenance"]["policy"]))
                reference = cli.predict(self.image).to_dict()
                local = [row["evidence"] for row in entry["animals"]]
                self.assertEqual(local, json.loads(json.dumps(reference["localized"])))
                self.assertEqual(entry["whole"], json.loads(json.dumps(reference["whole_image"])))
                session, animals = IdentificationStore(self.observations).snapshot(entry["submission_id"])
                self.assertEqual(session["accepted_detections"], count)
                for row, planned in zip(animals, detections):
                    self.assertEqual(row["detector_index"], planned[0])
                    self.assertEqual(json.loads(row["box"]), list(planned[1].box))
                    self.assertEqual(len(json.loads(row["crop_raw"])), 25)
                    self.assertTrue(json.loads(row["event"])["requires_verification"])
                self.assert_pending(count)

    def test_detector_failure_retains_whole_image_and_retries_with_the_same_policy(self):
        self.detector.detect.side_effect = [FileNotFoundError("missing detector"), DETECTIONS[:1]]
        first = self.submit()
        self.assertTrue(first["whole"])
        self.assertIn("missing detector", first["warnings"][0])
        self.assert_pending(0)
        no_backend = Mock(side_effect=AssertionError("different device cannot run"))
        changed = self.submit(config=replace(self.config, detector_device="cuda:0"), backend=no_backend)
        self.assertIn("original model", changed["setup_error"])
        no_backend.assert_not_called()
        self.assertEqual(changed["whole"], first["whole"])

        recovered = self.submit()
        self.assertEqual(recovered["whole"], first["whole"])
        self.assertEqual(recovered["submission_id"], first["submission_id"])
        self.assertEqual(self.classifier.predict_probabilities.call_count, 2)  # full, then one crop
        self.assert_pending(1)

    def test_entirely_invalid_plan_can_retry_with_one_or_zero_detections(self):
        for count in (1, 0):
            with self.subTest(count=count):
                self.observations = self.journal(user=f"retry-{count}")
                self.detector.detect.side_effect = [INVALID_DETECTIONS, DETECTIONS[:count]]
                first = self.submit()
                store = IdentificationStore(self.observations)
                submission_id = first["submission_id"]
                session, animals = store.snapshot(submission_id)
                self.assertEqual(session["state"], "detector_failed")
                self.assertIsNone(session["accepted_detections"])
                self.assertFalse(animals)
                self.assertEqual(len(first["warnings"]), 2)
                self.assertEqual(first["retry_steps"], ["animal detection"])
                self.assert_pending(0)

                recovered = self.submit()
                self.assertEqual(recovered["submission_id"], submission_id)
                self.assertEqual(recovered["whole"], first["whole"])
                self.assertIsNone(recovered["save_error"])
                self.assertFalse(recovered["retry_steps"])
                self.assertEqual(len(recovered["animals"]), count)
                if count:
                    self.assertEqual(recovered["animals"][0]["evidence"]["source"], "fusion")
                self.assertEqual(store.snapshot(submission_id)[0]["accepted_detections"], count)
                with self.assertRaisesRegex(StorageError, "immutable"):
                    with store.connection(write=True) as db:
                        db.execute("UPDATE identification_sessions SET accepted_detections = 2 WHERE id = ?",
                                   (submission_id,))
                self.assert_pending(count)

    def test_concurrent_invalid_and_successful_plans_preserve_the_success(self):
        for failed_first in (True, False):
            with self.subTest(failed_first=failed_first):
                self.observations = self.journal(user=f"race-{failed_first}")
                starting = Barrier(2, timeout=5)
                first_saved = Event()
                original_save = IdentificationStore.save_plan

                def save_plan(store, submission_id, detections, errors, provenance, **kwargs):
                    first = bool(errors) == failed_first
                    if not first:
                        self.assertTrue(first_saved.wait(5))
                    original_save(store, submission_id, detections, errors, provenance, **kwargs)
                    if first:
                        first_saved.set()

                def submit_attempt(detections):
                    def detect(_settings, _image):
                        starting.wait()
                        return detections

                    def backend(provenance):
                        detector = Mock()
                        detector.detect.side_effect = detect
                        return V2InferenceProvider(provenance, self.resource, lambda: detector)

                    return self.submit(backend=backend)

                with patch.object(IdentificationStore, "save_plan", save_plan), ThreadPoolExecutor(2) as workers:
                    invalid, valid = workers.map(submit_attempt, (INVALID_DETECTIONS, DETECTIONS[:1]))
                self.assertEqual(invalid["submission_id"], valid["submission_id"])
                self.assertIsNone(invalid["save_error"])
                self.assertIsNone(valid["save_error"])
                store = IdentificationStore(self.observations)
                session, animals = store.snapshot(valid["submission_id"])
                self.assertEqual(session["accepted_detections"], 1)
                self.assertEqual(json.loads(session["detection_errors"]), [])
                self.assertEqual([a["detector_index"] for a in animals], [12])
                self.assert_pending(1)

    def test_v3_migration_repairs_only_uncommitted_detection_counts(self):
        self.detector.detect.side_effect = [INVALID_DETECTIONS, [], DETECTIONS[:1]]
        failed = self.submit(keep_photo=True)
        self.observations = self.journal(user="empty")
        empty = self.submit()
        self.observations = self.journal(user="committed")
        committed = self.submit()
        store = IdentificationStore(self.observations)
        before, _ = store.snapshot(failed["submission_id"])
        successful_plans = [store.snapshot(result["submission_id"]) for result in (empty, committed)]
        self.use_pre_source_schema(store, 3)
        with store.connection(write=True) as db:
            db.execute("UPDATE identification_sessions SET accepted_detections = 2 WHERE id = ?",
                       (failed["submission_id"],))

        self.observations = self.journal()
        store = IdentificationStore(self.observations)
        after, _ = store.snapshot(failed["submission_id"])
        self.assertEqual(dict(after), {**dict(before), "accepted_detections": None, "automatic_policy": None})
        for result, (old_session, old_animals) in zip((empty, committed), successful_plans, strict=True):
            new_session, new_animals = store.snapshot(result["submission_id"])
            self.assertEqual(dict(new_session), {**dict(old_session), "automatic_policy": None})
            self.assertEqual(new_animals, old_animals)
        with self.assertRaisesRegex(StorageError, "immutable"):
            with store.connection(write=True) as db:
                db.execute("UPDATE identification_sessions SET accepted_detections = NULL WHERE id = ?",
                           (committed["submission_id"],))
        self.detector.detect.side_effect = None
        self.detector.detect.return_value = []
        recovered = process_v2(self.config, self.observations, self.backend, "discovery",
                               submission_id=failed["submission_id"])
        self.assertFalse(recovered["retry_steps"])
        self.assertEqual(store.snapshot(failed["submission_id"])[0]["accepted_detections"], 0)

    def test_single_crop_is_provisional_until_whole_image_recovers(self):
        self.classifier.predict_probabilities.side_effect = [RuntimeError("full failed"), scores(17), scores(0)]
        first = self.submit(keep_photo=True)
        animal, = first["animals"]
        self.assertTrue(animal["provisional"])
        self.assertEqual(animal["evidence"]["source"], "crop")
        self.assert_pending(0)

        reopened = self.journal()
        second = process_v2(self.config, reopened, self.backend, "discovery",
                            submission_id=first["submission_id"])
        recovered, = second["animals"]
        self.assertFalse(recovered["provisional"])
        self.assertEqual(recovered["animal_id"], animal["animal_id"])
        self.assertEqual(recovered["request_id"], animal["request_id"])
        self.assertEqual(recovered["evidence"]["source"], "fusion")
        self.assertTrue(recovered["evidence"]["disagreement"])
        self.detector.detect.assert_called_once()
        self.assertEqual(self.classifier.predict_probabilities.call_count, 3)
        self.assert_pending(1)

    def test_multi_crop_failure_retries_only_failed_animal_with_original_ids(self):
        self.detector.detect.return_value = DETECTIONS
        self.classifier.predict_probabilities.side_effect = [scores(2), RuntimeError("crop failed"),
                                                            scores(0), scores(17)]
        first = self.submit()
        failed, successful = first["animals"]
        self.assertIsNone(failed["evidence"])
        self.assertEqual(successful["evidence"]["source"], "crop")
        self.assert_pending(1)

        mismatch = self.submit(config=replace(self.config, classifier_device="cuda:0"))
        self.assertIn("original model", mismatch["setup_error"])
        self.assertEqual(mismatch["animals"][1]["evidence"], successful["evidence"])

        second = self.submit()
        self.assertEqual([a["animal_id"] for a in first["animals"]],
                         [a["animal_id"] for a in second["animals"]])
        self.assertEqual(successful["outcome"]["observation_id"],
                         second["animals"][1]["outcome"]["observation_id"])
        self.assertEqual(second["animals"][1]["evidence"], successful["evidence"])
        self.detector.detect.assert_called_once()
        self.assertEqual(self.classifier.predict_probabilities.call_count, 4)
        self.assert_pending(2)

    def test_abstention_and_missing_artifacts_remain_distinct(self):
        self.classifier.predict_probabilities.side_effect = [scores(17, .2)]
        gallery = self.submit("gallery")
        self.assertEqual(gallery["whole"]["identification_status"], "abstained")
        self.assertIn("low_confidence", gallery["whole"]["review_reasons"])
        self.assert_pending(0)

        self.resource.side_effect = FileNotFoundError("checkpoint missing")
        discovery = self.submit()
        self.assertIsNone(discovery["whole"])
        self.assertTrue(discovery["animals"])
        self.assertIsNone(discovery["animals"][0]["evidence"])
        self.assertIn("checkpoint missing", " ".join(discovery["warnings"]))
        self.assert_pending(0)

    def test_post_commit_interruption_recovers_immutable_event_without_loading_models(self):
        with patch.object(IdentificationStore, "mark_recorded", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.submit()
        self.assert_pending(1)
        row, = IdentificationStore(self.observations).recent("alex", "discovery")
        store = IdentificationStore(self.observations)
        before = store.snapshot(row["id"])[1][0]
        self.assertIsNone(before["observation_id"])
        unavailable = Mock(side_effect=AssertionError("no inference needed for journal recovery"))
        renewed = process_v2(self.config, self.journal(), unavailable, "discovery",
                             submission_id=row["id"])
        unavailable.assert_not_called()
        self.assertEqual(renewed["animals"][0]["outcome"]["outcome"], "PENDING_REVIEW")
        after = store.snapshot(row["id"])[1][0]
        self.assertEqual(after["event"], before["event"])
        self.assertEqual(after["localized_evidence"], before["localized_evidence"])
        self.assert_pending(1)

    def test_restart_after_crop_commit_can_finalize_without_retained_pixels(self):
        with patch.object(IdentificationStore, "save_classification", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.submit()
        self.assert_pending(0)
        row, = IdentificationStore(self.observations).recent("alex", "discovery")
        before = read_v2(self.journal(), "discovery", row["id"])
        self.assertEqual(before["retry_steps"], ["saving the submission"])
        no_inference = Mock(side_effect=AssertionError("raw inference is already persisted"))
        renewed = process_v2(self.config, self.journal(), no_inference, "discovery",
                             submission_id=row["id"])
        self.assertEqual(renewed["animals"][0]["evidence"]["source"], "fusion")
        self.assertEqual(renewed["retry_steps"], [])
        no_inference.assert_not_called()
        self.assert_pending(1)

    def test_implementation_upgrade_cannot_finalize_old_raw_evidence(self):
        with patch.object(IdentificationStore, "save_classification", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.submit(keep_photo=True)
        store = IdentificationStore(self.observations)
        row, = store.recent("alex", "discovery")
        session, animals = store.snapshot(row["id"])
        with patch("app.identification_sessions.INFERENCE_IMPLEMENTATION", "new implementation"):
            no_inference = Mock(side_effect=AssertionError("must not mix runtime implementations"))
            restored = process_v2(self.config, self.journal(), no_inference, "discovery",
                                  submission_id=row["id"])
        no_inference.assert_not_called()
        self.assertIn("original implementation", restored["setup_error"])
        self.assertIsNotNone(restored["whole"])
        self.assertIsNone(restored["animals"][0]["evidence"])
        self.assertEqual(store.snapshot(row["id"])[1][0]["crop_raw"], animals[0]["crop_raw"])
        self.assertIn("implementation_sha256", json.loads(session["provenance"]))
        self.assert_pending(0)

    def test_review_before_link_recovery_preserves_scoped_evidence_and_request(self):
        with patch.object(IdentificationStore, "mark_recorded", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.submit(keep_photo=True, latitude=38.9, longitude=-77.0)
        store = IdentificationStore(self.observations)
        row, = store.recent("alex", "discovery")
        session, (animal,) = store.snapshot(row["id"])
        self.assertIsNone(animal["observation_id"])
        observation, = self.observations.history()
        self.observations.review(observation["id"], ReviewDecision.CORRECT_AND_APPROVE,
                                 self.config.photo_dir, corrected_class_id=0, reason="Bill and plumage")
        before_link = read_v2(self.journal(), "discovery", row["id"])
        self.assertEqual(before_link["animals"][0]["outcome"]["verified_class_id"], 0)
        self.assertEqual(before_link["animals"][0]["outcome"]["xp_awarded"], 100)
        event = json.loads(animal["event"])
        replay = self.observations.record_event(event)
        self.assertEqual((replay["xp_awarded"], replay["verified_class_id"]), (0, 0))
        no_inference = Mock(side_effect=AssertionError("already processed"))
        restored = process_v2(self.config, self.journal(), no_inference, "discovery",
                              submission_id=row["id"])
        no_inference.assert_not_called()
        restored_animal = restored["animals"][0]
        self.assertEqual(restored_animal["evidence"], json.loads(animal["localized_evidence"]))
        self.assertEqual(restored_animal["outcome"]["class_id"], event["class_id"])
        self.assertEqual(restored_animal["outcome"]["verified_class_id"], 0)
        self.assertEqual(restored_animal["outcome"]["xp_awarded"], 100)
        after_session, (after_animal,) = store.snapshot(row["id"])
        self.assertEqual(after_session["provenance"], session["provenance"])
        for key in ("id", "box", "crop_box", "event", "predictions", "localized_evidence"):
            self.assertEqual(after_animal[key], animal[key])
        with closing(sqlite3.connect(self.config.db_path)) as db:
            for mutation in (
                "UPDATE identification_animals SET event = NULL",
                "UPDATE identification_animals SET localized_evidence = NULL",
                "UPDATE identification_sessions SET provenance = '{}'",
                "UPDATE observations SET class_id = 0",
                "UPDATE observations SET verified_class_id = 17",
                "UPDATE xp_awards SET class_id = 17",
            ):
                with self.subTest(mutation=mutation), self.assertRaises(sqlite3.IntegrityError):
                    db.execute(mutation)
        self.assertEqual(self.observations.summary()["total_xp"], 100)

    def test_mismatched_retained_photo_cannot_be_approved(self):
        entry = self.submit(keep_photo=True)
        observation = entry["animals"][0]["outcome"]
        Image.new("RGB", self.image.size, "green").save(self.config.photo_dir / entry["image_ref"])
        with self.assertRaisesRegex(ObservationError, "differs from the original"):
            self.observations.review(observation["observation_id"], ReviewDecision.APPROVE,
                                     self.config.photo_dir)
        self.assert_pending(1)

    def test_concurrent_workers_use_one_canonical_plan_and_one_observation_per_animal(self):
        barrier = Barrier(2)
        def detect(*_):
            barrier.wait(timeout=5)
            return DETECTIONS
        self.detector.detect.side_effect = detect
        with ThreadPoolExecutor(2) as workers:
            first, second = list(workers.map(lambda _: self.submit(), range(2)))
        self.assertEqual(first["submission_id"], second["submission_id"])
        for a, b in zip(first["animals"], second["animals"]):
            self.assertEqual((a["animal_id"], a["request_id"]), (b["animal_id"], b["request_id"]))
        self.assert_pending(2)

    def test_completed_result_survives_changed_model_and_mock_isolation(self):
        original = self.submit()
        no_inference = Mock(side_effect=AssertionError("completed evidence must be reused"))
        loaded = self.submit(config=replace(self.config, classifier_device="cuda:0"), backend=no_inference)
        self.assertIsNone(loaded["setup_error"])
        self.assertEqual(loaded["provenance"], original["provenance"])
        self.assertEqual(loaded["whole"], original["whole"])
        no_inference.assert_not_called()

        demo = replace(self.config, mode="mock")
        demo_observations = self.journal(demo)
        with self.assertRaises(ValueError):
            read_v2(demo_observations, "discovery", original["submission_id"])
        entry = process_v2(demo, demo_observations, self.backend, "discovery",
                           data=self.data, image=self.image, scenario="single")
        self.assertNotEqual(original["submission_id"], entry["submission_id"])
        self.assertEqual(entry["provenance"]["provider"], "v2-demo")
        self.assert_pending(1)

    def test_service_and_database_require_pending_and_scoped_evidence(self):
        self.submit(keep_photo=True)
        service = ObservationService(self.config.db_path)
        self.addCleanup(service.close)
        observation, = service.history("alex")
        event = ObservationService(self.root / "standalone.db")
        self.addCleanup(event.close)
        from wildquest.observations.models import ObservationEvent, Status, XPOutcome

        payload = observation.to_dict() | {"request_id": "app-discovery:missing-plan"}
        candidate = ObservationEvent.from_dict(payload, 25)
        with self.assertRaises(ObservationError):
            event.record(replace(candidate, requires_verification=False))
        with self.assertRaises(sqlite3.IntegrityError):
            event.store.insert_observation(candidate, Status.VERIFIED, utc_now())
        with self.assertRaises(sqlite3.IntegrityError):
            service.record(candidate)  # This app database requires the immutable animal event.
        with self.assertRaises(sqlite3.IntegrityError):
            service.store.insert_award(observation, XPOutcome.FIRST_DISCOVERY, 100, utc_now())
        with closing(sqlite3.connect(self.config.db_path)) as db:
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("UPDATE observations SET status = 'VERIFIED' WHERE id = ?", (observation.id,))
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("UPDATE observations SET requires_verification = 0 WHERE id = ?", (observation.id,))
        with self.assertRaises(ObservationError):
            event.record(payload | {"requires_verification": "false"})
        with self.assertRaises(RequestConflictError):
            service.record(observation.to_dict() | {"confidence": .41})
        self.assert_pending(1)
        with self.assertRaisesRegex(ObservationError, "original animal photo"):
            service.review(observation.id, ReviewDecision.APPROVE, reviewer_id="alex")
        with self.assertRaisesRegex(ObservationError, "could not be verified"):
            service.review(observation.id, ReviewDecision.APPROVE, reviewer_id="alex",
                           check_evidence=lambda _: False)

        def approve():
            return self.observations.review(observation.id, ReviewDecision.APPROVE, self.config.photo_dir)

        self.assertEqual(approve().xp_awarded, 100)
        self.assertEqual(approve().xp_awarded, 0)

    def test_v1_migration_preserves_existing_observations_xp_and_sessions(self):
        fingerprint = photo_fingerprint(self.data)
        moment = to_utc_text(utc_now())
        with closing(sqlite3.connect(self.config.db_path)) as db, db:
            db.executescript(JOURNAL_V1 + SESSION_V1 + "PRAGMA user_version=1;")
            db.execute("INSERT INTO identification_schema VALUES (1, 1, 'real')")
            db.execute("""INSERT INTO observations
                          (id, request_id, user_id, class_id, confidence, observed_at, status, created_at)
                          VALUES (1, 'historical-event', 'alex', 17, .94, ?, 'VERIFIED', ?)""",
                       (moment, moment))
            db.execute("""INSERT INTO xp_awards(observation_id,user_id,class_id,reason,points,awarded_at)
                          VALUES (1, 'alex', 17, 'FIRST_DISCOVERY', 100, ?)""", (moment,))
            db.execute("""INSERT INTO identification_sessions
                       (id,user_id,fingerprint,scope,width,height,observed_at,time_source,keep_photo,
                        provenance,state,created_at,updated_at)
                       VALUES ('prior','alex',?,'real',100,60,?,'upload',0,'{}','processing',?,?)""",
                       (fingerprint, moment, moment, moment))
            db.execute("""INSERT INTO identification_animals
                          (id, submission_id, detector_index, box, detector_confidence,
                           predictions, request_id, event)
                          VALUES ('old-animal', 'prior', 0, '[10,10,40,40]', .9, ?, 'historical-event', ?)""",
                       (json.dumps([{"class_id": 17, "confidence": .94}]),
                        json.dumps({"request_id": "historical-event", "user_id": "alex",
                                    "class_id": 17, "confidence": .94, "observed_at": moment})))
        with ThreadPoolExecutor(2) as workers:
            list(workers.map(lambda _: IdentificationStore(self.journal()), range(2)))
        old = self.submit()
        self.assertTrue(old["legacy_session"])
        self.assertEqual(old["submission_id"], "prior")
        self.assertEqual(old["outcomes"][0]["observation_id"], 1)
        self.assertEqual(self.observations.summary()["total_xp"], 100)
        self.assertTrue(self.observations.collection()["species"][17]["discovered"])
        self.assertFalse(self.observations.history()[0]["requires_verification"])
        with self.assertRaisesRegex(ValueError, "does not belong"):
            process_v2(self.config, self.journal(user="other"), self.backend, "discovery",
                       submission_id="prior", data=self.data, image=self.image)
        self.detector_resource.assert_not_called()
        with closing(sqlite3.connect(self.config.db_path)) as db:
            self.assertEqual(db.execute("PRAGMA user_version").fetchone(), (4,))
            self.assertEqual(db.execute("SELECT version FROM identification_schema").fetchone(), (6,))
            self.assertFalse(db.execute("PRAGMA foreign_key_check").fetchall())


class ResourceTests(unittest.TestCase):
    def test_process_detector_initializes_once_and_refuses_reconfiguration(self):
        resource = DetectorResource()
        detector = Mock()
        detector.detect_indexed.return_value = []
        settings = {"device": "cpu", "bundle": "/bundle", "kind": "megadetector"}
        with patch("wildquest.inference.v2.load_v2_detector", return_value=detector) as load:
            with ThreadPoolExecutor(4) as workers:
                list(workers.map(lambda _: resource.detect(settings, None), range(4)))
            load.assert_called_once_with({"bundle": "/bundle", "kind": "megadetector"}, "cpu")
            self.assertEqual(detector.detect_indexed.call_count, 4)
            with self.assertRaisesRegex(RuntimeError, "Restart Streamlit"):
                resource.detect({**settings, "device": "cuda:0"}, None)


if __name__ == "__main__":
    unittest.main()
