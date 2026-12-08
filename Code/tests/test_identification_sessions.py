"""Durable photo retries using the real app, inference and journal code with fake models."""

import io
import json
import sqlite3
import tempfile
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Barrier
from unittest.mock import Mock, patch

from PIL import Image

from app.config import AppConfig, REPO_ROOT
from app.contracts import associate_outcomes
from app.identification_sessions import run_identification
from app.identification_store import IdentificationStore
from app.mock_data import MockInferenceProvider
from app.providers.inference import RealInferenceProvider
from app.providers.observations import ObservationProvider, StorageError, photo_fingerprint, request_id
from app.render import load_image
from app.species import SPECIES
from wildquest.detection import Detection
from wildquest.gamification import ObservationService
from wildquest.inference import ClassificationResult, InferencePipeline, SpeciesPrediction
from wildquest.observations import ObservationEvent, RequestConflictError

NOW = datetime(2025, 11, 25, 12, tzinfo=timezone.utc)
RULES = REPO_ROOT / "Code/configs/gamification.json"


def fake_photo():
    """Each 8x16 crop has its slot encoded in an original pixel."""
    image = Image.new("RGB", (24, 16))
    for slot in range(3):
        image.paste((slot, 100, 30), (8 * slot, 0, 8 * (slot + 1), 16))
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


class FakeDetector:
    def __init__(self, slots=(0, 1), *, reverse_on_retry=False, failure=None, barrier=None):
        self.slots = slots
        self.reverse_on_retry = reverse_on_retry
        self.failure = failure
        self.barrier = barrier
        self.calls = 0

    def detect(self, image):
        self.calls += 1
        if self.failure:
            raise self.failure
        if self.barrier is not None:
            self.barrier.wait(timeout=10)
        slots = self.slots
        if self.reverse_on_retry and self.calls > 1:
            slots = tuple(reversed(slots))
        return [Detection("animal", 0.9, (slot * 8, 0, (slot + 1) * 8, 16)) for slot in slots]


class FakeClassifier:
    def __init__(self, species=(0, 17, 2), failures=(), barrier=None):
        self.species = species
        self.failures = set(failures)
        self.barrier = barrier
        self.calls = Counter()

    def predict(self, crop):
        slot = crop.getpixel((0, 0))[0]
        self.calls[slot] += 1
        if self.barrier is not None:
            self.barrier.wait(timeout=10)
        if slot in self.failures:
            self.failures.remove(slot)
            raise RuntimeError(f"{SPECIES[self.species[slot]].common_name} failed")
        class_id = self.species[slot]
        alternatives = [item for item in range(25) if item != class_id][:2]
        top = tuple(SpeciesPrediction(item, SPECIES[item].scientific_name, score)
                    for item, score in zip((class_id, *alternatives), (0.95, 0.03, 0.02)))
        return ClassificationResult(top[0], top)


def fake_provider(detector, classifier):
    return RealInferenceProvider(InferencePipeline(detector, classifier))


class HistoricalFixtureJournal(ObservationProvider):
    """Generate historical records through the standalone service for legacy regression cases."""

    def record_event(self, event):
        event = ObservationEvent.from_dict(event, len(SPECIES))
        with self._service() as service:
            result = service.record(event)
            canonical = service.store.get_by_request_id(event.request_id)
            self._check_event(event, result.observation, canonical.id if canonical else None)
            return self._outcome(result.observation, result.outcome.value, result.xp_awarded,
                                 result.new_species, result.total_xp)


class TestIdentificationSessions(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.db = self.root / "wildquest.db"
        self.observations = self.journal()
        self.data = fake_photo()

    def journal(self, path=None, *, user="alex", is_mock=False):
        return HistoricalFixtureJournal(path or self.db, RULES, user, is_mock=is_mock)

    def process(self, factory, observations=None, *, data=None, **kwargs):
        data = self.data if data is None else data
        return run_identification(factory, observations or self.observations, data, load_image(data),
                                  "animals.png", **kwargs)

    def snapshot(self, entry, observations=None):
        return IdentificationStore(observations or self.observations).snapshot(entry["submission_id"])

    def summary(self, observations, species, xp):
        summary = self.observations.summary()
        self.assertEqual((summary["observations"], summary["discovered_species"], summary["total_xp"]),
                         (observations, species, xp))

    def test_reordered_mallard_raccoon_retry(self):
        detector = FakeDetector(reverse_on_retry=True)
        classifier = FakeClassifier(failures=(0,))
        infer = fake_provider(detector, classifier)
        first = self.process(infer)
        self.assertEqual([animal.best.class_id for animal in first["result"].animals], [17])
        saved_raccoon = first["outcomes"][0]
        self.assertEqual((saved_raccoon["outcome"], saved_raccoon["xp_awarded"]),
                         ("FIRST_DISCOVERY", 100))
        self.summary(1, 1, 100)
        _, planned = self.snapshot(first)
        self.assertEqual([json.loads(a["box"]) for a in planned], [[0, 0, 8, 16], [8, 0, 16, 16]])
        self.assertIsNone(planned[0]["predictions"])
        self.assertEqual(json.loads(planned[0]["classification_error"])["stage"], "classifier")

        retry = self.process(lambda: infer)
        self.assertIsNone(retry["result"].message)
        self.assertEqual(detector.calls, 1)
        self.assertEqual(classifier.calls, {0: 2, 1: 1})
        self.assertEqual([a.animal_id for a in retry["result"].animals], [a["id"] for a in planned])
        self.assertEqual(sorted(r["class_id"] for r in self.observations.history()), [0, 17])
        outcomes = associate_outcomes(retry["result"], retry["outcomes"])
        self.assertEqual(outcomes[planned[0]["id"]]["outcome"], "FIRST_DISCOVERY")
        self.assertEqual(outcomes[planned[1]["id"]]["observation_id"], saved_raccoon["observation_id"])
        self.assertEqual(outcomes[planned[1]["id"]]["xp_awarded"], 0)
        self.summary(2, 2, 200)

    def test_first_last_middle_multiple_and_all_failure_positions(self):
        for failures in ((0,), (2,), (1,), (0, 2), (0, 1, 2)):
            with self.subTest(failures=failures):
                observations = self.journal(self.root / ("slots" + "".join(map(str, failures)) + ".db"))
                detector = FakeDetector(slots=(0, 1, 2), reverse_on_retry=True)
                classifier = FakeClassifier(failures=failures)
                factory = lambda: fake_provider(detector, classifier)
                first = self.process(factory, observations)
                _, initial_plan = self.snapshot(first, observations)
                self.assertEqual(len(initial_plan), 3)
                self.assertEqual(len(first["outcomes"]), 3 - len(failures))
                self.assertEqual(first["result"].status, "error" if len(failures) == 3 else "ok")
                retry = self.process(factory, observations)
                _, completed = self.snapshot(retry, observations)
                self.assertEqual([row["id"] for row in completed], [row["id"] for row in initial_plan])
                for slot, initial in enumerate(initial_plan):
                    self.assertEqual(classifier.calls[slot], 2 if slot in failures else 1)
                    if slot not in failures:
                        self.assertEqual(completed[slot]["observation_id"], initial["observation_id"])
                        self.assertEqual(completed[slot]["event"], initial["event"])
                self.assertEqual(detector.calls, 1)
                self.assertFalse(retry["retry_steps"])
                self.assertEqual(observations.summary()["total_xp"], 300)

    def test_same_species_detections_keep_two_distinct_encounter_observations(self):
        detector = FakeDetector()
        classifier = FakeClassifier(species=(17, 17))
        first = self.process(lambda: fake_provider(detector, classifier))
        self.assertEqual(len({a.animal_id for a in first["result"].animals}), 2)
        self.assertEqual([o["outcome"] for o in first["outcomes"]], ["FIRST_DISCOVERY", "SAME_ENCOUNTER"])
        history = self.observations.history()
        self.assertEqual({r["encounter_id"] for r in history}, {min(r["id"] for r in history)})
        no_models = Mock(side_effect=AssertionError("completed upload must not load models"))
        restored = self.process(no_models)
        no_models.assert_not_called()
        self.assertEqual([o["xp_awarded"] for o in restored["outcomes"]], [0, 0])
        self.summary(2, 1, 100)

    def test_storage_failure_before_any_recording_replays_exact_events(self):
        detector, classifier = FakeDetector(), FakeClassifier()
        first = self.process_with_failed_saving(detector, classifier)
        self.assertEqual(first["recorded_count"], 0)
        self.assertEqual(first["retry_steps"], ["observation saving"])
        self.summary(0, 0, 0)
        self.assert_storage_retry(first, detector, classifier)

    def test_middle_storage_failure_keeps_surrounding_observations(self):
        detector, classifier = FakeDetector(slots=(0, 1, 2)), FakeClassifier()
        first = self.process_with_failed_saving(detector, classifier, class_id=17)
        self.assertEqual(first["recorded_count"], 2)
        self.assertEqual([o.get("class_id") for o in first["outcomes"]], [0, None, 2])
        self.assertIn("disk I/O", first["outcomes"][1]["error"])
        self.summary(2, 2, 200)
        self.assert_storage_retry(first, detector, classifier)

    def process_with_failed_saving(self, detector, classifier, class_id=None):
        record = self.observations.record_event

        def fail(event):
            if class_id is None or event["class_id"] == class_id:
                raise StorageError("disk I/O error")
            return record(event)

        with patch.object(self.observations, "record_event", side_effect=fail):
            return self.process(lambda: fake_provider(detector, classifier), latitude=39.0,
                                longitude=-77.0, photo_dir=self.root / "photos")

    def assert_storage_retry(self, first, detector, classifier):
        _, partial = self.snapshot(first)
        self.assertTrue(all(row["event"] for row in partial))
        with patch.object(self.observations, "record_event", wraps=self.observations.record_event) as record:
            get_model = Mock(side_effect=AssertionError("storage retry must not load models"))
            retry = self.process(get_model, latitude=12, longitude=8)
            get_model.assert_not_called()
        self.assertFalse(retry["retry_steps"])
        self.assertEqual(detector.calls, 1)
        self.assertEqual(classifier.calls, {slot: 1 for slot in detector.slots})
        _, complete = self.snapshot(retry)
        for initial, finished in zip(partial, complete):
            self.assertEqual(initial["event"], finished["event"])
            self.assertIsNotNone(finished["observation_id"])
            if initial["observation_id"]:
                self.assertEqual(initial["observation_id"], finished["observation_id"])
        self.assertEqual([call.args[0] for call in record.call_args_list],
                         [json.loads(row["event"]) for row in partial if row["observation_id"] is None])
        self.summary(len(complete), len(complete), 100 * len(complete))

    def test_crash_just_after_first_commit_reconciles_on_restart(self):
        detector, classifier = FakeDetector(), FakeClassifier()
        with patch.object(IdentificationStore, "mark_recorded", side_effect=SystemExit("crash")):
            with self.assertRaisesRegex(SystemExit, "crash"):
                self.process(lambda: fake_provider(detector, classifier), latitude=1, longitude=2)
        self.summary(1, 1, 100)
        original = self.observations.history()[0]
        reopened = self.journal()
        no_inference = Mock(side_effect=AssertionError("classifications were committed before the crash"))
        with patch.object(reopened, "record_event", wraps=reopened.record_event) as record:
            retry = self.process(no_inference, reopened)
        no_inference.assert_not_called()
        _, animals = self.snapshot(retry, reopened)
        self.assertEqual([o["outcome"] for o in retry["outcomes"]], ["DUPLICATE_REQUEST", "FIRST_DISCOVERY"])
        self.assertEqual(animals[0]["observation_id"], original["id"])
        event = record.call_args_list[0].args[0]
        self.assertEqual(event, {key: original[key] for key in event})
        self.summary(2, 2, 200)
        restored = self.process(no_inference, self.journal())
        self.assertEqual([o["observation_id"] for o in restored["outcomes"]],
                         [o["observation_id"] for o in retry["outcomes"]])
        no_inference.assert_not_called()

    def test_restart_keeps_metadata_plan_success_and_retention_preference(self):
        original_dir = self.root / "photos"
        detector, classifier = FakeDetector(), FakeClassifier(failures=(0,))
        with patch("app.identification_sessions.utc_now", return_value=NOW):
            first = self.process(lambda: fake_provider(detector, classifier), latitude=1,
                                 longitude=2, photo_dir=original_dir, keep_photo=False)
        original, planned = self.snapshot(first)
        self.assertEqual(original["fingerprint"], photo_fingerprint(self.data))
        self.assertEqual(first["observed_at"], NOW)
        self.assertEqual(original["time_source"], "upload")

        restarted_detector, restarted_classifier = Mock(), FakeClassifier()
        reopened = self.journal()
        with patch("app.identification_sessions.utc_now", return_value=NOW + timedelta(days=1)):
            retry = self.process(lambda: fake_provider(restarted_detector, restarted_classifier),
                                 reopened, latitude=9, longitude=10,
                                 photo_dir=original_dir, keep_photo=True)
        restarted_detector.detect.assert_not_called()
        self.assertEqual(restarted_classifier.calls, {0: 1})
        self.assertEqual(retry["observed_at"], NOW)
        current, final = self.snapshot(retry, reopened)
        self.assertEqual(current["state"], "complete")
        self.assertEqual([row["id"] for row in final], [row["id"] for row in planned])
        self.assertEqual(final[1]["event"], planned[1]["event"])
        for row in self.observations.history():
            self.assertEqual((row["observed_at"], row["latitude"], row["longitude"], row["image_ref"]),
                             ("2025-11-25T12:00:00.000000+00:00", 1, 2, None))
        self.assertFalse(original_dir.exists())

    def test_crash_before_event_creation_preserves_the_classification(self):
        detector, classifier = FakeDetector(), FakeClassifier()
        with patch.object(IdentificationStore, "save_event", side_effect=SystemExit("crash")):
            with self.assertRaises(SystemExit):
                self.process(lambda: fake_provider(detector, classifier))
        self.summary(0, 0, 0)
        no_models = Mock()
        retry = self.process(no_models, self.journal())
        no_models.assert_not_called()
        self.assertEqual(retry["recorded_count"], 2)
        self.summary(2, 2, 200)

    def test_empty_detector_result_creates_no_detection_observation_or_xp(self):
        detector = FakeDetector(slots=())
        classifier = FakeClassifier()

        entry = self.process(fake_provider(detector, classifier))

        self.assertEqual(detector.calls, 1)
        self.assertFalse(classifier.calls)
        self.assertEqual(entry["result"].status, "no_animal")
        self.assertFalse(entry["result"].animals)
        session, planned = self.snapshot(entry)
        self.assertEqual(session["state"], "complete")
        self.assertFalse(planned)
        self.assertEqual(entry["recorded_count"], 0)
        self.assertEqual(entry["outcomes"], [])
        self.assertFalse(self.observations.history())
        self.summary(0, 0, 0)

    def test_detector_failure_can_retry_and_completed_empty_plan_does_not(self):
        detector = FakeDetector(slots=(), failure=RuntimeError("offline"))
        classifier = FakeClassifier()
        infer = lambda: fake_provider(detector, classifier)
        fail = self.process(infer, photo_dir=self.root / "photos")
        self.assertIn("offline", fail["result"].message)
        self.assertEqual(fail["retry_steps"], ["animal detection"])
        self.assertEqual(self.snapshot(fail)[0]["state"], "detector_failed")
        detector.failure = None
        retry = self.process(infer)
        self.assertEqual(retry["result"].status, "no_animal")
        self.assertFalse(retry["retry_steps"])
        self.assertEqual(self.process(infer)["result"].status, "no_animal")
        self.assertEqual(detector.calls, 2)
        self.assertFalse(classifier.calls)
        self.assertFalse((self.root / "photos").exists())

    def test_model_settings_may_be_corrected_before_a_plan_exists(self):
        detector = FakeDetector(failure=RuntimeError("wrong device"))
        classifier = FakeClassifier(failures=(0,))
        factory = lambda: fake_provider(detector, classifier)
        fail = self.process(factory, provenance={"device": "broken"})
        self.assertEqual(fail["retry_steps"], ["animal detection"])
        detector.failure = None
        partial = self.process(factory, provenance={"device": "correct"})
        self.assertEqual(json.loads(self.snapshot(partial)[0]["provenance"])["device"], "correct")
        changed_factory = Mock()
        blocked = self.process(changed_factory, provenance={"device": "different"})
        self.assertIn("original model settings", blocked["result"].warnings[0])
        changed_factory.assert_not_called()
        resumed = self.process(factory, provenance={"device": "correct"})
        self.assertFalse(resumed["retry_steps"])
        self.assertEqual(detector.calls, 2)
        self.summary(2, 2, 200)

    def test_retention_failure_is_frozen_even_if_photo_saving_would_work_later(self):
        detector, classifier = FakeDetector(), FakeClassifier(failures=(0,))
        factory = lambda: fake_provider(detector, classifier)
        photos = self.root / "photos"
        with patch("app.identification_sessions.save_photo", side_effect=OSError("disk full")):
            first = self.process(factory, photo_dir=photos)
        self.assertIn("disk full", first["notices"][0])
        retry = self.process(factory, photo_dir=photos)
        self.assertIn("disk full", retry["notices"][0])
        self.assertFalse(photos.exists())
        self.assertEqual([row["image_ref"] for row in self.observations.history()], [None, None])
        self.summary(2, 2, 200)

    def test_malformed_detection_plan_leaves_no_animals_or_observations(self):
        invalid = Mock(is_mock=False)
        box = Detection("animal", 0.9, (0, 0, 8, 16))
        invalid.detect_plan.return_value = ([(0, box), (0, box)], [])
        result = self.process(lambda: invalid)
        self.assertIn("duplicate detector indices", result["result"].message)
        self.assertEqual(self.snapshot(result)[1], [])
        invalid.classify_animal.assert_not_called()
        self.summary(0, 0, 0)

    def test_invalid_detection_and_retryable_crop_failure(self):
        detector = Mock()
        detector.detect.return_value = [
            Detection("animal", .9, (0, 0, 0, 1)),
            Detection("animal", .9, (8, 0, 16, 16)),
        ]
        classifier = FakeClassifier()
        infer = lambda: fake_provider(detector, classifier)
        with patch("wildquest.inference.pipeline.crop_animal", return_value=None):
            first = self.process(infer)
        self.assertEqual(first["result"].status, "error")
        _, animals = self.snapshot(first)
        self.assertEqual([animal["detector_index"] for animal in animals], [1])
        self.assertEqual(json.loads(animals[0]["classification_error"])["stage"], "crop")
        final = self.process(infer)
        self.assertFalse(final["retry_steps"])
        self.assertEqual(final["result"].animals[0].detection_index, 1)
        self.assertIn("Invalid detector box", final["result"].warnings[0])
        detector.detect.assert_called_once()
        self.assertEqual(classifier.calls, {1: 1})

    def test_conflicting_events_never_award_xp_or_return_an_unrelated_observation(self):
        event = {"request_id": "external-1", "user_id": "alex", "class_id": 17, "confidence": 0.96,
                 "observed_at": NOW, "latitude": 1.0, "longitude": 2.0, "image_ref": "old.jpg"}
        first = self.observations.record_event(event)
        again = self.observations.record_event(dict(event))
        self.assertEqual((again["outcome"], again["xp_awarded"], again["observation_id"]),
                         ("DUPLICATE_REQUEST", 0, first["observation_id"]))
        for changed in ({"class_id": 0}, {"confidence": 0.95}, {"observed_at": NOW + timedelta(seconds=1)},
                        {"latitude": 3.0}, {"longitude": 4.0}, {"image_ref": None}):
            with self.subTest(changed=changed), self.assertRaises(RequestConflictError):
                self.observations.record_event(dict(event, **changed))
        self.summary(1, 1, 100)

    def test_conflict_entered_before_recording_leaves_the_correct_card_unfinished(self):
        first = self.process_with_failed_saving(FakeDetector(), FakeClassifier())
        _, animals = self.snapshot(first)
        mallard = json.loads(animals[0]["event"])
        other = self.observations.record_event(dict(mallard, class_id=17))
        retry = self.process(Mock())
        outcomes = associate_outcomes(retry["result"], retry["outcomes"])
        rejected = outcomes[animals[0]["id"]]
        self.assertIn("conflict", rejected["error"])
        self.assertNotIn("observation_id", rejected)
        self.assertNotIn("status", rejected)
        self.assertNotEqual(outcomes[animals[1]["id"]]["observation_id"], other["observation_id"])
        self.summary(2, 1, 100)
        self.assertFalse(retry["retry_steps"])

    def test_inconsistent_returned_or_linked_observation_id_is_rejected(self):
        first = self.process_with_failed_saving(FakeDetector(), FakeClassifier())
        _, animals = self.snapshot(first)
        wrong = self.observations.record_event({
            "request_id": "unrelated", "user_id": "alex", "class_id": 2,
            "confidence": 0.9, "observed_at": NOW,
        })
        with self.observations._service() as service:
            wrong_observation = service.get(wrong["observation_id"])
        original_record = ObservationService.record

        def misroute(service, event):
            result = original_record(service, event)
            if event.class_id == 0:
                return replace(result, observation=replace(result.observation, id=wrong_observation.id))
            return result

        with patch.object(ObservationService, "record", misroute):
            retry = self.process(Mock())
        first_outcome = retry["outcomes"][0]
        self.assertIn("does not match", first_outcome["error"])
        self.assertNotIn("status", first_outcome)
        with self.assertRaises(RequestConflictError):
            self.observations.recorded_event(json.loads(animals[0]["event"]), wrong_observation.id)

    def test_concurrent_workers_share_plan_classification_events_and_xp(self):
        detection_barrier, classification_barrier, record_barrier = Barrier(2), Barrier(2), Barrier(2)
        detectors = [FakeDetector(slots=slots, barrier=detection_barrier) for slots in ((0, 1), (1, 0))]
        classifiers = [FakeClassifier(species=species, barrier=classification_barrier)
                       for species in ((0, 17), (2, 13))]

        def worker(index):
            observations = self.journal()
            record = observations.record_event
            events = []

            def synchronized(event):
                events.append(dict(event))
                if len(events) == 1:
                    record_barrier.wait(timeout=10)
                return record(event)

            with patch.object(observations, "record_event", side_effect=synchronized):
                result = self.process(lambda: fake_provider(detectors[index], classifiers[index]),
                                      observations, latitude=index, longitude=index)
            return result, events

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(worker, index) for index in range(2)]
            (a, events_a), (b, events_b) = [future.result(timeout=30) for future in futures]
        self.assertEqual(a["submission_id"], b["submission_id"])
        self.assertEqual(events_a[0], events_b[0])
        self.assertEqual([x.animal_id for x in a["result"].animals], [x.animal_id for x in b["result"].animals])
        self.assertEqual([x.best.class_id for x in a["result"].animals],
                         [x.best.class_id for x in b["result"].animals])
        self.assertEqual([d.calls for d in detectors], [1, 1])
        self.assertEqual([c.calls for c in classifiers], [{0: 1, 1: 1}, {0: 1, 1: 1}])
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM identification_sessions").fetchone(), (1,))
            self.assertEqual(db.execute("SELECT count(*) FROM identification_animals").fetchone(), (2,))
            self.assertEqual(db.execute("SELECT count(*) FROM xp_awards").fetchone(), (2,))
        self.summary(2, 2, 200)

    def test_legacy_partial_photo_is_preserved_and_never_redetected(self):
        fingerprint = photo_fingerprint(self.data)
        provider = self.journal(user="literal_%:user")
        rid = request_id(provider.user_id, fingerprint, 1)
        result = provider.record_event({
            "request_id": rid, "user_id": provider.user_id, "class_id": 17,
            "confidence": 0.9, "observed_at": NOW,
        })
        original = provider.history()
        no_inference = Mock()
        restored = self.process(no_inference, provider)
        no_inference.assert_not_called()
        self.assertEqual(restored["legacy_ids"], (result["observation_id"],))
        self.assertEqual(provider.history(), original)
        self.assertEqual(provider.summary()["total_xp"], 100)
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("PRAGMA user_version").fetchone(), (3,))
            self.assertEqual(db.execute("SELECT count(*) FROM identification_sessions").fetchone(), (0,))

    def test_mock_scenarios_and_real_database_remain_isolated(self):
        demo_config = AppConfig(data_dir=self.root, mode="mock")
        demo = self.journal(demo_config.db_path, is_mock=True)
        single = self.process(MockInferenceProvider, demo, scenario="single")
        multi = self.process(MockInferenceProvider, demo, scenario="multiple")
        self.assertNotEqual(single["submission_id"], multi["submission_id"])
        no_inference = Mock()
        again = self.process(no_inference, demo, scenario="single")
        no_inference.assert_not_called()
        self.assertEqual(again["submission_id"], single["submission_id"])
        self.assertEqual(demo.summary()["observations"], 3)
        self.summary(0, 0, 0)
        wrong_provider = self.process(MockInferenceProvider)
        self.assertIn("does not match", wrong_provider["result"].message)
        wrong_db = self.process(MockInferenceProvider, self.journal(is_mock=True), scenario="single")
        self.assertIn("different identification mode", wrong_db["error"])
        self.summary(0, 0, 0)
