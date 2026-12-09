"""Integration tests for the WildQuest app (issue #19).

They use fake inference pipelines, the mock provider and temporary SQLite databases,
so no model weights or downloaded images are needed.
"""

import io
import json
import os
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Barrier
from unittest.mock import Mock, patch

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from app.config import AppConfig, load_config, local_user_id, review_threshold  # noqa: E402
from app.components import confidence_text  # noqa: E402
from app.contracts import parse_prediction  # noqa: E402
from app.contracts import ResponseError  # noqa: E402
from app.providers.inference import (ModelSetupError, RealInferenceProvider,  # noqa: E402
                                     adapt_inference_result, load_app_classifier, v2_provenance,
                                     detector_indices, normalize_box)
from app.photos import (parse_location, photo_path, save_photo,  # noqa: E402
                        thumbnail_data_uri)
from app.providers.observations import (ObservationProvider, StorageError,  # noqa: E402
                                        capture_time, choose_observed_at, request_id)
from app.species import SPECIES  # noqa: E402
from app.views.collection import filter_species  # noqa: E402
from app.views.history import filter_history, table_rows  # noqa: E402
from app.views.profile import recent_discoveries  # noqa: E402
from wildquest.observations import RequestConflictError, ReviewDecision  # noqa: E402

try:
    from streamlit.testing.v1 import AppTest
except ImportError:  # Streamlit is only needed for the UI tests
    AppTest = None

APP_PATH = str(REPO_ROOT / "app" / "streamlit_app.py")
NOW = datetime.now(timezone.utc).replace(microsecond=0)


def pipeline_prediction(class_id, confidence, box=(100, 50, 300, 250), detector=0.9):
    """One prediction as produced by PhotoInferenceResult.to_dict()."""
    others = [c for c in range(25) if c != class_id][:2]
    rest = (1 - confidence) / 2
    top3 = [{"class_id": class_id, "scientific_name": SPECIES[class_id].scientific_name,
             "confidence": confidence}] + [
        {"class_id": c, "scientific_name": SPECIES[c].scientific_name, "confidence": rest}
        for c in others]
    return {"box_xyxy": list(box), "category": "animal", "detector_confidence": detector,
            "class_id": class_id, "scientific_name": SPECIES[class_id].scientific_name,
            "classification_confidence": confidence, "top3": top3}


def pipeline_result(status="ok", predictions=(), errors=(), size=(400, 300)):
    return {"status": status, "oriented_size": list(size) if size else None,
            "predictions": list(predictions), "errors": list(errors)}


def animals(*pairs):
    """Parsed AnimalResult objects for (class_id, confidence) pairs."""
    response = adapt_inference_result(pipeline_result(
        predictions=[pipeline_prediction(c, p) for c, p in pairs]))
    return parse_prediction(response).animals


def photo_bytes(color=(90, 120, 60), exif_time=None, offset=None):
    image = Image.new("RGB", (64, 48), color)
    exif = Image.Exif()
    if exif_time:
        ifd = exif.get_ifd(0x8769)
        ifd[0x9003] = exif_time
        if offset:
            ifd[0x9011] = offset
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    return buffer.getvalue()


def seed_legacy_photo(provider, fingerprint, detections, observed_at, **metadata):
    with provider._service() as service:
        results = [service.record({
            "request_id": request_id(provider.user_id, fingerprint, animal.detection_index),
            "user_id": provider.user_id, "class_id": animal.best.class_id,
            "confidence": animal.best.confidence, "observed_at": observed_at, **metadata,
        }) for animal in detections]
        total = service.total_xp(provider.user_id)
    return [provider._outcome(r.observation, r.outcome.value, r.xp_awarded, r.new_species, total)
            for r in results]


class FakeResult:
    def __init__(self, data):
        self.data = data

    def to_dict(self):
        return self.data


class FakePipeline:
    """Stands in for InferencePipeline: one success and one classifier failure (partial)."""

    def __init__(self):
        self.calls = 0

    def predict(self, image):
        self.calls += 1
        return FakeResult(pipeline_result(
            "partial", [pipeline_prediction(17, 0.94, box=(0, 0, image.width // 2, image.height))],
            [{"stage": "classifier", "error_type": "RuntimeError", "message": "boom",
              "detection_index": 1}], size=image.size))


def crop_failure(index):
    return {"stage": "crop", "error_type": "ValueError", "message": "empty crop",
            "detection_index": index}


class TestInferenceAdapter(unittest.TestCase):
    def test_pixel_boxes_become_normalized_and_clamped(self):
        self.assertEqual(normalize_box([100, 75, 300, 300], (400, 300)), [0.25, 0.25, 0.75, 1.0])
        self.assertEqual(normalize_box([-5, 0, 500, 150], (400, 300)), [0.0, 0.0, 1.0, 0.5])
        with self.assertRaises(ValueError):
            normalize_box([0, 0, 1, 1], (0, 300))

    def test_ok_result_maps_ids_names_and_top3(self):
        response = adapt_inference_result(pipeline_result(
            predictions=[pipeline_prediction(17, 0.94), pipeline_prediction(0, 0.81)]))
        self.assertEqual((response["status"], response["is_mock"]), ("ok", False))
        result = parse_prediction(response)
        self.assertEqual(len(result.animals), 2)  # multiple animals, detector order kept
        raccoon = result.animals[0]
        self.assertEqual(raccoon.best.class_id, 17)
        self.assertEqual(raccoon.best.common_name, "Raccoon")
        self.assertEqual(len(raccoon.top), 3)
        self.assertAlmostEqual(raccoon.detector_confidence, 0.9)
        self.assertEqual(raccoon.box, (0.25, 50 / 300, 0.75, 250 / 300))

    def test_frozen_class_mapping_matches_pipeline_names(self):
        for class_id in range(25):
            response = adapt_inference_result(pipeline_result(
                predictions=[pipeline_prediction(class_id, 0.9)]))
            best = parse_prediction(response).animals[0].best
            self.assertEqual(best.scientific_name, SPECIES[class_id].scientific_name)

    def test_partial_result_keeps_successes_and_warns(self):
        response = adapt_inference_result(pipeline_result(
            "partial", [pipeline_prediction(2, 0.9)],
            [{"stage": "crop", "error_type": "ValueError", "message": "empty crop",
              "detection_index": 1}]))
        result = parse_prediction(response)
        self.assertEqual(result.status, "ok")
        self.assertEqual(len(result.animals), 1)
        self.assertIn("detected animal 2", result.warnings[0])

    def test_no_detection_and_errors(self):
        self.assertEqual(parse_prediction(adapt_inference_result(
            pipeline_result("no_detection"))).status, "no_animal")
        error = adapt_inference_result(pipeline_result(
            "error", errors=[{"stage": "input", "error_type": "OSError", "message": "bad file",
                              "detection_index": None}], size=None))
        self.assertEqual(error["status"], "error")
        self.assertIn("could not be read", error["message"])
        empty_partial = adapt_inference_result(pipeline_result(
            "partial", [], [{"stage": "classifier", "error_type": "E", "message": "x",
                             "detection_index": 0}]))
        self.assertEqual(empty_partial["status"], "error")

    def test_real_provider_uses_the_pipeline(self):
        pipeline = FakePipeline()
        response = RealInferenceProvider(pipeline).predict(photo_bytes())
        self.assertEqual(pipeline.calls, 1)
        self.assertEqual(response["status"], "ok")
        self.assertEqual(len(response["warnings"]), 1)

    def test_missing_model_files_explain_setup(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = AppConfig(checkpoint=Path(tmp) / "none.pt", detector_bundle=Path(tmp))
            with self.assertRaises(ModelSetupError) as ctx:
                load_app_classifier(v2_provenance(config, "gallery", None)["classifier"])
            self.assertIn("--mode mock", str(ctx.exception))


class TestStableDetectionIdentity(unittest.TestCase):
    """Adapter diagnostics and safe handling of legacy requests without a plan."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.provider = ObservationProvider(Path(tmp.name) / "test.db",
                                            REPO_ROOT / "Code/configs/gamification.json", "alex")

    def parsed(self, status, predictions, errors=()):
        return parse_prediction(adapt_inference_result(
            pipeline_result(status, predictions, list(errors))))

    def test_detector_indices_skip_failed_crops(self):
        preds = [{}, {}, {}]
        self.assertEqual(detector_indices(preds, []), [0, 1, 2])
        self.assertEqual(detector_indices(preds, [crop_failure(0)]), [1, 2, 3])
        self.assertEqual(detector_indices(preds, [crop_failure(1), crop_failure(3)]), [0, 2, 4])
        self.assertEqual(detector_indices([{"detection_index": 5}, {}], []), [5, 6])
        result = self.parsed("partial", [pipeline_prediction(17, 0.9)], [crop_failure(0)])
        self.assertEqual(result.animals[0].detection_index, 1)
        self.assertIn("detected animal 1", result.warnings[0])

    def test_contract_validates_detection_index(self):
        base = {"box": [0, 0, 1, 1], "detector_confidence": 0.9,
                "predictions": [{"class_id": 1, "confidence": 0.9}]}
        for bad in (-1, "1", True):
            with self.subTest(bad=bad), self.assertRaises(ResponseError):
                parse_prediction({"status": "ok", "detections": [dict(base, detection_index=bad)]})
        with self.assertRaises(ResponseError):
            parse_prediction({"status": "ok", "detections": [dict(base, detection_index=2),
                                                             dict(base, detection_index=2)]})
        self.assertEqual(parse_prediction({"status": "ok", "detections": [base, base]})
                         .animals[1].detection_index, 1)  # mock responses: list position

    def test_reordered_external_retry_conflicts_before_adding_an_unmatched_slot(self):
        first = self.parsed("partial", [pipeline_prediction(17, 0.95)], [crop_failure(0)])
        original = seed_legacy_photo(self.provider, "photo", first.animals, NOW)[0]
        retry = self.parsed("ok", [pipeline_prediction(17, 0.95), pipeline_prediction(0, 0.90)])
        with self.assertRaises(RequestConflictError):
            self.provider.record_photo("photo", retry.animals, NOW)
        rows = self.provider.history()
        self.assertEqual([(row["class_id"], row["id"]) for row in rows],
                         [(17, original["observation_id"])])
        self.assertEqual(self.provider.summary()["total_xp"], 100)

    def test_legacy_partial_batch_cannot_extend_even_when_indices_appear_to_match(self):
        for saved, failed in ((0, 1), (17, 0)):
            with self.subTest(saved=saved):
                first = self.parsed("partial", [pipeline_prediction(saved, 0.90)],
                                    [crop_failure(failed)])
                seed_legacy_photo(self.provider, str(saved), first.animals, NOW)
                retry = self.parsed("ok", [pipeline_prediction(0, 0.90), pipeline_prediction(17, 0.90)])
                with self.assertRaises(RequestConflictError):
                    self.provider.record_photo(str(saved), retry.animals, NOW)
        self.assertEqual(self.provider.summary()["observations"], 2)


class TestStorageErrors(unittest.TestCase):
    def test_unusable_database_raises_a_readable_storage_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "journal.db"
            db.mkdir()  # a folder where the database file should be
            provider = ObservationProvider(db, REPO_ROOT / "Code/configs/gamification.json",
                                           "alex")
            for call in (provider.summary, provider.history, provider.collection,
                         lambda: provider.record_photo("p", animals((1, 0.9)), NOW)):
                with self.subTest(call=call), self.assertRaises(StorageError) as ctx:
                    call()
                self.assertIn("journal.db", str(ctx.exception))
                self.assertIn("writable", str(ctx.exception))


class TestConfig(unittest.TestCase):
    def test_defaults_env_and_command_line(self):
        self.assertEqual(load_config([], {}).mode, "real")
        env = {"WILDQUEST_MODE": "mock", "WILDQUEST_DETECTOR_DEVICE": "cuda:0"}
        config = load_config([], env)
        self.assertEqual((config.mode, config.detector_device), ("mock", "cuda:0"))
        self.assertEqual(load_config(["--mode", "real"], env).mode, "real")  # CLI wins
        self.assertEqual(load_config(["--data-dir", "x"], {}).data_dir, REPO_ROOT / "x")
        with self.assertRaises(ValueError):
            load_config(["--mode", "pretend"], {})

    def test_demo_and_real_databases_are_separate(self):
        self.assertNotEqual(AppConfig(mode="mock").db_path, AppConfig(mode="real").db_path)

    def test_review_threshold_comes_from_gamification_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gamification.json"
            path.write_text(json.dumps({"review_threshold": 0.9}), encoding="utf-8")
            self.assertEqual(review_threshold(AppConfig(gamification_config=path)), 0.9)

    def test_local_profile_id_is_stable(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = AppConfig(data_dir=Path(tmp))
            first = local_user_id(config)
            self.assertTrue(first.startswith("local-"))
            self.assertEqual(local_user_id(config), first)

    def test_concurrent_initial_profile_creation_uses_one_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = AppConfig(data_dir=Path(tmp))
            barrier = Barrier(2)

            def create():
                barrier.wait(timeout=5)
                return local_user_id(config)

            with ThreadPoolExecutor(max_workers=2) as executor:
                ids = list(executor.map(lambda _: create(), range(2)))
            self.assertEqual(ids, [local_user_id(config)] * 2)


class TestObservations(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.config = REPO_ROOT / "Code/configs/gamification.json"
        self.db = self.dir / "test.db"
        self.provider = ObservationProvider(self.db, self.config, "alex")

    def record(self, provider, photo, pairs, when, **kwargs):
        return seed_legacy_photo(provider, photo, animals(*pairs), when, **kwargs)

    def test_first_discovery_rerun_and_reupload_award_once(self):
        first = self.record(self.provider, "photo-a", [(17, 0.95)], NOW - timedelta(hours=1))[0]
        self.assertEqual((first["status"], first["outcome"], first["xp_awarded"]),
                         ("VERIFIED", "FIRST_DISCOVERY", 100))
        self.assertTrue(first["new_species"])
        rerun = self.provider.record_photo("photo-a", animals((17, 0.95)), NOW - timedelta(hours=1))[0]
        self.assertEqual((rerun["outcome"], rerun["xp_awarded"], rerun["total_xp"]),
                         ("DUPLICATE_REQUEST", 0, 100))
        self.assertIn("already recorded", rerun["reason"])
        with self.assertRaises(RequestConflictError):
            self.provider.record_photo("photo-a", animals((17, 0.95)), NOW)  # changed time
        self.assertEqual(self.provider.summary()["observations"], 1)

    def test_encounters_and_zero_xp_reasons(self):
        self.record(self.provider, "p1", [(0, 0.9)], NOW - timedelta(hours=10))
        same = self.record(self.provider, "p2", [(0, 0.9)], NOW - timedelta(hours=9))[0]
        self.assertEqual((same["outcome"], same["xp_awarded"]), ("SAME_ENCOUNTER", 0))
        self.assertIn("Same encounter", same["reason"])
        later = self.record(self.provider, "p3", [(0, 0.9)], NOW - timedelta(hours=1))[0]
        self.assertEqual((later["outcome"], later["xp_awarded"], later["total_xp"]),
                         ("NEW_ENCOUNTER", 10, 110))

    def test_low_confidence_stays_pending_without_xp(self):
        pending = self.record(self.provider, "p1", [(5, 0.40)], NOW)[0]
        self.assertEqual((pending["status"], pending["xp_awarded"]), ("NEEDS_REVIEW", 0))
        collection = self.provider.collection()
        self.assertFalse(collection["species"][5]["discovered"])
        self.assertEqual(collection["species"][5]["pending_review"], 1)
        self.assertEqual(self.provider.summary()["needs_review"], 1)

    def test_threshold_is_read_from_config(self):
        config = self.dir / "gamification.json"
        config.write_text(json.dumps({"review_threshold": 0.5}), encoding="utf-8")
        provider = ObservationProvider(self.db, config, "alex")
        self.assertEqual(provider.review_threshold, 0.5)
        self.assertEqual(self.record(provider, "p1", [(5, 0.6)], NOW)[0]["status"], "VERIFIED")

    def test_legacy_multiple_animals_and_exact_replay(self):
        first = self.record(self.provider, "pond", [(0, 0.9), (2, 0.9)], NOW)
        retry = self.provider.record_photo("pond", animals((0, 0.9), (2, 0.9)), NOW)
        self.assertEqual([o["outcome"] for o in retry], ["DUPLICATE_REQUEST", "DUPLICATE_REQUEST"])
        self.assertEqual(retry[-1]["total_xp"], 200)
        self.assertNotEqual(request_id("alex", "pond", 0), request_id("alex", "pond", 1))
        self.assertEqual(first[0]["total_xp"], 200)

    def test_app_legacy_writes_are_replay_only(self):
        with self.assertRaises(RequestConflictError):
            self.provider.record_photo("new-photo", animals((0, 0.99)), NOW)
        with self.assertRaises(RequestConflictError):
            self.provider.record_event({
                "request_id": "new-event", "user_id": "alex", "class_id": 0,
                "confidence": .99, "observed_at": NOW,
            })
        self.assertEqual(self.provider.history(), [])
        self.assertEqual(self.provider.summary()["total_xp"], 0)
        seed_legacy_photo(self.provider, "old-photo", animals((0, 0.99)), NOW)
        replay = self.provider.record_event({
            "request_id": request_id("alex", "old-photo", 0), "user_id": "alex", "class_id": 0,
            "confidence": .99, "observed_at": NOW,
        })
        self.assertEqual((replay["outcome"], replay["xp_awarded"], replay["total_xp"]),
                         ("DUPLICATE_REQUEST", 0, 100))

    def test_location_is_optional_and_stored(self):
        self.record(self.provider, "p1", [(3, 0.9)], NOW)
        self.record(self.provider, "p2", [(4, 0.9)], NOW, latitude=38.9, longitude=-77.05)
        rows = {row["class_id"]: row for row in self.provider.history()}
        self.assertIsNone(rows[3]["latitude"])
        self.assertAlmostEqual(rows[4]["latitude"], 38.9)

    def test_history_xp_and_empty_states(self):
        self.assertEqual(self.provider.history(), [])
        self.assertEqual(self.provider.collection()["discovered"], 0)
        self.record(self.provider, "p1", [(0, 0.9)], NOW - timedelta(hours=2))
        self.record(self.provider, "p2", [(0, 0.9)], NOW - timedelta(hours=1))
        self.record(self.provider, "p3", [(9, 0.3)], NOW)
        outcomes = [(r["outcome"], r["xp_awarded"]) for r in self.provider.history()]
        self.assertEqual(outcomes, [("PENDING_REVIEW", 0), ("NO_XP", 0), ("FIRST_DISCOVERY", 100)])
        self.assertEqual(len(self.provider.history(status="NEEDS_REVIEW")), 1)

    def test_persistence_and_profile_separation(self):
        self.record(self.provider, "p1", [(0, 0.9)], NOW)
        reopened = ObservationProvider(self.db, self.config, "alex")  # e.g. after a restart
        self.assertEqual(reopened.summary()["total_xp"], 100)
        other = ObservationProvider(self.db, self.config, "sam")
        self.assertEqual(other.summary()["total_xp"], 0)
        self.assertEqual(self.record(other, "p1", [(0, 0.9)], NOW)[0]["outcome"],
                         "FIRST_DISCOVERY")  # same photo, different profile
        self.assertEqual(reopened.summary()["total_xp"], 100)

    def test_capture_time_from_exif(self):
        with_offset = capture_time(photo_bytes(exif_time="2026:05:01 08:30:00", offset="-04:00"))
        self.assertEqual(with_offset, datetime(2026, 5, 1, 12, 30, tzinfo=timezone.utc))
        local = capture_time(photo_bytes(exif_time="2026:05:01 08:30:00"))
        self.assertIsNotNone(local.tzinfo)
        self.assertIsNone(capture_time(photo_bytes()))
        self.assertIsNone(capture_time(b"not an image"))

    def test_observed_at_falls_back_to_upload_time(self):
        self.assertEqual(choose_observed_at(None, NOW), (NOW, "upload"))
        earlier = NOW - timedelta(days=3)
        self.assertEqual(choose_observed_at(earlier, NOW), (earlier, "photo"))
        self.assertEqual(choose_observed_at(NOW + timedelta(days=1), NOW), (NOW, "upload"))


class TestPhotosAndLocation(unittest.TestCase):
    def test_saved_photo_is_downsized_named_by_fingerprint_and_thumbnailed(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref = save_photo(tmp, "ab" * 32, Image.new("RGB", (4000, 3000), (10, 120, 30)))
            self.assertEqual(ref, "ab" * 32 + ".jpg")
            with Image.open(photo_path(tmp, ref)) as saved:
                self.assertLessEqual(max(saved.size), 1280)
            self.assertTrue(thumbnail_data_uri(tmp, ref).startswith("data:image/jpeg;base64,"))

    def test_image_refs_cannot_escape_the_photo_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            for ref in (None, "../secret.jpg", "x.jpg", "ab" * 16 + ".png"):
                self.assertIsNone(photo_path(tmp, ref))
                self.assertIsNone(thumbnail_data_uri(tmp, ref))
            with self.assertRaises(ValueError):
                save_photo(tmp, "not-hex", Image.new("RGB", (4, 4)))

    def test_location_is_optional_but_complete_and_in_range(self):
        self.assertEqual(parse_location(None, None), (None, None))
        self.assertEqual(parse_location(38.9, -77.05), (38.9, -77.05))
        for bad in ((38.9, None), (None, -77.0), (91, 0), (0, -181)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_location(*bad)


class TestPageHelpers(unittest.TestCase):
    def test_confidence_display_keeps_two_decimals_and_distinguishes_tiny_scores(self):
        self.assertEqual([confidence_text(p) for p in (.923456, .00123, .000045, 0)],
                         ["92.35%", "0.12%", "<0.01%", "0.00%"])

    def entries(self):
        return [{"class_id": c, "discovered": c in (1, 17)} for c in range(25)]

    def test_collection_search_group_and_discovery_filters(self):
        names = lambda es: [SPECIES[e["class_id"]].common_name for e in es]  # noqa: E731
        self.assertEqual(names(filter_species(self.entries(), "heron")), ["Great Blue Heron"])
        self.assertEqual(names(filter_species(self.entries(), "procyon")), ["Raccoon"])
        self.assertEqual(len(filter_species(self.entries(), group="Amphibian")), 2)
        self.assertEqual(names(filter_species(self.entries(), show="Discovered")),
                         ["Great Blue Heron", "Raccoon"])
        self.assertEqual(len(filter_species(self.entries(), show="Not yet discovered")), 23)

    def test_history_filters_and_hidden_coordinates(self):
        rows = [{"class_id": 0, "status": "VERIFIED", "latitude": 38.9, "outcome": "NO_XP"},
                {"class_id": 2, "status": "NEEDS_REVIEW", "latitude": None,
                 "outcome": "PENDING_REVIEW"}]
        self.assertEqual(len(filter_history(rows)), 2)
        self.assertEqual(filter_history(rows, class_ids=[2]), rows[1:])
        self.assertEqual(filter_history(rows, statuses=["VERIFIED"]), rows[:1])
        self.assertEqual(filter_history(rows, [0], ["NEEDS_REVIEW"]), [])
        for row in rows:
            row.update(observed_at="2026-11-01T10:00:00+00:00", confidence=0.9, xp_awarded=0,
                       encounter_id=None, image_ref=None)
        table = table_rows(rows, Path("unused"))
        self.assertEqual([r["Location"] for r in table], ["📍 Shared", "—"])
        self.assertNotIn("38.9", json.dumps(table))  # precise coordinates never displayed

    def test_recent_discoveries_only_first_discoveries(self):
        rows = [{"outcome": o} for o in ("NO_XP", "FIRST_DISCOVERY", "PENDING_REVIEW",
                                         "FIRST_DISCOVERY", "FIRST_DISCOVERY")]
        self.assertEqual(len(recent_discoveries(rows, limit=2)), 2)
        self.assertTrue(all(r["outcome"] == "FIRST_DISCOVERY" for r in recent_discoveries(rows)))


@unittest.skipIf(AppTest is None, "Streamlit not installed (pip install -r app/requirements.txt)")
class TestUiStates(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.env = {"WILDQUEST_MODE": "mock", "WILDQUEST_DATA_DIR": tmp.name}
        self.tmp = Path(tmp.name)

    def app(self, env=None, page="Photo Identification", scenario=None):
        with patch.dict(os.environ, env or self.env):
            at = AppTest.from_file(APP_PATH, default_timeout=60).run()
            if page != "Photo Identification":
                at.sidebar.radio(key="page").set_value(page).run()
            if scenario:
                at.selectbox(key="scenario").set_value(scenario).run()
        self.assertFalse(at.exception, at.exception)
        return at

    def submit(self, at, *, discovery=False, name="photo.jpg", data=None, env=None):
        with patch.dict(os.environ, env or self.env):
            widget = at.camera_input[0] if discovery else at.file_uploader[0]
            widget.upload(name, data or photo_bytes(), "image/jpeg").run()
            at.button(key="submit:discovery" if discovery else "submit:gallery").click().run()
        self.assertFalse(at.exception, at.exception)
        return at

    @staticmethod
    def text(elements):
        return " ".join(str(e.value) for e in elements)

    def capture(self, scenario="One animal"):
        return self.submit(self.app(page="Wildlife Discovery", scenario=scenario), discovery=True)

    def test_start_screen_in_demo_mode(self):
        at = self.app()
        self.assertIn("Demo mode", self.text(at.info))
        self.assertEqual(at.file_uploader[0].label, "Upload a wildlife photo")
        self.assertFalse(at.camera_input)
        self.assertIn("☑️  Review", at.sidebar.radio(key="page").options)

    def test_gallery_shows_suggestion_and_restores_without_journal_entries(self):
        at = self.submit(self.app(scenario="One animal"))
        self.assertIn("Suggested species · Raccoon", self.text(at.markdown))
        self.assertIn("unsupported species", self.text(at.caption))
        self.assertEqual(len(at.table[0].value), 3)
        with patch.dict(os.environ, self.env):
            at.run()
            self.assertIn("Raccoon", self.text(at.markdown))
        reopened = self.app()
        with patch.dict(os.environ, self.env):
            recent = reopened.selectbox(key="recent:gallery")
            recent.set_value(recent.options[1]).run()
        self.assertFalse(reopened.exception, reopened.exception)
        self.assertIn("Raccoon", self.text(reopened.markdown))
        self.assertEqual(self.app(page="Profile").metric[0].value, "0")
        self.assertIn("No observations yet", self.text(self.app(page="History").info))

    def test_camera_records_pending_once_and_preserves_optional_metadata(self):
        at = self.app(page="Wildlife Discovery", scenario="One animal")
        self.assertFalse(at.file_uploader)
        with patch.dict(os.environ, self.env):
            at.camera_input[0].upload("photo.jpg", photo_bytes()).run()
            at.number_input(key="lat").set_value(38.9).run()
            at.number_input(key="lon").set_value(-77.05).run()
            at.checkbox(key="keep").uncheck().run()
            at.button(key="submit:discovery").click().run()
            at.run()
        self.assertFalse(at.exception, at.exception)
        self.assertIn("Found 1 animal", self.text(at.subheader))
        self.assertIn("Pending verification", self.text(at.markdown))
        self.assertIn("0 XP", self.text(at.markdown))
        self.assertIn("Live camera capture", self.text(at.caption))
        self.assertIn("location shared", self.text(at.caption))
        self.assertFalse((self.tmp / "demo_photos").exists())
        history = self.app(page="History").dataframe[0].value
        self.assertEqual(len(history), 1)
        self.assertEqual(history["Location"][0], "📍 Shared")
        self.assertEqual(history["Photo source"][0], "Live camera capture")
        self.assertIsNone(history["Photo"][0])
        self.assertEqual(self.app(page="Profile").metric[0].value, "0")

    def test_multiple_and_uncertain(self):
        at = self.capture("Several animals")
        self.assertIn("Found 2 animals", self.text(at.subheader))
        self.assertEqual(len(at.table), 3)
        at = self.capture("Uncertain prediction")
        self.assertIn("Model abstained", self.text(at.warning))
        self.assertIn("Pending verification", self.text(at.markdown))

    def test_no_animal_error_and_bad_upload_save_nothing(self):
        at = self.capture("No animal found")
        self.assertIn("No animal was localized", self.text(at.info))
        self.assertIn("Whole-image suggestion", self.text(at.markdown))
        at = self.capture("Service error")
        self.assertIn("did not respond", self.text(at.warning))
        with patch.dict(os.environ, self.env):
            at.button[0].click().run()
        self.assertIn("did not respond", self.text(at.warning))
        at = self.app()
        with patch.dict(os.environ, self.env):
            at.file_uploader[0].upload("bad.jpg", b"not an image", "image/jpeg").run()
        self.assertIn("could not be read", self.text(at.error))
        self.assertIn("No observations yet", self.text(self.app(page="History").info))

    def test_collection_and_history_show_pending_discovery(self):
        self.capture()
        at = self.app(page="Collection")
        self.assertIn("wq-locked'>Raccoon", self.text(at.markdown))
        self.assertIn("1 awaiting review", self.text(at.caption))
        with patch.dict(os.environ, self.env):
            at.text_input(key="search").input("heron").run()
        self.assertIn("Great Blue Heron", self.text(at.markdown))
        self.assertNotIn("Raccoon</span>", self.text(at.markdown))
        at = self.app(page="History")
        self.assertEqual(len(at.dataframe), 1)
        self.assertTrue(at.dataframe[0].value["Photo"][0].startswith("data:image/jpeg;base64,"))
        self.assertEqual(len(list((self.tmp / "demo_photos").glob("*.png"))), 1)
        with patch.dict(os.environ, self.env):
            at.multiselect(key="history_status").select("VERIFIED").run()
        self.assertIn("No observations match", self.text(at.info))
        at = self.app(page="Profile")
        self.assertIn("Recent discoveries", self.text(at.subheader))
        self.assertIn("No discoveries yet", self.text(at.info))

    def test_incomplete_location_is_rejected_before_saving(self):
        at = self.app(page="Wildlife Discovery", scenario="One animal")
        with patch.dict(os.environ, self.env):
            at.camera_input[0].upload("photo.jpg", photo_bytes()).run()
            at.number_input(key="lat").set_value(38.9).run()
            at.button(key="submit:discovery").click().run()
        self.assertIn("Enter both latitude and longitude", self.text(at.error))
        self.assertEqual(self.app(page="Profile").metric[2].value, "0")

    def test_database_failure_while_saving_is_explained_and_retryable(self):
        with patch.object(ObservationProvider, "record_event", side_effect=StorageError("disk I/O error")):
            at = self.capture()
        self.assertIn("could not be confirmed", self.text(at.error))
        self.assertIn("disk I/O error", self.text(at.error))
        with patch.dict(os.environ, self.env):
            at.button[0].click().run()
        self.assertIn("Pending verification", self.text(at.markdown))
        self.assertIn("0 XP", self.text(at.markdown))

    def test_recording_conflict_displays_attention_without_a_badge(self):
        with patch.object(ObservationProvider, "record_event",
                          side_effect=RequestConflictError("Different journal payload")):
            at = self.capture()
        self.assertIn("Observation conflict requires attention", self.text(at.error))
        self.assertIn("Raccoon", self.text(at.markdown))
        self.assertNotIn("Pending verification", self.text(at.markdown))
        self.assertFalse(at.button)

    def test_saved_capture_restores_by_id_and_duplicate_is_pending(self):
        first = self.capture()
        reopened = self.app(page="Wildlife Discovery", scenario="One animal")
        with patch.dict(os.environ, self.env):
            recent = reopened.selectbox(key="recent:discovery")
            recent.set_value(recent.options[1]).run()
        self.assertFalse(reopened.exception, reopened.exception)
        self.assertIn("Pending verification", self.text(reopened.markdown))
        self.assertIn("Raccoon", self.text(reopened.markdown))
        self.submit(reopened, discovery=True, name="renamed.jpg")
        self.assertEqual(self.text(first.subheader), self.text(reopened.subheader))
        self.assertEqual(len(self.app(page="History").dataframe[0].value), 1)

    def test_saved_discovery_hides_an_altered_capture(self):
        discovery = self.capture()
        entry = discovery.session_state["result:discovery"][1]
        retained = self.tmp / "demo_photos" / entry["image_ref"]
        with Image.open(retained) as image:
            size = image.size
        Image.new("RGB", size, "green").save(retained)

        reopened = self.app(page="Wildlife Discovery")
        with patch.dict(os.environ, self.env):
            reopened.selectbox(key="recent:discovery").set_value(entry["submission_id"]).run()
        self.assertFalse(reopened.exception, reopened.exception)
        self.assertIn("differs from the original capture", self.text(reopened.warning))
        self.assertFalse(reopened.get("imgs"))
        self.assertIn("Pending verification", self.text(reopened.markdown))

    def test_camera_review_correction_updates_every_view_without_inference(self):
        discovery = self.capture()
        entry = discovery.session_state["result:discovery"][1]
        observation_id = entry["animals"][0]["outcome"]["observation_id"]
        with patch.dict(os.environ, self.env), patch(
                "app.views.identify.process_v2", side_effect=AssertionError("inference reran")):
            reviewer = self.app(page="Review")
            self.assertIn("Suggested species · Raccoon", self.text(reviewer.markdown))
            self.assertEqual(reviewer.table[0].value["Species"][0], "Raccoon")
            self.assertTrue(reviewer.json)
            reviewer.radio(key=f"review_action:{observation_id}").set_value("correct").run()
            reviewer.selectbox(key=f"review_species:{observation_id}").set_value(0).run()
            self.assertTrue(reviewer.button(key=f"save_review:{observation_id}").proto.disabled)
            reviewer.text_area(key=f"correction_reason:{observation_id}").set_value("Bill and plumage").run()
            reviewer.button(key=f"save_review:{observation_id}").click().run()
            self.assertFalse(reviewer.exception or reviewer.error)
            self.assertIn("+100 XP", self.text(reviewer.success))
            discovery.run()
            self.assertFalse(discovery.exception or discovery.error)
            text = self.text(discovery.markdown)
            self.assertIn("Verified species · Mallard", text)
            self.assertIn("Suggested species · Raccoon", text)
            self.assertNotIn("Pending verification", text)
            self.assertIn("+100 XP", text)
            history = self.app(page="History").dataframe[0].value
            self.assertEqual(history["Accepted species"][0], "Mallard")
            self.assertEqual(history["Model suggestion"][0], "Raccoon")
            self.assertEqual(history["Reason"][0], "Bill and plumage")
            self.assertEqual(history["XP"][0], 100)
            collection = self.app(page="Collection")
            self.assertEqual(collection.metric[0].value, "1/25")
            self.assertIn("wq-locked'>Raccoon", self.text(collection.markdown))
            profile = self.app(page="Profile")
            self.assertEqual(profile.metric[0].value, "100")
            self.assertIn("Mallard", self.text(profile.markdown))
            real = self.app(self.env | {"WILDQUEST_MODE": "real"}, page="Profile")
            self.assertEqual(real.metric[0].value, "0")

    def test_review_requires_original_capture_and_allows_unsupported_rejection(self):
        with patch.dict(os.environ, self.env):
            at = self.app(page="Wildlife Discovery", scenario="One animal")
            at.checkbox(key="keep").uncheck().run()
            self.submit(at, discovery=True)
            observation_id = at.session_state["result:discovery"][1]["animals"][0]["outcome"]["observation_id"]
            at.button(key=f"review:discovery:{observation_id}").click().run()
            self.assertEqual(at.sidebar.radio(key="page").value, "Review")
            self.assertIn("original capture is unavailable", self.text(at.warning))
            action = at.radio(key=f"review_action:{observation_id}")
            self.assertEqual(action.options, ["Reject observation"])
            action.set_value("reject").run()
            self.assertFalse(any(widget.label == "Verified species" for widget in at.selectbox))
            at.selectbox(key=f"review_category:{observation_id}").set_value(ReviewDecision.REJECT_UNSUPPORTED).run()
            at.text_area(key=f"rejection_reason:{observation_id}").set_value("Outside the field guide").run()
            at.button(key=f"save_review:{observation_id}").click().run()
            self.assertFalse(at.exception or at.error)
            self.assertIn("Observation rejected", self.text(at.success))
            self.assertEqual(self.app(page="Profile").metric[0].value, "0")

    def test_photo_copy_failure_still_saves_the_observation(self):
        with patch("app.identification_sessions.save_photo", side_effect=OSError("disk full")):
            at = self.capture()
        self.assertIn("could not be kept (disk full)", self.text(at.info))
        self.assertIn("Pending verification", self.text(at.markdown))
        self.assertIsNone(self.app(page="History").dataframe[0].value["Photo"][0])

    def test_unreadable_database_shows_a_message_not_a_crash(self):
        (self.tmp / "demo.db").mkdir()
        with patch.dict(os.environ, self.env):
            at = AppTest.from_file(APP_PATH, default_timeout=60).run()
        self.assertFalse(at.exception, at.exception)
        self.assertIn("could not be opened or saved", self.text(at.error))

    def test_mislabeled_demo_journal_is_blocked_before_rendering_profile(self):
        self.capture()
        at = self.app(page="Profile")
        (self.tmp / "wildquest.db").write_bytes((self.tmp / "demo.db").read_bytes())
        with patch.dict(os.environ, self.env | {"WILDQUEST_MODE": "real"}):
            at.run()
        self.assertFalse(at.exception, at.exception)
        self.assertIn("journal belongs to a different identification mode", self.text(at.error))
        self.assertFalse(at.metric)

    def test_real_classifier_resource_is_reused_across_both_pages(self):
        from wildquest.detection import Detection
        from wildquest.inference.adaptive import rank_probabilities

        env = {"WILDQUEST_MODE": "real", "WILDQUEST_DATA_DIR": str(self.tmp),
               "WILDQUEST_CHECKPOINT": str(self.tmp / "test-cache.pt")}
        classifier = Mock()
        probabilities = [.01 / 24] * 25
        probabilities[17] = .99
        classifier.predict_probabilities.return_value = rank_probabilities(
            probabilities, [item.scientific_name for item in SPECIES],
        )
        with patch("app.providers.inference.load_app_classifier", return_value=classifier) as load,              patch("app.providers.inference.DetectorResource.detect",
                   return_value=[(4, Detection("animal", .9, (5, 6, 43, 41)))]) as detect:
            at = self.submit(self.app(env), env=env)
            detect.assert_not_called()
            with patch.dict(os.environ, env):
                at.sidebar.radio(key="page").set_value("Wildlife Discovery").run()
            self.submit(at, discovery=True, env=env)
            with patch.dict(os.environ, env):
                at.run()
            load.assert_called_once()
            detect.assert_called_once()
        self.assertEqual(classifier.predict_probabilities.call_count, 3)
        self.assertIn("Model accepted", self.text(at.markdown))
        self.assertIn("+100 XP", self.text(at.markdown))
        history = self.app(env, page="History").dataframe[0].value
        self.assertEqual(history["Status"][0], "Model accepted")
        self.assertIsNone(history["Reviewer"][0])
        self.assertEqual(self.app(env, page="Collection").metric[0].value, "1/25")
        profile = self.app(env, page="Profile")
        self.assertEqual(profile.metric[0].value, "100")
        self.assertIn("Model accepted", self.text(profile.caption))

    def test_discovery_upload_runs_real_adaptive_provider_and_can_be_reviewed(self):
        from wildquest.detection import Detection
        from wildquest.inference.adaptive import rank_probabilities

        env = self.env | {"WILDQUEST_MODE": "real", "WILDQUEST_CHECKPOINT": str(self.tmp / "upload.pt")}
        classifier = Mock()
        probabilities = [.0002 / 24] * 25
        probabilities[17] = .9998
        classifier.predict_probabilities.return_value = rank_probabilities(
            probabilities, [item.scientific_name for item in SPECIES],
        )
        with (patch.dict(os.environ, env),
              patch("app.providers.inference.load_app_classifier", return_value=classifier),
              patch("app.providers.inference.DetectorResource.detect",
                    return_value=[(4, Detection("animal", .823456, (5, 6, 43, 41)))]) as detect):
            at = self.app(env, page="Wildlife Discovery")
            at.radio(key="discovery_source").set_value("upload").run()
            self.assertFalse(at.camera_input)
            at.file_uploader(key="discovery_upload").upload("field.jpg", photo_bytes()).run()
            at.button(key="submit:discovery").click().run()
            self.assertFalse(at.exception or at.error)
            detect.assert_called_once()
            self.assertEqual(classifier.predict_probabilities.call_count, 2)
            entry = at.session_state["result:discovery"][1]
            animal, = entry["animals"]
            observation_id = animal["outcome"]["observation_id"]
            self.assertEqual(animal["evidence"]["source"], "fusion")
            self.assertEqual(animal["outcome"]["status"], "NEEDS_REVIEW")
            self.assertEqual(animal["outcome"]["xp_awarded"], 0)
            self.assertIn("Animal detector confidence 82.35%", self.text(at.caption))
            self.assertIn("<0.01%", at.table[0].value["Confidence"].tolist())

            reviewer = self.app(env, page="Review")
            self.assertIn("Uploaded photograph", self.text(reviewer.caption))
            reviewer.radio(key=f"review_action:{observation_id}").set_value("approve").run()
            reviewer.button(key=f"save_review:{observation_id}").click().run()
            self.assertIn("+100 XP", self.text(reviewer.success))
            row = self.app(env, page="History").dataframe[0].value.iloc[0]
            self.assertEqual(row["Photo source"], "Uploaded photograph")
            self.assertEqual(row["Accepted species"], "Raccoon")
            self.assertEqual(row["XP"], 100)

    def test_real_mode_without_classifier_explains_setup(self):
        env = {"WILDQUEST_MODE": "real", "WILDQUEST_DATA_DIR": str(self.tmp),
               "WILDQUEST_CHECKPOINT": str(self.tmp / "missing.pt")}
        at = self.submit(self.app(env), env=env)
        self.assertNotIn("Demo mode", self.text(at.info))
        self.assertIn("--mode mock", self.text(at.warning))


if __name__ == "__main__":
    unittest.main()
