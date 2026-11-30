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
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from app.config import AppConfig, load_config, local_user_id, review_threshold  # noqa: E402
from app.contracts import parse_prediction  # noqa: E402
from app.providers.inference import (ModelSetupError, RealInferenceProvider,  # noqa: E402
                                     adapt_inference_result, check_model_files, normalize_box)
from app.providers.observations import (ObservationProvider, capture_time,  # noqa: E402
                                        choose_observed_at, request_id)
from app.species import SPECIES  # noqa: E402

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
                check_model_files(config)
            self.assertIn("--mode mock", str(ctx.exception))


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


class TestObservations(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.config = REPO_ROOT / "Code/configs/gamification.json"
        self.db = self.dir / "test.db"
        self.provider = ObservationProvider(self.db, self.config, "alex")

    def record(self, provider, photo, pairs, when, **kwargs):
        return provider.record_photo(photo, animals(*pairs), when, **kwargs)

    def test_first_discovery_rerun_and_reupload_award_once(self):
        first = self.record(self.provider, "photo-a", [(17, 0.95)], NOW - timedelta(hours=1))[0]
        self.assertEqual((first["status"], first["outcome"], first["xp_awarded"]),
                         ("VERIFIED", "FIRST_DISCOVERY", 100))
        self.assertTrue(first["new_species"])
        rerun = self.record(self.provider, "photo-a", [(17, 0.95)], NOW - timedelta(hours=1))[0]
        self.assertEqual((rerun["outcome"], rerun["xp_awarded"], rerun["total_xp"]),
                         ("DUPLICATE_REQUEST", 0, 100))
        reupload = self.record(self.provider, "photo-a", [(17, 0.95)], NOW)[0]  # new time
        self.assertEqual((reupload["outcome"], reupload["xp_awarded"]), ("DUPLICATE_REQUEST", 0))
        self.assertIn("already recorded", reupload["reason"])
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

    def test_multiple_animals_and_partial_retry(self):
        first = self.record(self.provider, "pond", [(0, 0.9)], NOW)
        retry = self.record(self.provider, "pond", [(0, 0.9), (2, 0.9)], NOW)
        self.assertEqual([o["outcome"] for o in retry], ["DUPLICATE_REQUEST", "FIRST_DISCOVERY"])
        self.assertEqual(retry[-1]["total_xp"], 200)
        self.assertNotEqual(request_id("alex", "pond", 0), request_id("alex", "pond", 1))
        self.assertEqual(first[0]["total_xp"], 100)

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


@unittest.skipIf(AppTest is None, "Streamlit not installed (pip install -r app/requirements.txt)")
class TestUiStates(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.env = {"WILDQUEST_MODE": "mock", "WILDQUEST_DATA_DIR": tmp.name}
        self.tmp = Path(tmp.name)

    def app(self, env=None, page="Identify", scenario=None):
        with patch.dict(os.environ, env or self.env):
            at = AppTest.from_file(APP_PATH, default_timeout=60).run()
            if page != "Identify":
                at.sidebar.radio(key="page").set_value(page).run()
            if scenario:
                at.selectbox(key="scenario").set_value(scenario).run()
        self.assertFalse(at.exception, at.exception)
        return at

    def identify(self, at, name="photo.jpg", data=None, env=None):
        with patch.dict(os.environ, env or self.env):
            at.file_uploader[0].upload(name, data or photo_bytes(), "image/jpeg").run()
            if at.button:
                at.button[0].click().run()
        self.assertFalse(at.exception, at.exception)
        return at

    @staticmethod
    def text(elements):
        return " ".join(str(e.value) for e in elements)

    def test_start_screen_in_demo_mode(self):
        at = self.app()
        self.assertIn("Demo mode", self.text(at.info))
        self.assertIn("Upload a photo", self.text(at.info))

    def test_identify_records_once_across_reruns(self):
        at = self.identify(self.app(scenario="One animal"))
        self.assertIn("Found 1 animal", self.text(at.subheader))
        self.assertIn("Verified", self.text(at.success))
        self.assertIn("+100 XP", self.text(at.markdown))
        with patch.dict(os.environ, self.env):
            at.run()  # a Streamlit rerun must not record again
        self.assertIn("100", self.text(at.sidebar.metric))
        provider = ObservationProvider(self.tmp / "demo.db", REPO_ROOT /
                                       "Code/configs/gamification.json",
                                       json.loads((self.tmp / "profile.json").read_text())["user_id"])
        self.assertEqual(provider.summary()["observations"], 1)

    def test_multiple_and_uncertain(self):
        at = self.identify(self.app(), name="pond_multi.jpg")
        self.assertIn("Found 2 animals", self.text(at.subheader))
        self.assertEqual(len(at.table), 2)
        at = self.identify(self.app(scenario="Uncertain prediction"), data=photo_bytes((1, 2, 3)))
        self.assertIn("Needs review", self.text(at.warning))
        self.assertIn("0 XP", self.text(at.markdown))

    def test_no_animal_error_and_bad_upload_save_nothing(self):
        at = self.identify(self.app(scenario="No animal found"))
        self.assertIn("No animal found", self.text(at.warning))
        at = self.identify(self.app(scenario="Service error"), data=photo_bytes((9, 9, 9)))
        self.assertIn("did not respond", self.text(at.error))
        at = self.identify(self.app(), data=b"not an image")
        self.assertIn("could not be read", self.text(at.error))
        at = self.app(page="History")
        self.assertIn("No observations yet", self.text(at.info))

    def test_collection_and_history_show_stored_data(self):
        self.identify(self.app(scenario="One animal"))
        at = self.app(page="Collection")
        self.assertIn("100", self.text(at.metric))
        self.assertIn("✅ **Raccoon**", self.text(at.markdown))
        at = self.app(page="History")
        self.assertEqual(len(at.dataframe), 1)

    def test_real_mode_without_models_explains_setup(self):
        env = {"WILDQUEST_MODE": "real", "WILDQUEST_DATA_DIR": str(self.tmp),
               "WILDQUEST_CHECKPOINT": str(self.tmp / "missing.pt"),
               "WILDQUEST_DETECTOR_BUNDLE": str(self.tmp)}
        at = self.identify(self.app(env), env=env)
        self.assertNotIn("Demo mode", self.text(at.info))
        self.assertIn("--mode mock", self.text(at.error))

    def test_real_mode_with_fake_pipeline(self):
        env = {"WILDQUEST_MODE": "real", "WILDQUEST_DATA_DIR": str(self.tmp)}
        with patch("app.providers.inference.build_real_pipeline", return_value=FakePipeline()):
            at = self.identify(self.app(env), env=env)
        self.assertIn("Found 1 animal", self.text(at.subheader))
        self.assertIn("detected animal 2", self.text(at.warning))  # the partial failure
        self.assertIn("+100 XP", self.text(at.markdown))


if __name__ == "__main__":
    unittest.main()