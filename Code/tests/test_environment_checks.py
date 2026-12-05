"""Unit tests for environment verification and repository integrity checks."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script_module(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check_env = _load_script_module("check_environment", "Code/scripts/check_environment.py")
check_repo = _load_script_module("check_repository", "Code/scripts/check_repository.py")


def _build_minimal_repo(root: Path) -> None:
    """Create a minimal valid WildQuest repo layout in a temp directory."""
    for d in check_repo.REQUIRED_DIRS:
        (root / d).mkdir(parents=True, exist_ok=True)
    for doc in check_repo.REQUIRED_DOCS:
        doc_path = root / doc
        doc_path.parent.mkdir(parents=True, exist_ok=True)
        doc_path.write_text("# Doc\n", encoding="utf-8")

    manifest_bytes = b"image_id,split,label\n1,train,0\n"
    manifest_csv = root / "Code" / "configs" / "dataset_manifest.csv"
    manifest_csv.write_bytes(manifest_bytes)
    digest = hashlib.sha256(manifest_bytes).hexdigest()
    (root / "Code" / "configs" / "dataset_manifest.sha256").write_text(
        f"{digest}  dataset_manifest.csv\n", encoding="utf-8"
    )

    label_to_id = {f"Species_{i}": i for i in range(25)}
    id_to_label = {str(i): f"Species_{i}" for i in range(25)}
    (root / "Code" / "configs" / "class_mapping.json").write_text(
        json.dumps({"label_to_id": label_to_id, "id_to_label": id_to_label}),
        encoding="utf-8",
    )
    (root / "Code" / "configs" / "gamification.json").write_text(
        json.dumps({"review_threshold": 0.7}), encoding="utf-8"
    )
    (root / "Code" / "configs" / "train_efficientnet_b0.json").write_text(
        json.dumps({"seed": 42}), encoding="utf-8"
    )
    (root / ".gitignore").write_text(
        "\n".join(check_repo.REQUIRED_GITIGNORE_PATTERNS) + "\n", encoding="utf-8"
    )


class TestEnvironmentChecks(unittest.TestCase):
    """Tests for Code/scripts/check_environment.py."""

    def test_missing_optional_artifacts_still_ok_when_deps_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_minimal_repo(root)

            fake_pkg_ok = lambda imp, dist: {
                "import_name": imp,
                "package": dist,
                "available": True,
                "version": "1.0.0",
                "error": None,
            }
            with (
                mock.patch.object(check_env, "_get_package_status", side_effect=fake_pkg_ok),
                mock.patch.object(
                    check_env,
                    "_inspect_torch",
                    return_value={
                        "available": True,
                        "version": "2.13.0",
                        "cuda_available": False,
                        "device_count": 0,
                        "devices": [],
                        "error": None,
                    },
                ),
                mock.patch.object(
                    check_env,
                    "_inspect_onnxruntime",
                    return_value={
                        "available": True,
                        "version": "1.25.1",
                        "providers": ["CPUExecutionProvider"],
                        "error": None,
                    },
                ),
            ):
                report = check_env.collect_environment_report(root)

            self.assertTrue(report["ok"])
            self.assertEqual(report["errors"], [])
            self.assertFalse(report["optional_artifacts"]["classifier_checkpoint"]["available"])
            self.assertFalse(report["optional_artifacts"]["detector_bundle"]["available"])
            self.assertFalse(report["optional_artifacts"]["dataset_directory"]["available"])

    def test_missing_mandatory_dependency_reports_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_minimal_repo(root)

            def fake_pkg(imp: str, dist: str):
                available = imp != "torch"
                return {
                    "import_name": imp,
                    "package": dist,
                    "available": available,
                    "version": "1.0.0" if available else None,
                    "error": None if available else "ModuleNotFoundError: No module named 'torch'",
                }

            with (
                mock.patch.object(check_env, "_get_package_status", side_effect=fake_pkg),
                mock.patch.object(
                    check_env,
                    "_inspect_torch",
                    return_value={
                        "available": False,
                        "version": None,
                        "cuda_available": False,
                        "device_count": 0,
                        "devices": [],
                        "error": "ModuleNotFoundError",
                    },
                ),
                mock.patch.object(
                    check_env,
                    "_inspect_onnxruntime",
                    return_value={
                        "available": True,
                        "version": "1.25.1",
                        "providers": ["CPUExecutionProvider"],
                        "error": None,
                    },
                ),
            ):
                report = check_env.collect_environment_report(root)

            self.assertFalse(report["ok"])
            self.assertTrue(any("torch" in err for err in report["errors"]))
            self.assertTrue(any("Code/requirements.txt" in err for err in report["errors"]))

    def test_missing_config_reports_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_minimal_repo(root)
            (root / "Code" / "configs" / "class_mapping.json").unlink()

            fake_pkg_ok = lambda imp, dist: {
                "import_name": imp,
                "package": dist,
                "available": True,
                "version": "1.0.0",
                "error": None,
            }
            with (
                mock.patch.object(check_env, "_get_package_status", side_effect=fake_pkg_ok),
                mock.patch.object(check_env, "_inspect_torch", return_value={"available": True, "version": "2.13.0", "cuda_available": False, "device_count": 0, "devices": [], "error": None}),
                mock.patch.object(check_env, "_inspect_onnxruntime", return_value={"available": True, "version": "1.25.1", "providers": ["CPUExecutionProvider"], "error": None}),
            ):
                report = check_env.collect_environment_report(root)

            self.assertFalse(report["ok"])
            self.assertFalse(report["configs"]["class_mapping"])


class TestRepositoryChecks(unittest.TestCase):
    """Tests for Code/scripts/check_repository.py."""

    def test_real_repo_frozen_configs_are_valid(self) -> None:
        self.assertTrue(check_repo.check_manifest_integrity(REPO_ROOT)["ok"])
        self.assertTrue(check_repo.check_class_mapping(REPO_ROOT)["ok"])
        self.assertTrue(check_repo.check_json_configs(REPO_ROOT)["ok"])

    def test_minimal_repo_passes_all_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_minimal_repo(root)
            results = check_repo.run_repository_checks(root)
            self.assertTrue(results["ok"], results)

    def test_tampered_manifest_fails_sha256_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_minimal_repo(root)
            (root / "Code" / "configs" / "dataset_manifest.csv").write_text(
                "tampered,content\n", encoding="utf-8"
            )
            res = check_repo.check_manifest_integrity(root)
            self.assertFalse(res["ok"])

    def test_invalid_class_mapping_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_minimal_repo(root)
            (root / "Code" / "configs" / "class_mapping.json").write_text(
                json.dumps({"label_to_id": {"OnlyOne": 0}, "id_to_label": {"0": "OnlyOne"}}),
                encoding="utf-8",
            )
            res = check_repo.check_class_mapping(root)
            self.assertFalse(res["ok"])

    def test_invalid_json_config_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_minimal_repo(root)
            (root / "Code" / "configs" / "gamification.json").write_text(
                "{bad json", encoding="utf-8"
            )
            res = check_repo.check_json_configs(root)
            self.assertFalse(res["ok"])

    def test_missing_required_dir_fails_structure_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_minimal_repo(root)
            shutil.rmtree(root / "Final-Group-Presentation")
            res = check_repo.check_structure_and_docs(root)
            self.assertFalse(res["ok"])
            self.assertIn("Final-Group-Presentation", res["missing_dirs"])

    def test_hygiene_flags_forbidden_artifacts_and_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_minimal_repo(root)
            (root / "Code" / "accidental.pt").write_bytes(b"weights")
            (root / "Code" / "local.db").write_bytes(b"sqlite")
            (root / "Code" / "leak.txt").write_text(
                "AKIA" + "IOSFODNN7EXAMPLE\n", encoding="utf-8"
            )
            res = check_repo.check_repo_hygiene(root)
            self.assertFalse(res["ok"])
            joined = "\n".join(res["violations"])
            self.assertIn("accidental.pt", joined)
            self.assertIn("local.db", joined)
            self.assertIn("AWS Access Key ID", joined)


if __name__ == "__main__":
    unittest.main()
