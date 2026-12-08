"""Unit tests for environment verification and repository integrity checks."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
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

    for name in (check_repo.MANIFEST, check_repo.CHECKSUM, check_repo.MAPPING):
        shutil.copyfile(REPO_ROOT / name, root / name)
    for name in ("Code/requirements.txt", "app/requirements.txt"):
        shutil.copyfile(REPO_ROOT / name, root / name)
    (root / "Code" / "configs" / "gamification.json").write_text(
        json.dumps({"review_threshold": 0.7}), encoding="utf-8"
    )
    (root / "Code" / "configs" / "train_efficientnet_b0.json").write_text(
        json.dumps({"seed": 42}), encoding="utf-8"
    )
    shutil.copyfile(REPO_ROOT / ".gitignore", root / ".gitignore")
    _git(root, "init", "-q")
    _git(root, "add", ".")


def _git(root, *args):
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


class TestEnvironmentChecks(unittest.TestCase):
    """Tests for Code/scripts/check_environment.py."""

    def test_optional_defaults_match_selected_production_artifacts(self):
        policies = (REPO_ROOT / "Code/experiments/classifier_improvement/results/selected_policies.json")
        selected = json.loads(policies.read_text())
        production = json.loads((REPO_ROOT / "Code/configs/inference_v2.json").read_text())
        self.assertEqual(check_env.DEFAULT_CHECKPOINT, selected["full_image"]["checkpoint"])
        self.assertEqual(check_env.DEFAULT_DETECTOR_BUNDLE, production["detector_bundle"])

    def test_missing_optional_artifacts_still_ok_when_deps_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_minimal_repo(root)

            fake_pkg_ok = lambda imp, dist: {
                "import_name": imp,
                "package": dist,
                "available": True,
                "version": check_env._pins(root)[dist],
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
                    "version": check_env._pins(root)[dist] if available else None,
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
            self.assertTrue(any("reproducibility.md" in err for err in report["errors"]))

    def test_missing_config_reports_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_minimal_repo(root)
            (root / "Code" / "configs" / "class_mapping.json").unlink()

            fake_pkg_ok = lambda imp, dist: {
                "import_name": imp,
                "package": dist,
                "available": True,
                "version": check_env._pins(root)[dist],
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

    def test_profile_binary_and_provider_compatibility(self):
        cpu = {"available": True, "cuda_available": False, "device_count": 0}
        gpu = {**cpu, "compiled_cuda": "13.0", "torchvision_cuda": "13.0",
               "cuda_available": True, "device_count": 1}
        ort_cpu = {"available": True, "providers": ["CPUExecutionProvider"]}
        ort_gpu = {"available": True, "providers": ["CPUExecutionProvider", "CUDAExecutionProvider"]}
        cpu_pair = dict.fromkeys(check_env.DETECTOR_PACKAGES, "cpu")
        gpu_pair = dict.fromkeys(check_env.DETECTOR_PACKAGES, "gpu")
        verify = check_env._compatibility_errors
        self.assertFalse(verify("cpu-ci", cpu, ort_cpu, cpu_pair))
        self.assertFalse(verify("gpu", gpu, ort_gpu, gpu_pair))
        self.assertTrue(verify("cpu-ci", gpu, ort_gpu, gpu_pair))
        self.assertTrue(verify("gpu", cpu, ort_cpu, cpu_pair))
        self.assertTrue(verify("gpu", gpu, ort_cpu, gpu_pair))
        self.assertTrue(verify("development", {**gpu, "torchvision_cuda": None}, ort_gpu, gpu_pair))
        self.assertTrue(verify("development", cpu, ort_cpu,
                               {"sparrow-engine": "cpu", "onnxruntime": "gpu"}))
        self.assertTrue(verify("development", cpu, ort_cpu,
                               {"sparrow-engine": "conflict", "onnxruntime": "conflict"}))

    def test_cpu_ci_requires_streamlit_numpy_and_matching_pins(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_minimal_repo(root)

            def dependency(_, name):
                return {"package": name, "available": name != "streamlit",
                        "version": "1.0" if name == "numpy" else check_env._pins(root)[name]}

            with mock.patch.object(check_env, "_get_package_status", side_effect=dependency):
                report = check_env.collect_environment_report(root, profile="cpu-ci")
            self.assertFalse(report["ok"])
            self.assertTrue(any("streamlit" in error for error in report["errors"]))
            self.assertTrue(any("numpy version" in error for error in report["errors"]))

    def test_pins_are_read_from_both_requirement_files_in_selected_repo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_minimal_repo(root)
            app_requirements = root / "app/requirements.txt"
            app_requirements.write_text("streamlit==1.2.3\n")
            pins = check_env._pins(root)
            self.assertEqual(pins["streamlit"], "1.2.3")
            self.assertIn("torch", pins)

            app_requirements.write_text("Pillow==1.2.3\n")
            with self.assertRaisesRegex(ValueError, "Conflicting pins for Pillow"):
                check_env._pins(root)
            app_requirements.unlink()
            with self.assertRaisesRegex(ValueError, "app/requirements.txt"):
                check_env._pins(root)

    def test_cpu_torchvision_can_omit_cuda_version(self):
        torch = SimpleNamespace(version=SimpleNamespace(cuda=None), tensor=mock.Mock(),
                                cuda=SimpleNamespace(is_available=lambda: False))
        vision = SimpleNamespace(version=SimpleNamespace(), ops=SimpleNamespace(nms=mock.Mock()))
        with mock.patch.dict(sys.modules, {"torch": torch, "torchvision": vision}):
            report = check_env._inspect_torch()
        self.assertIsNone(report["binary_error"])
        self.assertIsNone(report["torchvision_cuda"])
        vision.ops.nms.assert_called_once()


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

    def test_structure_requires_relocated_attributions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_minimal_repo(root)
            (root / "Code/docs/attributions.md").rename(root / "ATTRIBUTIONS.md")

            result = check_repo.check_structure_and_docs(root)

            self.assertFalse(result["ok"])
            self.assertEqual(result["missing_docs"], ["Code/docs/attributions.md"])

    def test_hygiene_flags_forbidden_artifacts_and_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_minimal_repo(root)
            (root / "Code" / "accidental.pt").write_bytes(b"weights")
            (root / "Code" / "local.db").write_bytes(b"sqlite")
            (root / "Code" / "leak.txt").write_text(
                "AKIA" + "IOSFODNN7EXAMPLE\n", encoding="utf-8"
            )
            _git(root, "add", "-f", "Code/accidental.pt", "Code/local.db")
            res = check_repo.check_repo_hygiene(root)
            self.assertFalse(res["ok"])
            joined = "\n".join(res["violations"])
            self.assertIn("accidental.pt", joined)
            self.assertIn("local.db", joined)
            self.assertIn("AWS Access Key ID", joined)

    def test_regenerated_checksum_cannot_authorize_manifest_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_minimal_repo(root)
            manifest = root / check_repo.MANIFEST
            manifest.write_bytes(manifest.read_bytes() + b"\n")
            digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
            (root / check_repo.CHECKSUM).write_text(f"{digest}  dataset_manifest.csv\n")
            _git(root, "add", ".")
            self.assertFalse(check_repo.check_manifest_integrity(root)["ok"])

    def test_consistent_relabeling_and_malformed_mapping_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_minimal_repo(root)
            path = root / check_repo.MAPPING
            mapping = json.loads(path.read_text())
            old = mapping["id_to_label"]["0"]
            mapping["id_to_label"]["0"] = "Fixture species"
            mapping["label_to_id"]["Fixture species"] = mapping["label_to_id"].pop(old)
            for value in (mapping, [], {"label_to_id": {"Species": []}}, {"id_to_label": False}):
                with self.subTest(value=type(value)):
                    path.write_text(json.dumps(value))
                    self.assertFalse(check_repo.check_class_mapping(root)["ok"])
            _git(root, "add", str(check_repo.MAPPING))
            shutil.copyfile(REPO_ROOT / check_repo.MAPPING, path)
            self.assertFalse(check_repo.check_class_mapping(root)["ok"])

    def test_discovery_and_effective_ignore_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_minimal_repo(root)
            nested = root / "Code/configs/custom"
            nested.mkdir()
            for invalid in ("{malformed", '{"value": NaN}'):
                (nested / "additional.json").write_text(invalid)
                self.assertFalse(check_repo.check_json_configs(root)["ok"])
            self.assertTrue(check_repo.check_gitignore(root)["ok"])
            with (root / ".gitignore").open("a") as stream:
                stream.write("\n!outputs/\n!outputs/run/\n!outputs/run/probe.csv\n")
            self.assertIn("outputs/run/probe.csv", check_repo.check_gitignore(root)["unignored_paths"])

    def test_tracked_generated_paths_sidecars_credentials_and_uploads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_minimal_repo(root)
            rejected = ("data/raw/images/test/00/fixture.jpg", "outputs/result.json",
                        "Code/cache.db-wal", "app/local.sqlite-shm", "Code/local.sqlite3-journal",
                        "Code/service-account-prod.json", "Code/credentials-prod.json",
                        "app/uploads/fixture.jpg", "app/fixture.webp")
            for name in (*rejected, "Code/docs/figures/approved.png"):
                dest = root / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(b"generated test fixture")
                _git(root, "add", "-f", name)
            text = "\n".join(check_repo.check_repo_hygiene(root)["violations"])
            for name in rejected:
                self.assertIn(name, text)
            self.assertNotIn("approved.png", text)

    @unittest.skipUnless(hasattr(Path, "symlink_to"), "symlinks unavailable")
    def test_symlinks_are_never_used_as_config_or_scan_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_minimal_repo(root)
            target = root / "data/raw/images/test/fixture.txt"
            target.parent.mkdir(parents=True)
            target.write_text("AKIA" + "IOSFODNN7EXAMPLE")
            (root / "Code/configs/alias.json").symlink_to(target)
            (root / "Code/alias").symlink_to(target.parent, target_is_directory=True)
            _git(root, "add", "Code/configs/alias.json")
            custom = root / "Code/configs/custom"
            custom.mkdir()
            (custom / "fixture.json").write_text("{}")
            _git(root, "add", "Code/configs/custom")
            (custom / "fixture.json").unlink()
            custom.rmdir()
            (target.parent / "fixture.json").write_text("{}")
            custom.symlink_to(target.parent, target_is_directory=True)
            (root / check_repo.MAPPING).unlink()
            (root / check_repo.MAPPING).symlink_to(target)
            read_bytes = Path.read_bytes

            def guarded_read(path):
                if path.is_symlink() or path.parent == custom or path.is_relative_to(target.parent):
                    raise AssertionError("followed alias")
                return read_bytes(path)

            with mock.patch.object(Path, "read_bytes", guarded_read):
                self.assertFalse(check_repo.check_class_mapping(root)["ok"])
                errors = check_repo.check_json_configs(root)["errors"]
                self.assertIn("Invalid or unsafe JSON: Code/configs/custom/fixture.json", errors)
            violations = "\n".join(check_repo.check_repo_hygiene(root)["violations"])
            self.assertIn("Unsafe Git entry", violations)
            self.assertNotIn("AWS Access Key ID", violations)

    def test_python_syntax_check_reports_path_without_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_minimal_repo(root)
            (root / "Code/broken.py").write_text("def broken(:")
            violations = check_repo.check_repo_hygiene(root, check_python=True)["violations"]
            self.assertEqual(violations, ["Invalid Python syntax at line 1: Code/broken.py"])


if __name__ == "__main__":
    unittest.main()
