"""Repository integrity checks for WildQuest.

Verifies frozen dataset manifest SHA-256, 25-class mapping consistency, valid
JSON configurations, expected directory structure, required documentation,
.gitignore protections, and absence of accidentally committed secrets,
databases, or large generated artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import subprocess
from pathlib import Path
from typing import Any

EXPECTED_CLASS_COUNT = 25

REQUIRED_DIRS: tuple[str, ...] = (
    "Code",
    "Code/configs",
    "Code/docs",
    "Code/scripts",
    "Code/src/wildquest",
    "Code/tests",
    "app",
    "Group-Proposal",
    "Final-Group-Project-Report",
    "Final-Group-Presentation",
)

REQUIRED_DOCS: tuple[str, ...] = (
    "README.md",
    "Code/README.md",
    "Code/docs/attributions.md",
    "Code/docs/reproducibility.md",
    "Code/docs/submission_checklist.md",
)

# Approved bytes from main at 883879bcfedae82122feb9264e7ca3b4699d04e3.
MANIFEST_SHA256 = "077add77be30fd2766e3b955b04eec3b2c7dd5f737adba50cd7b8b1474e2d9e9"
MAPPING_SHA256 = "61af9ba52a7947a55139b8b0791577b35bb22e3319896a121f1396351cb0f42a"
CONFIGS = Path("Code/configs")
MANIFEST = CONFIGS / "dataset_manifest.csv"
CHECKSUM = MANIFEST.with_suffix(".sha256")
MAPPING = CONFIGS / "class_mapping.json"

IGNORE_PROBES = (
    "data/raw/images/test/00/probe.jpg", "outputs/run/probe.csv", "Code/reports/probe.csv",
    "runs/probe.json", "weights.pt", "weights.pth", "weights.ckpt", "detector.onnx",
    "detector.onnx.data", "MDV6-probe/manifest.toml", "probe.db", "probe.sqlite",
    "probe.sqlite3", "probe.db-wal", "probe.sqlite3-shm", "probe.sqlite-journal",
    "app/uploads/probe.jpg", ".env", "credentials-dev.json", "service-account.json",
    "Code/__pycache__/probe.pyc", ".venv/bin/python",
)
GENERATED_PATHS = (
    "data/", "outputs/", "runs/", "wandb/", "checkpoints/", "Code/reports/", "_setup_once/",
    "app/uploads/", "app/photos/", "app/demo_photos/",
)
GENERATED_COMPONENTS = {".venv", "venv", "env", "__pycache__", ".pytest_cache", ".mypy_cache"}
FORBIDDEN_EXTENSIONS = {".pt", ".pth", ".ckpt", ".onnx", ".db", ".sqlite", ".sqlite3",
                        ".pem", ".key", ".p12", ".pfx", ".zip", ".pyc"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff",
                    ".gif", ".heic", ".avif", ".svg"}
# Applications currently ship no tracked image assets. Approve future assets by exact path.
APP_IMAGE_ASSETS: frozenset[str] = frozenset()
SECRET_FILENAMES = re.compile(
    r"(?:credentials?|secrets?|service[-_]account|client[-_]secret|aws[-_]credentials|"
    r"firebase[-_]adminsdk|google[-_]application[-_]credentials|token)[^/]*\.json$"
)
SQLITE_SIDECAR = re.compile(r"(?:\.(?:db|sqlite3?))?-(?:wal|shm|journal)$")

MAX_REPO_FILE_BYTES = 15 * 1024 * 1024  # 15 MiB safety threshold

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("AWS Access Key ID", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    (
        "AWS Secret Key assignment",
        re.compile(r"AWS_SECRET_ACCESS_KEY\s*=\s*['\"]?[A-Za-z0-9/+=]{20,}"),
    ),
    (
        "Private key block",
        re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    ),
)

def _git(root: Path, *args, input_bytes=None, allowed=(0,)):
    result = subprocess.run(["git", *args], cwd=root, input=input_bytes, capture_output=True)
    if result.returncode not in allowed:
        raise ValueError(f"Git command failed (exit {result.returncode})")
    return result.stdout


def _repo_entries(root: Path):
    """Read the index and non-ignored working files, without inspecting file contents."""
    if Path(os.fsdecode(_git(root, "rev-parse", "--show-toplevel").rstrip())).resolve() != root.resolve():
        raise ValueError("Expected the root of a Git working tree")
    entries = {}
    for entry in _git(root, "ls-files", "--stage", "-z").split(b"\0"):
        if entry:
            header, name = entry.split(b"\t", 1)
            mode, _, stage = header.split()
            entries[os.fsdecode(name)] = mode if stage == b"0" else b"unmerged"
    for name in _git(root, "ls-files", "--others", "--exclude-standard", "-z").split(b"\0"):
        if name:
            entries.setdefault(os.fsdecode(name), None)
    return entries


def _safe_path(root: Path, name: Path) -> Path:
    current = root
    for part in name.parts:
        current = current / part
        if stat.S_ISLNK(current.lstat().st_mode):
            raise ValueError("symbolic link")
    if not stat.S_ISREG(current.lstat().st_mode):
        raise ValueError("expected a regular file")
    return current


def _frozen_bytes(root, path, digest):
    contents = _safe_path(root, path).read_bytes()
    if hashlib.sha256(contents).hexdigest() != digest:
        raise ValueError("bytes differ from the approved frozen baseline")
    if (root / ".git").exists():
        staged = _git(root, "show", f":{path.as_posix()}")
        if hashlib.sha256(staged).hexdigest() != digest:
            raise ValueError("index bytes differ from the approved frozen baseline")
    return contents


def check_manifest_integrity(repo_root: Path) -> dict[str, Any]:
    try:
        _frozen_bytes(repo_root, MANIFEST, MANIFEST_SHA256)
        record = f"{MANIFEST_SHA256}  {MANIFEST.name}\n".encode()
        _frozen_bytes(repo_root, CHECKSUM, hashlib.sha256(record).hexdigest())
    except (ValueError, OSError) as exc:
        return {"ok": False, "error": f"Frozen manifest or checksum: {exc}"}
    return {"ok": True, "sha256": MANIFEST_SHA256}


def check_class_mapping(repo_root: Path) -> dict[str, Any]:
    try:
        # Exact bytes also pin the ID ordering and both directions of the mapping.
        _frozen_bytes(repo_root, MAPPING, MAPPING_SHA256)
    except (ValueError, OSError) as exc:
        return {"ok": False, "error": f"Frozen class mapping: {exc}"}
    return {"ok": True, "class_count": EXPECTED_CLASS_COUNT}


def _reject_json_constant(_value):
    raise ValueError("Nonstandard JSON numeric constant")


def check_json_configs(repo_root: Path, entries=None) -> dict[str, Any]:
    errors = []
    for name, mode in (entries if entries is not None else _repo_entries(repo_root)).items():
        path = Path(name)
        if path.suffix.lower() != ".json" or _forbidden(path):
            continue
        try:
            if mode in {b"120000", b"160000", b"unmerged"}:
                raise ValueError
            json.loads(_safe_path(repo_root, path).read_bytes(), parse_constant=_reject_json_constant)
        except (ValueError, OSError):
            # JSON decoder errors may embed source text. Report the path only.
            errors.append(f"Invalid or unsafe JSON: {name}")
    return {"ok": not errors, "errors": errors}


def check_structure_and_docs(repo_root: Path) -> dict[str, Any]:
    missing_dirs = [d for d in REQUIRED_DIRS if not (repo_root / d).is_dir()]
    missing_docs = []
    for name in REQUIRED_DOCS:
        try:
            _safe_path(repo_root, Path(name))
        except (OSError, ValueError):
            missing_docs.append(name)
    return {"ok": not missing_dirs and not missing_docs,
            "missing_dirs": missing_dirs, "missing_docs": missing_docs}


def check_gitignore(repo_root: Path) -> dict[str, Any]:
    try:
        _safe_path(repo_root, Path(".gitignore"))
    except (ValueError, OSError):
        return {"ok": False, "error": "Missing or unsafe .gitignore"}
    ignored = _git(repo_root, "-c", "core.excludesFile=/dev/null", "check-ignore",
                   "--no-index", "--stdin", "-z",
                   input_bytes=b"\0".join(os.fsencode(p) for p in IGNORE_PROBES) + b"\0",
                   allowed=(0, 1)).split(b"\0")
    missing = [p for p in IGNORE_PROBES if os.fsencode(p) not in ignored]
    return {"ok": not missing, "unignored_paths": missing}


def _forbidden(path: Path) -> str | None:
    name = path.name.lower()
    rel = path.as_posix()
    if rel.startswith(GENERATED_PATHS) or any(
        part in GENERATED_COMPONENTS or part.startswith(("sparrow-zoo-", "MDV6-"))
        for part in path.parts[:-1]
    ):
        return "generated artifact path"
    if (path.suffix.lower() in FORBIDDEN_EXTENSIONS or name.endswith(".onnx.data")
            or SQLITE_SIDECAR.search(name)):
        return "forbidden artifact or database file"
    if ((name == ".env" or name.startswith(".env.")) and name != ".env.example"
            or name in {"credentials", ".netrc", ".npmrc", ".pypirc", ".envrc",
                        ".git-credentials", "id_rsa", "id_ed25519", "secrets.toml"}
            or SECRET_FILENAMES.fullmatch(name)
            or any(part in {".aws", ".ssh"} for part in path.parts[:-1])):
        return "credential filename"
    if (path.suffix.lower() in IMAGE_EXTENSIONS and rel not in APP_IMAGE_ASSETS
            and not (path.parent == Path("Code/docs/figures"))):
        return "image outside approved asset locations"
    return None


def check_repo_hygiene(repo_root: Path, entries=None, *, check_python=False) -> dict[str, Any]:
    """Reject paths and Git symlink entries before opening any working file."""
    violations = []
    for name, mode in (entries if entries is not None else _repo_entries(repo_root)).items():
        path = Path(name)
        reason = _forbidden(path)
        if reason:
            violations.append(f"{reason}: {name}")
            continue
        if mode in {b"120000", b"160000", b"unmerged"}:
            violations.append(f"Unsafe Git entry (symlink, submodule, or unresolved merge): {name}")
            continue
        try:
            safe = _safe_path(repo_root, path)
            size = safe.stat().st_size
            if size > MAX_REPO_FILE_BYTES:
                violations.append(f"Oversized file (>15 MiB): {name}")
                continue
            if check_python and path.suffix == ".py":
                compile(safe.read_bytes(), name, "exec")
            if size <= 1024 * 1024 and path.suffix.lower() not in IMAGE_EXTENSIONS:
                try:
                    content = safe.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    continue
                for label, pattern in SECRET_PATTERNS:
                    if pattern.search(content):
                        violations.append(f"Potential {label} found in {name}")
        except SyntaxError as exc:
            violations.append(f"Invalid Python syntax at line {exc.lineno}: {name}")
        except (OSError, ValueError):
            violations.append(f"Missing or unsafe working file: {name}")
    return {"ok": not violations, "violations": violations}


def run_repository_checks(repo_root: Path, *, check_python=False) -> dict[str, Any]:
    """Run all repository integrity checks and aggregate results."""
    repo_root = repo_root.resolve()
    try:
        entries = _repo_entries(repo_root)
    except (ValueError, OSError) as exc:
        return {"ok": False, "repo_root": str(repo_root),
                "checks": {"git": {"ok": False, "error": str(exc)}}}
    checks = {
        "manifest_integrity": check_manifest_integrity(repo_root),
        "class_mapping": check_class_mapping(repo_root),
        "json_configs": check_json_configs(repo_root, entries),
        "structure_and_docs": check_structure_and_docs(repo_root),
        "gitignore": check_gitignore(repo_root),
        "repo_hygiene": check_repo_hygiene(repo_root, entries, check_python=check_python),
    }
    ok = all(item["ok"] for item in checks.values())
    return {"ok": ok, "repo_root": str(repo_root), "checks": checks}


def format_results(results: dict[str, Any]) -> str:
    """Format repository check results for terminal output."""
    lines = [f"Repository root: {results['repo_root']}"]
    for name, detail in results["checks"].items():
        status = "PASS" if detail["ok"] else "FAIL"
        lines.append(f"  [{status}] {name}")
        if not detail["ok"]:
            lines.append(f"         {json.dumps(detail)}")
    return os.linesep.join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify WildQuest repository structure, configs, and hygiene."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Path to the repository root.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print check results as JSON.",
    )
    parser.add_argument("--check-python", action="store_true", help="Compile repository Python in memory")
    args = parser.parse_args(argv)

    results = run_repository_checks(args.repo_root, check_python=args.check_python)
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print(format_results(results))
    return 0 if results["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
