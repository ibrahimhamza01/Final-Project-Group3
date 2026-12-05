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
    "CONTRIBUTING.md",
    "ATTRIBUTIONS.md",
    "Code/docs/reproducibility.md",
    "Code/docs/submission_checklist.md",
)

JSON_CONFIG_FILES: tuple[str, ...] = (
    "Code/configs/class_mapping.json",
    "Code/configs/gamification.json",
    "Code/configs/train_efficientnet_b0.json",
)

REQUIRED_GITIGNORE_PATTERNS: tuple[str, ...] = (
    "data/",
    "outputs/",
    "*.pt",
    "*.pth",
    "*.ckpt",
    "*.onnx",
    "*.db",
    "*.sqlite",
    ".env",
)

FORBIDDEN_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pt",
        ".pth",
        ".ckpt",
        ".onnx",
        ".db",
        ".sqlite",
        ".sqlite3",
        ".pem",
        ".key",
        ".zip",
    }
)

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
)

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

SKIP_SCAN_DIRS: frozenset[str] = frozenset(
    {".git", ".venv", "venv", "env", "__pycache__", "data", "outputs", "runs"}
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_manifest_integrity(repo_root: Path) -> dict[str, Any]:
    """Verify dataset_manifest.csv matches dataset_manifest.sha256."""
    csv_path = repo_root / "Code" / "configs" / "dataset_manifest.csv"
    sha_path = repo_root / "Code" / "configs" / "dataset_manifest.sha256"

    if not csv_path.is_file() or not sha_path.is_file():
        return {
            "ok": False,
            "error": "Missing dataset_manifest.csv or dataset_manifest.sha256.",
        }

    sha_text = sha_path.read_text(encoding="utf-8").strip()
    expected_hash = sha_text.split()[0].lower() if sha_text else ""
    actual_hash = _sha256_file(csv_path).lower()

    if not expected_hash or actual_hash != expected_hash:
        return {
            "ok": False,
            "expected": expected_hash,
            "actual": actual_hash,
            "error": "dataset_manifest.csv SHA-256 does not match dataset_manifest.sha256.",
        }

    return {"ok": True, "sha256": actual_hash}


def check_class_mapping(repo_root: Path) -> dict[str, Any]:
    """Verify frozen 25-class mapping has bijective 0..24 IDs."""
    mapping_path = repo_root / "Code" / "configs" / "class_mapping.json"
    if not mapping_path.is_file():
        return {"ok": False, "error": "Missing Code/configs/class_mapping.json."}

    try:
        data = json.loads(mapping_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {"ok": False, "error": f"Invalid class_mapping.json: {exc}"}

    label_to_id = data.get("label_to_id")
    id_to_label = data.get("id_to_label")
    if not isinstance(label_to_id, dict) or not isinstance(id_to_label, dict):
        return {
            "ok": False,
            "error": "class_mapping.json must contain 'label_to_id' and 'id_to_label' dicts.",
        }

    if len(label_to_id) != EXPECTED_CLASS_COUNT or len(id_to_label) != EXPECTED_CLASS_COUNT:
        return {
            "ok": False,
            "error": (
                f"Expected {EXPECTED_CLASS_COUNT} classes, found "
                f"{len(label_to_id)} label_to_id / {len(id_to_label)} id_to_label."
            ),
        }

    expected_ids = set(range(EXPECTED_CLASS_COUNT))
    actual_ids = set(label_to_id.values())
    if actual_ids != expected_ids:
        return {
            "ok": False,
            "error": f"Class IDs must cover 0..{EXPECTED_CLASS_COUNT - 1}.",
        }

    for label, cid in label_to_id.items():
        if id_to_label.get(str(cid)) != label:
            return {
                "ok": False,
                "error": f"Inconsistent mapping for label '{label}' / id '{cid}'.",
            }

    return {"ok": True, "class_count": len(label_to_id)}


def check_json_configs(repo_root: Path) -> dict[str, Any]:
    """Verify all JSON config files parse cleanly."""
    errors: list[str] = []
    for rel_path in JSON_CONFIG_FILES:
        path = repo_root / rel_path
        if not path.is_file():
            errors.append(f"Missing config file: {rel_path}")
            continue
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid JSON in {rel_path}: {exc}")
    return {"ok": len(errors) == 0, "errors": errors}


def check_structure_and_docs(repo_root: Path) -> dict[str, Any]:
    """Verify required directories and documentation files exist."""
    missing_dirs = [d for d in REQUIRED_DIRS if not (repo_root / d).is_dir()]
    missing_docs = [f for f in REQUIRED_DOCS if not (repo_root / f).is_file()]
    return {
        "ok": not missing_dirs and not missing_docs,
        "missing_dirs": missing_dirs,
        "missing_docs": missing_docs,
    }


def check_gitignore(repo_root: Path) -> dict[str, Any]:
    """Verify .gitignore contains required exclusion patterns."""
    gitignore_path = repo_root / ".gitignore"
    if not gitignore_path.is_file():
        return {"ok": False, "missing_patterns": list(REQUIRED_GITIGNORE_PATTERNS)}

    lines = {
        line.strip()
        for line in gitignore_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    missing = [p for p in REQUIRED_GITIGNORE_PATTERNS if p not in lines]
    return {"ok": len(missing) == 0, "missing_patterns": missing}


def _iter_repo_files(repo_root: Path) -> list[Path]:
    """Return tracked files when inside a git repo, otherwise walk non-ignored dirs."""
    if (repo_root / ".git").exists():
        try:
            proc = subprocess.run(
                ["git", "ls-files", "-z"],
                cwd=repo_root,
                capture_output=True,
                check=True,
            )
            rel_paths = [
                p for p in proc.stdout.decode("utf-8", errors="replace").split("\0") if p
            ]
            return [repo_root / rel for rel in rel_paths if (repo_root / rel).is_file()]
        except Exception:  # noqa: BLE001
            pass

    collected: list[Path] = []
    for root, dirs, files in os.walk(repo_root):
        dirs[:] = [d for d in dirs if d not in SKIP_SCAN_DIRS]
        for filename in files:
            collected.append(Path(root) / filename)
    return collected


def check_repo_hygiene(repo_root: Path) -> dict[str, Any]:
    """Scan repository files for forbidden artifacts, raw photos, or secrets."""
    violations: list[str] = []
    for path in _iter_repo_files(repo_root):
        rel = path.relative_to(repo_root).as_posix()
        suffix = path.suffix.lower()

        if path.name == ".env" or (
            path.name.startswith(".env.") and path.name != ".env.example"
        ):
            violations.append(f"Secret environment file present: {rel}")
            continue

        if suffix in FORBIDDEN_EXTENSIONS:
            violations.append(f"Forbidden artifact/database extension ({suffix}): {rel}")
            continue

        if suffix in IMAGE_EXTENSIONS and not rel.startswith(("Code/docs/", "app/")):
            violations.append(f"Unexpected image file outside docs/app: {rel}")

        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size > MAX_REPO_FILE_BYTES:
            violations.append(
                f"Oversized file ({size // (1024 * 1024)} MiB > 15 MiB): {rel}"
            )
            continue

        # Only scan reasonably sized text files for accidental credentials
        if size <= 1024 * 1024 and suffix not in IMAGE_EXTENSIONS:
            try:
                content = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            for label, pattern in SECRET_PATTERNS:
                if pattern.search(content):
                    violations.append(f"Potential {label} found in {rel}")

    return {"ok": len(violations) == 0, "violations": violations}


def run_repository_checks(repo_root: Path) -> dict[str, Any]:
    """Run all repository integrity checks and aggregate results."""
    repo_root = repo_root.resolve()
    checks = {
        "manifest_integrity": check_manifest_integrity(repo_root),
        "class_mapping": check_class_mapping(repo_root),
        "json_configs": check_json_configs(repo_root),
        "structure_and_docs": check_structure_and_docs(repo_root),
        "gitignore": check_gitignore(repo_root),
        "repo_hygiene": check_repo_hygiene(repo_root),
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
    args = parser.parse_args(argv)

    results = run_repository_checks(args.repo_root)
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print(format_results(results))
    return 0 if results["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
