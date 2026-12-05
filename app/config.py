"""Runtime settings for the WildQuest app (issue #19).

Every setting has a default and can be overridden with an environment variable,
or with command-line options after ``--`` when starting Streamlit:

    streamlit run app/streamlit_app.py                 # real mode (default)
    streamlit run app/streamlit_app.py -- --mode mock  # clearly labelled demo mode

Runtime files (databases, saved photos, the local profile) default to
``outputs/app/``, which Git ignores.
"""

import argparse
import json
import os
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from app import REPO_ROOT

MODES = ("real", "mock")
ENV_PREFIX = "WILDQUEST_"


@dataclass(frozen=True)
class AppConfig:
    mode: str = "real"
    checkpoint: Path = REPO_ROOT / "outputs/baselines/efficientnet_b0_v1/best.pt"
    detector_bundle: Path = REPO_ROOT / "outputs/detection/models/sparrow-zoo-0.33.0/MDV6-yolov10-e"
    detector_device: str = "cpu"
    classifier_device: str = "cpu"
    detector_threshold: float = 0.20
    gamification_config: Path = REPO_ROOT / "Code/configs/gamification.json"
    data_dir: Path = REPO_ROOT / "outputs/app"

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if not 0.0 <= self.detector_threshold <= 1.0:
            raise ValueError("detector_threshold must be between 0 and 1")

    @property
    def is_mock(self) -> bool:
        return self.mode == "mock"

    @property
    def inference_provenance(self) -> dict:
        if self.is_mock:
            return {"provider": "mock"}
        return {"provider": "megadetector-v6+efficientnet-b0", "checkpoint": str(self.checkpoint),
                "detector_bundle": str(self.detector_bundle), "detector_device": self.detector_device,
                "classifier_device": self.classifier_device, "detector_threshold": self.detector_threshold}

    @property
    def db_path(self) -> Path:
        # Demo-mode observations live in their own database so they never mix with real ones.
        return self.data_dir / ("demo.db" if self.is_mock else "wildquest.db")

    @property
    def photo_dir(self) -> Path:
        return self.data_dir / ("demo_photos" if self.is_mock else "photos")

    @property
    def profile_path(self) -> Path:
        return self.data_dir / "profile.json"


_FIELDS = {
    "mode": str, "checkpoint": Path, "detector_bundle": Path, "detector_device": str,
    "classifier_device": str, "detector_threshold": float, "gamification_config": Path,
    "data_dir": Path,
}


def load_config(argv=None, environ=None) -> AppConfig:
    """Defaults, then WILDQUEST_* environment variables, then command-line options."""
    environ = os.environ if environ is None else environ
    values = {}
    for name, kind in _FIELDS.items():
        raw = environ.get(ENV_PREFIX + name.upper())
        if raw:
            values[name] = kind(raw)

    parser = argparse.ArgumentParser(prog="streamlit run app/streamlit_app.py --",
                                     description="WildQuest app settings")
    for name, kind in _FIELDS.items():
        parser.add_argument("--" + name.replace("_", "-"), type=kind, dest=name)
    args, _ = parser.parse_known_args(argv)
    values.update({k: v for k, v in vars(args).items() if v is not None})

    for name in ("checkpoint", "detector_bundle", "gamification_config", "data_dir"):
        if name in values and not values[name].is_absolute():
            values[name] = REPO_ROOT / values[name]
    return AppConfig(**values)


def review_threshold(config: AppConfig) -> float:
    """The NEEDS_REVIEW threshold, read from the one shared gamification config."""
    from wildquest.gamification import GamificationConfig

    return GamificationConfig.load(config.gamification_config).review_threshold


def local_user_id(config: AppConfig) -> str:
    """A stable local profile ID, created once and kept in outputs/app/profile.json."""
    path = config.profile_path
    if user_id := _read_user_id(path):
        return user_id
    user_id = f"local-{uuid.uuid4().hex[:12]}"
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        candidate = Path(directory) / path.name
        candidate.write_text(json.dumps({"user_id": user_id,
                                         "created_at": datetime.now(timezone.utc).isoformat()},
                                        indent=2) + "\n", encoding="utf-8")
        try:
            # Publish the complete profile without replacing another worker's profile.
            path.hardlink_to(candidate)
        except FileExistsError:
            if existing := _read_user_id(path):
                return existing
            candidate.replace(path)
    return user_id


def _read_user_id(path):
    try:
        profile = json.loads(path.read_text(encoding="utf-8"))
        user_id = profile.get("user_id") if isinstance(profile, dict) else None
        if isinstance(user_id, str) and user_id.strip():
            return user_id
    except (OSError, ValueError):
        pass
