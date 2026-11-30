"""Deterministic mock inference so the UI runs without model weights (demo mode).

Demo-mode observations are still recorded by the real ObservationService, in a separate
demo database, so XP and the collection behave exactly as in real mode.
"""

import hashlib
import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
SCENARIOS = ("single", "multiple", "uncertain", "no_animal", "error")
# Scenarios picked automatically from the photo; no_animal/error are chosen explicitly.
AUTO_SCENARIOS = ("single", "multiple", "uncertain")
# A filename containing one of these words forces that scenario (handy for demos and tests).
FILENAME_HINTS = {"multi": "multiple", "uncertain": "uncertain", "noanimal": "no_animal",
                  "empty": "no_animal", "error": "error"}


def _load(name):
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def choose_scenario(image_bytes: bytes, filename: str = "") -> str:
    """Same photo -> same scenario, so results are repeatable."""
    lowered = filename.lower()
    for hint, scenario in FILENAME_HINTS.items():
        if hint in lowered:
            return scenario
    digest = hashlib.sha256(image_bytes).digest()
    return AUTO_SCENARIOS[digest[0] % len(AUTO_SCENARIOS)]


class MockInferenceProvider:
    """Stands in for the detection + classification backend (issue #11)."""

    def __init__(self):
        self.responses = {k: v for k, v in _load("sample_responses.json").items()
                          if not k.startswith("_")}

    def predict(self, image_bytes: bytes, filename: str = "", scenario: str = None,
                image=None) -> dict:
        scenario = scenario or choose_scenario(image_bytes, filename)
        if scenario not in self.responses:
            raise KeyError(f"Unknown mock scenario {scenario!r}")
        return json.loads(json.dumps(self.responses[scenario]))  # independent copy