"""Raw probability adapter for V2 and explicit standalone calibration."""

from __future__ import annotations

import sys
from pathlib import Path

_EXPERIMENT_DIR = Path(__file__).resolve().parent
_CODE = _EXPERIMENT_DIR.parents[1]
for _p in (str(_CODE), str(_CODE / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wildquest.inference.checkpoint_classifier import CheckpointClassifier, validate_temperature

from experiments.classifier_improvement.model.artifacts import RECEIVED


class ExperimentalClassifier(CheckpointClassifier):
    """Use the shared classifier with the received experiment artifact identities."""

    def __init__(self, checkpoint_path, *, device="cpu", temperature=None, checkpoint_sha256=None):
        super().__init__(checkpoint_path, device=device, temperature=temperature,
                         checkpoint_sha256=checkpoint_sha256, received=RECEIVED)
