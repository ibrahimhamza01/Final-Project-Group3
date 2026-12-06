#!/usr/bin/env python3
"""Download the pinned safetensors-only Grounding DINO snapshot into ignored outputs."""

import argparse
from pathlib import Path

from predict_image_v2 import ROOT
from wildquest.detection.grounding_dino import MODEL_FILES, REPOSITORY, REVISION
from wildquest.evaluation.cv_validation_reports import dump
from wildquest.evaluation.pipeline_validation import sha256


def main():
    from huggingface_hub import snapshot_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/cv_improvement/grounding-dino-tiny")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "outputs/cv_improvement"):
        raise ValueError("Use a snapshot directory below outputs/cv_improvement")
    snapshot_download(repo_id=REPOSITORY, revision=REVISION, local_dir=output,
                      allow_patterns=[*MODEL_FILES, "README.md"])
    dump(output / "provenance.json", {
        "repository": REPOSITORY, "revision": REVISION, "license": "Apache-2.0",
        "sha256": {name: sha256(output / name) for name in (*MODEL_FILES, "README.md")},
    })


if __name__ == "__main__":
    main()
