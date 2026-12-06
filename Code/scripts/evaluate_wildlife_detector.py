#!/usr/bin/env python3
"""Compare fixed-prompt Grounding DINO and cached MegaDetector on matched validation photos."""

import argparse
import json
import resource
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import torch

from predict_image_v2 import ROOT, _image_path, load_config, make_detector
from wildquest.detection.grounding_dino import PROMPTS
from wildquest.evaluation.cv_validation_reports import align, dump, examples, reports, table
from wildquest.evaluation.improvement import FULL, HISTORICAL, PADDED, historical_records
from wildquest.evaluation.pipeline_validation import Experiment, attempt_photo, sha256, validation_selection
from wildquest.inference.adaptive import AdaptivePipeline, AdaptivePolicy
from wildquest.inference.classifier import EfficientNetClassifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "Code/configs/grounding_dino_evaluation.json")
    parser.add_argument("--samples", type=int, default=10, help="Photos per species. Use 0 for full validation.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--external", action="append", type=Path, default=[])
    parser.add_argument("--external-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.resume and (args.external or args.external_only):
        parser.error("Resume is available for frozen validation comparisons")
    args.output.mkdir(parents=True, exist_ok=args.resume)
    config = load_config(args.config)
    device, settings = config["device"], config["detector"]
    torch.set_num_threads(2)
    cuda = device.startswith("cuda")
    if cuda:
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    sync = (lambda: torch.cuda.synchronize(device)) if cuda else (lambda: None)
    started = perf_counter()
    detector = make_detector(settings, device)
    classifier = EfficientNetClassifier(ROOT / config["checkpoint"], device=device)
    sync()
    setup = perf_counter() - started
    if settings["kind"] == "grounding_dino":
        provenance = {**detector.provenance, "prompts": list(PROMPTS), "settings": settings,
                      "precision": "FP32", "transformers": version("transformers")}
    else:
        provenance = settings
    metadata_path = args.output / "metadata.json"
    current = {
        "status": "running", "detector": provenance, "device": device, "setup_seconds": setup,
        "checkpoint_sha256": sha256(ROOT / config["checkpoint"]),
        "software": {package: version(package) for package in ("torch", "torchvision", "pillow")},
    }
    if args.resume:
        previous = json.loads(metadata_path.read_text())
        if previous["status"] != "running" or any(
            previous[key] != current[key] for key in ("detector", "checkpoint_sha256", "device", "software")
        ):
            raise ValueError("Cannot resume an incompatible or completed detector run")
    else:
        dump(metadata_path, current)
    if args.external:
        pipeline = AdaptivePipeline(classifier, classifier.species, detector, AdaptivePolicy(**config["policy"]))
        dump(args.output / "external.json", [
            {"file": str(path), **pipeline.predict(_image_path(path)).to_dict()} for path in args.external])
    if args.external_only:
        path = args.output / "metadata.json"
        metadata = json.loads(path.read_text())
        external = json.loads((args.output / "external.json").read_text()) if args.external else []
        failed = any(record["errors"] for record in external)
        dump(path, {**metadata, "status": "incomplete" if failed else "complete"})
        return int(failed)

    full_rows, species, manifest = validation_selection(ROOT / "Code/configs")
    rows, _, _ = validation_selection(ROOT / "Code/configs", args.samples or None)
    original = historical_records(ROOT, ROOT / HISTORICAL, full_rows, species)
    if sha256(ROOT / config["checkpoint"]) != json.loads(
            (ROOT / HISTORICAL / "metadata.json").read_text())["artifacts"]["checkpoint"]["sha256"]:
        raise ValueError("Detector comparison requires the historical baseline classifier")
    full, mega, dino = (Experiment(FULL, None, 0), Experiment(PADDED, 0.20, 0.15),
                        Experiment("grounding_dino", settings["threshold"], 0.15))
    if settings["kind"] != "grounding_dino":
        raise ValueError("Matched evaluation requires Grounding DINO")
    selection = args.output / "selection.csv"
    if args.resume:
        import csv
        with selection.open(newline="") as stream:
            if list(csv.DictReader(stream)) != rows:
                raise ValueError("Cannot resume on a different photo population")
    else:
        table(selection, rows)
    records = {experiment.id: [] for experiment in (full, mega, dino)}
    for experiment in (full, mega, dino):
        (args.output / experiment.id).mkdir(exist_ok=args.resume)
    thresholds = {dino.threshold: detector}
    warmup = [next(attempt_photo(ROOT, row, [dino], species, classifier, thresholds, "warmup", sync))
              for row in [rows[0], rows[len(rows)//2], rows[-1]]]
    dump(args.output / ("warmup-resume.json" if args.resume else "warmup.json"), warmup)
    if any(r["error_stage"] for r in warmup):
        print([r["error"] for r in warmup if r["error_stage"]], file=sys.stderr)
        return 1
    attempts_path = args.output / dino.id / "attempts.jsonl"
    if args.resume and attempts_path.exists():
        with attempts_path.open("rb+") as stream:
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    stream.truncate(stream.tell() - len(line))
                    break
                record = json.loads(line)
                if (record["run_id"], record["configuration"], record["threshold"], record["padding"]) != (
                    args.output.name, dino.id, dino.threshold, dino.padding
                ):
                    raise ValueError("Incompatible cached detector attempt")
                records[dino.id].append(record)
        saved = records[dino.id]
        if [r["photo_id"] for r in saved] != [r["photo_id"] for r in rows[:len(saved)]]:
            raise ValueError("Detector resume attempts are not a prefix of the frozen inventory")
        align(rows[:len(saved)], saved)
    for row in rows:
        for experiment in (full, mega):
            records[experiment.id].append(original[experiment.id][row["photo_id"]])
    resumed_attempts = len(records[dino.id])
    with attempts_path.open("a" if args.resume else "x") as stream:
        for row in rows[resumed_attempts:]:
            record = next(attempt_photo(ROOT, row, [dino], species, classifier, thresholds, args.output.name, sync))
            records[dino.id].append(record)
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
    reports(args.output, rows, species, [full, mega, dino], records, warmup_passes=len(warmup))
    examples(args.output, ROOT, rows, [full, mega, dino], records, 30)
    metadata_path = args.output / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    errors = sum(bool(r["error_stage"]) for r in records[dino.id])
    dump(metadata_path, {**metadata, "status": "incomplete" if errors else "complete",
                        "errors": errors, "manifest_sha256": manifest,
                        "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
                        "resumed_attempts": resumed_attempts,
                        "summed_attempt_seconds": sum(r["standalone_e2e_ms"] or 0 for r in records[dino.id]) / 1000,
                        "last_invocation_seconds": perf_counter() - started})
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
