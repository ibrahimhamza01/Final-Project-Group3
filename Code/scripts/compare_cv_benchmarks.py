#!/usr/bin/env python3
"""Compare two completed, matched CPU and CUDA CV validation benchmarks."""

import argparse
import csv
import json
import sys
from pathlib import Path

from validate_cv_pipeline import ROOT, create_output, write_json
from wildquest.evaluation.cv_validation_figures import bars
from wildquest.evaluation.cv_validation_reports import TIMING_COLUMNS, table

INPUT_HASHES = ("dataset_manifest.csv", "class_mapping.json", "checkpoint", "detector_onnx",
                "detector_manifest", "detector_labels")


def read_benchmark(path, root=ROOT):
    base = root / "outputs/cv_validation"
    path = path.absolute()
    if path.parent != base or path.resolve(strict=True) != path:
        raise ValueError("Benchmark must be an existing unaliased run under outputs/cv_validation")

    def report(name):
        file = path / name
        if file.resolve(strict=True) != file:
            raise ValueError(f"Benchmark report cannot be an alias: {file}")
        return file

    metadata = json.loads(report("metadata.json").read_text())
    with report("latency_summary.csv").open(newline="", encoding="utf-8") as stream:
        timings = list(csv.DictReader(stream))
    return metadata, timings


def matched_latency(cpu, gpu):
    """Verify comparison denominators and return the original per-stage statistics."""
    for label, data in (("cpu", cpu), ("cuda", gpu)):
        meta, timings = data
        if (meta["status"] != "complete" or not meta["hashes_unchanged"]
                or meta["split"] != "val" or len(meta["experiments"]) != 1
                or meta["experiments"][0]["threshold"] is None or not meta["warmup_passes"]):
            raise ValueError("Both inputs must be complete warmed-up standalone crop experiments")
        devices = (meta["classifier"]["device"], meta["detector"]["active_device"])
        if any(device.split(":")[0] != label for device in devices):
            raise ValueError(f"Expected classifier and detector on {label}")
        if ([r["component"] for r in timings] != list(TIMING_COLUMNS)
                or any(r["configuration"] != meta["experiments"][0]["id"] for r in timings)
                or int(timings[-1]["n"]) != meta["selection"]["count"]):
            raise ValueError("Standalone latency rows do not reconcile with the run metadata")
    cpu_meta, gpu_meta = cpu[0], gpu[0]
    if (any(cpu_meta[key] != gpu_meta[key] for key in ("selection", "experiments", "warmup_passes"))
            or cpu_meta["hardware"]["torch_threads"] != gpu_meta["hardware"]["torch_threads"]
            or any(cpu_meta["artifacts"][key]["sha256"] != gpu_meta["artifacts"][key]["sha256"]
                   for key in INPUT_HASHES)):
        raise ValueError("Benchmarks differ in photo selection, experiment, warm-up, threads or frozen artifacts")

    return [{"device": name, "run_id": data[0]["run_id"], **row}
            for name, data in (("cpu", cpu), ("cuda", gpu)) for row in data[1]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("--cpu-run", "--gpu-run", "--output-dir"):
        parser.add_argument(option, required=True, type=Path)
    args = parser.parse_args()
    try:
        cpu, gpu = read_benchmark(args.cpu_run), read_benchmark(args.gpu_run)
        rows = matched_latency(cpu, gpu)
        directory = create_output(ROOT, args.output_dir)
        metadata = {"status": "running", "source_runs": [cpu[0]["run_id"], gpu[0]["run_id"]]}
        write_json(directory / "metadata.json", metadata)
        table(directory / "latency_comparison.csv", rows)
        components = ("prepare_ms", "detector_ms", "crop_ms", "classifier_ms", "standalone_e2e_ms")
        by_stage = {(row["device"], row["component"]): row for row in rows}
        for statistic in ("median", "p95"):
            series = {
                device.upper(): [
                    float(value) if value else None
                    for value in (by_stage[device, component][statistic] for component in components)
                ]
                for device in ("cpu", "cuda")
            }
            bars(directory, f"latency_{statistic}",
                 ["Preparation", "Detector", "Crop", "Classifier", "End to end"], series,
                 f"Validation runtime • {cpu[0]['experiments'][0]['id']}", f"{statistic.title()} milliseconds")
        metadata["status"] = "complete"
        write_json(directory / "metadata.json", metadata)
    except (KeyError, OSError, ValueError) as exc:
        print(f"Benchmark comparison failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
