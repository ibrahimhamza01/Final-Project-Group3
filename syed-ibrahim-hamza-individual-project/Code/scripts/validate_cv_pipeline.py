#!/usr/bin/env python3
"""Run WildQuest's controlled, validation-only CV experiments."""

import argparse
import json
import os
import platform
import resource
import shlex
import subprocess
import sys
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Code/src"))

from predict_image import _check_detector_device, _device  # noqa: E402
from wildquest.detection.megadetector import MegaDetector, read_model_bundle  # noqa: E402
from wildquest.evaluation import pipeline_validation as cv  # noqa: E402
from wildquest.evaluation.reporting import write_csv  # noqa: E402


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--model-bundle", type=Path)
    parser.add_argument("--detector-device", type=_device, default="cpu")
    parser.add_argument("--classifier-device", type=_device, default="cpu")
    parser.add_argument("--config", type=Path, default=ROOT / "Code/configs/cv_validation.json")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-per-class", type=int)
    parser.add_argument("--experiment", action="append", default=[], help="Repeat to select multiple experiments")
    parser.add_argument("--examples", type=int, default=40, help="Maximum examples, from 0 to 40")
    parser.add_argument("--warmup", type=int, default=3, help="Unscored passes on the first selected photo")
    parser.add_argument("--torch-threads", type=int, default=2)
    args = parser.parse_args(argv)
    if not 0 <= args.examples <= 40 or args.warmup < 0 or args.torch_threads < 1:
        parser.error("Expected examples in [0,40], nonnegative warmup and positive torch threads")
    return args


def create_output(root, requested):
    base = root / "outputs/cv_validation"
    if base.resolve() != base:
        raise ValueError("Experiment output root must not be a symlink")
    raw = requested.absolute()
    if raw != raw.resolve() or raw.parent != base or raw.name.startswith("."):
        raise ValueError("Use a new, direct child of outputs/cv_validation without aliases")
    base.mkdir(parents=True, exist_ok=True)
    raw.mkdir(exist_ok=False)
    return raw


def artifact_path(root, path, suffix=None):
    resolved = path.resolve(strict=True)
    if resolved.is_relative_to(root / "data") or resolved.is_relative_to((root / "data").resolve()):
        raise ValueError(f"Model and configuration paths must be outside the dataset: {path}")
    if suffix and (resolved.suffix != suffix or not resolved.is_file()):
        raise ValueError(f"Expected a {suffix} file: {path}")
    return resolved


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def command_output(root, *argv):
    try:
        return subprocess.run(argv, cwd=root, check=True, capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def initialize(args, checkpoint, bundle, thresholds, metadata):
    import torch
    import torchvision
    from PIL import __version__ as pillow
    from wildquest.classifier.dataset import LEGACY_PREPROCESSING
    from wildquest.inference.classifier import EfficientNetClassifier

    torch.set_num_threads(args.torch_threads)
    metadata["software"] = {"python": platform.python_version(), "torch": torch.__version__,
                            "torchvision": torchvision.__version__, "pillow": pillow}
    metadata["hardware"] = {
        "platform": platform.platform(), "logical_cpus": os.cpu_count(),
        "cpu_model": next((line.partition(":")[2].strip()
                          for line in Path("/proc/cpuinfo").read_text().splitlines()
                          if line.startswith("model name")), None),
        "ram_bytes": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
        "torch_threads": torch.get_num_threads(),
        "cuda_available": torch.cuda.is_available(),
        "nvidia_smi": command_output(ROOT, "nvidia-smi",
                                     "--query-gpu=name,driver_version,memory.total",
                                     "--format=csv,noheader"),
    }
    devices = [args.classifier_device] + ([args.detector_device] if thresholds else [])
    if args.classifier_device.startswith("cuda:"):
        index = int(args.classifier_device.split(":")[1])
        if index >= torch.cuda.device_count():
            raise RuntimeError(f"Requested classifier device {args.classifier_device} is not visible to PyTorch")

    def sync():
        if args.classifier_device.startswith("cuda:"):
            torch.cuda.synchronize(args.classifier_device)

    start = perf_counter()
    classifier = EfficientNetClassifier(checkpoint, device=args.classifier_device)
    if classifier.preprocessing != LEGACY_PREPROCESSING:
        raise ValueError("The current CV validation protocol requires ImageNet center-crop preprocessing")
    sync()
    metadata["classifier"] = {"device": args.classifier_device, "init_ms": (perf_counter() - start) * 1000,
                              "training_metadata": classifier.training_metadata}
    detectors = {}
    if thresholds:
        import onnxruntime
        import sparrow_engine

        providers = onnxruntime.get_available_providers()
        metadata["software"].update(onnxruntime=onnxruntime.__version__, sparrow=sparrow_engine.__version__)
        metadata["onnx_providers"] = providers
        if args.detector_device.startswith("cuda:") and "CUDAExecutionProvider" not in providers:
            raise RuntimeError("CUDAExecutionProvider is unavailable. Check the detector runtime.")
        start = perf_counter()
        sparrow_engine.init(device=args.detector_device, model_dir=str(bundle.parent))
        _check_detector_device(sparrow_engine, args.detector_device)
        detectors = {threshold: MegaDetector(threshold) for threshold in thresholds}
        metadata["detector"].update(active_device=sparrow_engine.active_device(),
                                    init_ms=(perf_counter() - start) * 1000)

    def finish():
        if thresholds:
            _check_detector_device(sparrow_engine, args.detector_device)
        metadata["hardware"]["process_peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if args.classifier_device.startswith("cuda:"):
            metadata["hardware"]["torch_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(
                args.classifier_device)
        if any(device.startswith("cuda:") for device in devices):
            metadata["hardware"]["gpu_process_memory_mib_at_end"] = command_output(
                ROOT, "nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits")
            memory = metadata["hardware"]["gpu_process_memory_mib_at_end"]
            metadata["hardware"]["gpu_process_memory_mib_at_end"] = next(
                (int(line.split(",")[1]) for line in (memory or "").splitlines()
                 if line.split(",")[0].strip() == str(os.getpid())
                 and line.split(",")[1].strip().isdigit()), None)

    return classifier, detectors, sync, finish


def run(args, *, root=ROOT, runtime=initialize):
    from wildquest.evaluation.cv_validation_reports import examples, reports

    config = artifact_path(root, args.config, ".json")
    experiments = cv.load_experiments(config, args.experiment)
    thresholds = list(dict.fromkeys(e.threshold for e in experiments if e.threshold is not None))
    output = create_output(root, args.output_dir)
    metadata = {
        "schema_version": 1, "run_id": output.name, "status": "running", "split": "val",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "commit": command_output(root, "git", "rev-parse", "HEAD"),
        "dirty": bool(command_output(root, "git", "status", "--porcelain")),
        "command": shlex.join([sys.executable, *sys.argv]),
        "selection": {"seed": args.seed, "samples_per_class": args.sample_per_class,
                      "algorithm": "class ID, lexicographic photo ID, seeded shuffle and observation diversity for subsets"},
        "requested_devices": {"classifier": args.classifier_device,
                              "detector": args.detector_device if thresholds else None},
        "preprocessing": "prepare_image EXIF transpose and RGB; IMAGENET1K_V1 bicubic resize 256, center crop 224, ImageNet normalization",
        "precision": "PyTorch FP32, inference_mode, no autocast; detector precision managed by SPARROW",
        "primary": "highest confidence among usable accepted crops, then lexicographic XYXY, then raw detector index",
        "detector_reuse": "only identical thresholds within a photo; original measured latency reused",
        "timing": "perf_counter ms; excludes integrity I/O, scoring reports and serialization; blocking detector adapter includes temporary PNG; synchronized PyTorch CUDA",
        "warmup_passes": args.warmup, "example_limit": args.examples,
    }
    write_json(output / "metadata.json", metadata)
    initial = {}
    try:
        frozen = root / "Code/configs"
        paths = {name: frozen / name for name in
                 ("class_mapping.json", "dataset_manifest.csv", "dataset_manifest.sha256")}
        paths["experiment_config"] = config
        checkpoint = artifact_path(root, args.checkpoint, ".pt")
        paths["checkpoint"] = checkpoint
        bundle = None
        if thresholds:
            if args.model_bundle is None:
                raise ValueError("Crop experiments require --model-bundle")
            bundle = artifact_path(root, args.model_bundle)
            artifact_path(root, bundle / "manifest.toml", ".toml")
            manifest, model, weight = read_model_bundle(bundle)
            paths.update(detector_manifest=artifact_path(root, manifest, ".toml"),
                         detector_onnx=artifact_path(root, weight, ".onnx"),
                         detector_labels=artifact_path(root, bundle / "labels.txt", ".txt"))
            metadata["detector"] = {"bundle": str(bundle), "id": model["id"],
                                    "version": model.get("version"), "distribution": bundle.parent.name}
        rows, species, manifest_hash = cv.validation_selection(frozen, args.sample_per_class, args.seed)
        initial = {name: cv.sha256(path) for name, path in paths.items()}
        if initial["dataset_manifest.csv"] != manifest_hash:
            raise RuntimeError("Manifest changed during selection")
        metadata["artifacts"] = {name: {"path": str(path), "sha256": initial[name],
                                       "bytes": path.stat().st_size} for name, path in paths.items()}
        metadata["selection"].update(count=len(rows), photo_ids=[r["photo_id"] for r in rows])
        metadata["experiments"] = [asdict(e) for e in experiments]
        write_csv(output / "selection.csv", list(rows[0]), rows)
        write_json(output / "experiment_config.json", {"experiments": metadata["experiments"]})
        write_json(output / "metadata.json", metadata)

        classifier, detectors, sync, finish = runtime(args, checkpoint, bundle, thresholds, metadata)
        records = {e.id: [] for e in experiments}
        def attempts(row):
            return cv.attempt_photo(root, row, experiments, species, classifier, detectors,
                                    output.name, sync)

        # Warm-ups use the exact same path and the same checked sample, but never
        # enter the scored population. Keep the first pass separately observable.
        if args.warmup:
            warmup = list(attempts(rows[0]))
            write_json(output / "cold_start.json", warmup)
            for _ in range(args.warmup - 1):
                list(attempts(rows[0]))

        write_json(output / "metadata.json", metadata)
        with ExitStack() as stack:
            streams = {}
            for experiment in experiments:
                directory = output / experiment.id
                directory.mkdir()
                streams[experiment.id] = stack.enter_context(
                    (directory / "attempts.jsonl").open("x", encoding="utf-8", buffering=1))
            for index, row in enumerate(rows, 1):
                for record in attempts(row):
                    key = record["configuration"]
                    records[key].append(record)
                    streams[key].write(json.dumps(record, allow_nan=False) + "\n")
                if index == 1 or index % 25 == 0 or index == len(rows):
                    print(f"{output.name}: {index}/{len(rows)} validation photos", flush=True)

        finish()
        examples(output, root, rows, experiments, records, args.examples)
        reports(output, rows, species, experiments, records, warmup_passes=args.warmup)
        infra = {"integrity_failure", "input_failure", "detector_failure", "classifier_failure"}
        metadata["infrastructure_failures"] = sum(
            r["status"] in infra for batch in records.values() for r in batch)
        metadata["status"] = "incomplete" if metadata["infrastructure_failures"] else "complete"
    except KeyboardInterrupt:
        metadata.update(status="interrupted")
        raise
    except Exception as exc:
        metadata.update(status="failed", error=cv.error_text(exc))
        raise
    finally:
        if initial:
            final = {}
            for name, path in paths.items():
                try:
                    final[name] = cv.sha256(path)
                except OSError:
                    final[name] = None
            metadata["hashes_unchanged"] = initial == final
            if initial != final:
                metadata["changed_artifacts"] = [name for name in initial if initial[name] != final[name]]
                metadata["status"] = "integrity_changed"
        metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "metadata.json", metadata)
    print(f"{output}: {metadata['status']}", flush=True)
    return 0 if metadata["status"] == "complete" else 1


def main(argv=None):
    try:
        return run(arguments(argv))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"CV validation failed: {cv.error_text(exc)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
