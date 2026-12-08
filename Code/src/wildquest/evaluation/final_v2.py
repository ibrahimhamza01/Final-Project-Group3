"""Production V2 adapter for the final evaluation runner."""

import io
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from PIL import Image

from wildquest.classifier.preprocessing import IMAGENET_MEAN, IMAGENET_STD
from wildquest.detection.megadetector import read_model_bundle
from wildquest.inference.adaptive import AdaptivePipeline, AdaptivePolicy, AdaptiveResult
from wildquest.inference.model_artifacts import MANIFEST_SHA256, MAPPING_SHA256
from wildquest.inference.pipeline import InferenceError
from wildquest.inference.v2 import load_v2_classifier, load_v2_config, load_v2_detector

from .final_runner import (
    CANONICAL_MANIFEST, NLL_FLOOR, PREDICTION_FIELDS, ROOT, V2_MODES,
    FinalEvaluationError, failure_row, prediction_output, prediction_row,
    scientific_runtime, sha256_file, valid_sha256, verified_image_bytes,
)
from .live_v2 import select_image_evidence
from .predictions import MAPPING_PATH, load_species

VERSION = 3
ARCHITECTURE = "ConvNeXt-Small 384"
CHECKPOINT_SHA256 = "110f4846f6faf33284fb344cc4d7f390d80c450135b15301414e8a3c48a74e6f"
POLICIES = ROOT / "Code/experiments/classifier_improvement/results/selected_policies.json"
PRODUCTION_CONFIGS = {
    "v2_standalone": ("identification_v2.json", "7ae9fb939486abfd95c56b7f637b8d5a5a30a4439d30762990387ea2b63af057"),
    "v2_adaptive": ("inference_v2.json", "6a68a7f0e790ce8a57f7d71baa52728e2f30f491a5c301eede443b7f607b68cd"),
}
POLICIES_SHA256 = "30051bbf60114409bf7becfb45225aa533e36abb2084b943dce7585e91836d31"
SELECTION = "Exactly one accepted detection and localized evidence: select it. Otherwise select whole-image evidence."
CALIBRATION_BINS = 15
V2_PREDICTION_FIELDS = (*PREDICTION_FIELDS, "top3_class_ids", "top3_probabilities", "top3_correct",
                        "accepted", "selected_scope", "prediction_source")

PROTOCOL_FIELDS = {
    "version", "mode", "architecture", "checkpoint_sha256", "manifest_sha256",
    "class_mapping_sha256", "production_config_sha256", "selected_policies_sha256",
    "preprocessing", "confidence_policy", "primary_detection_policy", "detector", "runtime",
    "bootstrap", "classifier", "metrics", "source_sha256",
}


def validate_v2_protocol(protocol):
    if (set(protocol) != PROTOCOL_FIELDS or protocol["version"] != VERSION
            or protocol["architecture"] != ARCHITECTURE
            or protocol["primary_detection_policy"] != SELECTION
            or protocol["checkpoint_sha256"] != CHECKPOINT_SHA256
            or protocol["manifest_sha256"] != MANIFEST_SHA256
            or protocol["class_mapping_sha256"] != MAPPING_SHA256
            or protocol["selected_policies_sha256"] != POLICIES_SHA256
            or protocol["production_config_sha256"] != PRODUCTION_CONFIGS[protocol["mode"]][1]
            or not isinstance(protocol["source_sha256"], dict) or not protocol["source_sha256"]
            or not all(map(valid_sha256, protocol["source_sha256"].values()))):
        raise FinalEvaluationError("Invalid V2 final protocol identity")


def load_production_settings(config):
    if (config.resolve(config.manifest) != CANONICAL_MANIFEST
            or config.resolve(config.class_mapping) != MAPPING_PATH
            or config.checkpoint_sha256 != CHECKPOINT_SHA256
            or config.review_threshold is not None or config.batch_size != 1 or config.num_workers != 0):
        raise FinalEvaluationError("V2 requires canonical dataset, approved checkpoint and production inference settings")
    filename, expected_sha = PRODUCTION_CONFIGS[config.mode]
    path = ROOT / "Code/configs" / filename
    if sha256_file(path) != expected_sha or sha256_file(POLICIES) != POLICIES_SHA256:
        raise FinalEvaluationError("V2 production configuration or selected policies changed")
    settings = load_v2_config(path)
    if (config.resolve(config.checkpoint) != ROOT / settings["checkpoint"]
            or settings["classifier"]["checkpoint_sha256"] != CHECKPOINT_SHA256
            or settings["mode"] != V2_MODES[config.mode]):
        raise FinalEvaluationError("V2 configuration differs from the selected production mode or checkpoint")
    return settings


def v2_protocol(config, settings, manifest_sha, mapping_sha, device):
    import os
    import subprocess
    from importlib import metadata

    import torch

    runtime = scientific_runtime(config, device, batch_size=1, num_workers=0)
    for package in ("sparrow-engine-gpu", "safetensors", "scipy"):
        try:
            runtime["packages"][package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            runtime["packages"][package] = None
    runtime.update(cudnn_version=torch.backends.cudnn.version(),
                   latency="single request, decode through synchronized inference; first request included")
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        runtime["gpu_compute_capability"] = [properties.major, properties.minor]
        runtime["gpu_memory_bytes"] = properties.total_memory
        driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True, check=True, timeout=10)
        runtime["gpu_driver_versions"] = sorted(set(driver.stdout.splitlines()))
    runtime["environment_variables"].update({
        name: os.environ.get(name) for name in ("CUDA_VISIBLE_DEVICES", "OMP_DYNAMIC", "MKL_DYNAMIC")
    })
    detector = settings.get("detector")
    if detector:
        import onnxruntime

        _, model, _ = read_model_bundle((ROOT / detector["bundle"]).resolve())
        runtime["onnxruntime_providers"] = onnxruntime.get_available_providers()
        detector = {**detector, "device": str(device), "category": "animal",
                    "model_id": Path(detector["bundle"]).name,
                    "model_version": model.get("version"), "license": model.get("license"),
                    "precision": "float32 ONNX input/output, backend kernels selected by SPARROW-Engine",
                    "onnx_input_shape": [1, 3, 1280, 1280], "onnx_output_shape": [1, 300, 6]}
    sources = [*(ROOT / "Code/src/wildquest").rglob("*.py"),
               ROOT / "Code/scripts/evaluate_final_model.py",
               ROOT / "Code/scripts/compare_final_evaluations.py"]
    return {
        "version": VERSION, "mode": config.mode, "architecture": ARCHITECTURE,
        "checkpoint_sha256": CHECKPOINT_SHA256, "manifest_sha256": manifest_sha,
        "class_mapping_sha256": mapping_sha, "classifier": settings["classifier"],
        "production_config_sha256": PRODUCTION_CONFIGS[config.mode][1],
        "selected_policies_sha256": POLICIES_SHA256,
        "preprocessing": {"recipe": settings["classifier"]["preprocessing"], "input": "EXIF-oriented RGB",
                          "resize_shorter_edge": 439, "interpolation": "bicubic", "crop": [384, 384],
                          "mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
        "confidence_policy": asdict(AdaptivePolicy(**settings["policy"])),
        "primary_detection_policy": SELECTION,
        "detector": detector, "runtime": runtime,
        "bootstrap": {"resamples": config.bootstrap_resamples, "seed": config.seed,
                      "unit": "observation_uuid", "method": "image-weighted cluster percentile", "level": 0.95},
        "metrics": {"calibration_bins": CALIBRATION_BINS, "nll_floor": NLL_FLOOR,
                    "high_confidence_cutoff": config.high_confidence},
        "source_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(sources)},
    }


class EvaluationPipeline(AdaptivePipeline):
    """Record accepted detection geometry even when crop classification fails."""

    def detection_plan(self, source, *, mode="adaptive"):
        plan = super().detection_plan(source, mode=mode)
        self.detections = [
            {"index": animal.index, **asdict(animal.detection), "crop_box": animal.crop_box}
            for animal in plan.animals
        ]
        return plan

    def predict(self, image, *, mode="adaptive"):
        self.detections = []
        return super().predict(image, mode=mode)


def load_pipeline(settings, device):
    classifier = load_v2_classifier(settings, device=str(device))
    detector = load_v2_detector(settings["detector"], str(device)) if settings["mode"] == "adaptive" else None
    return (EvaluationPipeline(classifier, classifier.species, detector, AdaptivePolicy(**settings["policy"])),
            classifier.metadata)


def prediction_attempt(sample, contents, pipeline, inference_mode, *, sync=lambda: None):
    sync()
    start = perf_counter()
    try:
        image = Image.open(io.BytesIO(contents))
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        result = AdaptiveResult("error", "not_requested",
                                errors=(InferenceError("input", type(exc).__name__, str(exc)),))
        detections = []
    else:
        with image:
            try:
                result = pipeline.predict(image, mode=inference_mode)
            except (OSError, ValueError, RuntimeError) as exc:
                result = AdaptiveResult("error", "error" if inference_mode == "adaptive" else "not_requested",
                                        errors=(InferenceError("pipeline", type(exc).__name__, str(exc)),))
        detections = pipeline.detections
    sync()
    latency = (perf_counter() - start) * 1000
    response = result.to_dict()
    selected = select_image_evidence(response)
    return {
        "sample_id": sample.sample_id, "photo_id": sample.photo_id, "split": sample.split,
        "true_class_id": sample.true_class_id, "true_scientific_name": sample.scientific_name,
        "local_path": sample.local_path, "observation_uuid": sample.observation_uuid, "group": sample.group,
        "latency_ms": latency, "detections": detections,
        "selected_evidence": selected, "prediction_source": selected["source"] if selected else None,
        "accepted": bool(selected is not None and not selected["review_reasons"]),
        **response,
    }


def prediction_outcome(sample, attempt):
    selected = attempt["selected_evidence"]
    if selected is None:
        errors = attempt["errors"]
        if errors:
            first = errors[0]
            failure = failure_row(sample, first["stage"], first["message"])
            failure["error_type"] = first["error_type"]
        else:
            failure = failure_row(sample, "validation", "No selected image-level evidence")
            failure["error_type"] = "MissingEvidence"
        return [], [failure]
    ranking = selected["classification"]
    top3 = ranking["top3"]
    probabilities = ranking["probabilities"]
    ids = [p["class_id"] for p in top3]
    scores = [p["confidence"] for p in top3]
    if (len(ids) != 3 or len(set(ids)) != 3 or any(type(i) is not int or i not in range(len(probabilities))
                                                   for i in ids)
            or ranking["primary"] != top3[0]
            or scores != [probabilities[i] for i in ids]
            or scores != sorted(probabilities, reverse=True)[:3]):
        raise FinalEvaluationError(f"{sample.sample_id}: selected ranking and probabilities disagree")
    row = prediction_row(sample, ranking["probabilities"], primary_class_id=top3[0]["class_id"],
                         latency_ms=attempt["latency_ms"])
    row.update(top3_class_ids=" ".join(str(p["class_id"]) for p in top3),
               top3_probabilities=" ".join(repr(p["confidence"]) for p in top3),
               top3_correct=int(any(p["class_id"] == sample.true_class_id for p in top3)),
               accepted=int(attempt["accepted"]), selected_scope=selected["scope"],
               prediction_source=selected["source"])
    return [row], []


def write_attempts(run_dir, samples, pipeline, inference_mode, read_image, counts, *,
                   sync=lambda: None, progress=None):
    with ((run_dir / "evidence.jsonl").open("x", encoding="utf-8") as stream,
          prediction_output(run_dir, V2_PREDICTION_FIELDS) as append):
        for done, sample in enumerate(samples, start=1):
            attempt = prediction_attempt(sample, read_image(sample), pipeline, inference_mode, sync=sync)
            rows, failures = prediction_outcome(sample, attempt)
            stream.write(json.dumps(attempt, allow_nan=False) + "\n")
            stream.flush()
            append(rows, failures)
            counts["attempted"] += 1
            counts["evaluated"] += len(rows)
            counts["failed"] += len(failures)
            if progress:
                progress(done, len(samples))


def run_v2_dataset(config, run_dir, context, samples, device, progress):
    import torch

    from .final_runner import verify_frozen_protocol, verify_images, write_json

    settings = load_production_settings(config)
    if (context["manifest_sha256"] != MANIFEST_SHA256 or context["mapping_sha256"] != MAPPING_SHA256):
        raise FinalEvaluationError("V2 requires the exact frozen manifest and class mapping bytes")
    pipeline, training = load_pipeline(settings, device)
    if pipeline.species != load_species():
        raise FinalEvaluationError("V2 classifier class order differs from frozen mapping")
    protocol = v2_protocol(config, settings, context["manifest_sha256"], context["mapping_sha256"], device)
    context.update(training_metadata=training, device=device, detector=protocol["detector"], protocol=protocol)
    authorization = context["authorization"]
    context["authorization"] = authorization = verify_frozen_protocol(authorization, config, protocol)
    integrity = verify_images(samples, ROOT, authorization)
    integrity.update(manifest_sha256=context["manifest_sha256"], class_mapping_sha256=context["mapping_sha256"],
                     checkpoint_sha256=CHECKPOINT_SHA256, split=authorization.split)
    write_json(run_dir / "integrity_report.json", integrity)
    if integrity["failures"]:
        raise FinalEvaluationError(f"{len(integrity['failures'])} selected images failed integrity verification")
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)
    write_attempts(run_dir, samples, pipeline, settings["mode"],
                   lambda sample: verified_image_bytes(ROOT, sample, authorization),
                   context["counts"], sync=sync, progress=progress)
    if authorization.held_out:
        _verify_run_inputs_unchanged(config, settings, protocol)


def _verify_run_inputs_unchanged(config, settings, protocol):
    checkpoint = config.resolve(config.checkpoint)
    artifacts = {
        checkpoint: CHECKPOINT_SHA256,
        checkpoint.with_name("provenance.json"): settings["classifier"]["provenance_sha256"],
        CANONICAL_MANIFEST: MANIFEST_SHA256, MAPPING_PATH: MAPPING_SHA256,
        **{ROOT / path: digest for path, digest in protocol["source_sha256"].items()},
    }
    if detector := settings.get("detector"):
        bundle = (ROOT / detector["bundle"]).resolve()
        manifest, _, weights = read_model_bundle(bundle)
        artifacts.update({manifest: detector["manifest_sha256"],
                          bundle / "labels.txt": detector["labels_sha256"], weights: detector["onnx_sha256"]})
    if load_production_settings(config) != settings:
        raise FinalEvaluationError("Frozen inference settings changed during the run")
    for path, digest in artifacts.items():
        if sha256_file(path) != digest:
            raise FinalEvaluationError(f"Frozen artifact or source changed during the run: {path}")
