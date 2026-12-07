"""Live validation of the selected adaptive model and approved development examples."""

import json
from collections import Counter
from io import BytesIO

from PIL import Image

from review import (
    DETECTOR, ROOT, InferenceTrace, compare_attempt, detector_cache, load_classifier, make_detector, read_population,
    sha256, verified_image_bytes, write_json,
)
from review_policy_replay import replay
from wildquest.evaluation.live_v2 import select_image_evidence
from wildquest.inference.adaptive import AdaptivePipeline, AdaptivePolicy


def approved_examples(standalone, adaptive, plans, output, detector, species, device):
    directory = ROOT / "outputs/cv_improvement/negatives"
    sources = json.loads((directory / "sources.json").read_text())
    report = {}
    for name, provenance in sources.items():
        path = directory / f"{name}.jpg"
        if sha256(path) != provenance["sha256"]:
            raise ValueError(f"Development example identity mismatch: {path}")
    for mode in ("full_image", "adaptive"):
        model_names = plans[mode]["policies"]
        for model in model_names:
            if mode == "adaptive" and model == adaptive[0]:
                classifier = adaptive[1]
            elif mode == "full_image" and model == standalone[0]:
                classifier = standalone[1]
            else:
                classifier, _ = load_classifier(model, device, species)
            pipeline = AdaptivePipeline(
                classifier, species, detector if mode == "adaptive" else None,
                AdaptivePolicy(**plans[mode]["policies"][model]["target_95_accuracy"]),
            )
            examples = {}
            for name, provenance in sources.items():
                with Image.open(directory / f"{name}.jpg") as image:
                    response = pipeline.predict(image, mode=mode).to_dict()
                examples[name] = {"provenance": provenance, "response": response,
                                  "image_evidence": select_image_evidence(response)}
            report[f"{mode}/{model}"] = examples
    write_json(output / "approved_examples.json", report)


def live(rows, dataset, device, run, output):
    output.mkdir(parents=True, exist_ok=False)
    plans = json.loads((run / "development/frozen.json").read_text())
    adaptive_name = plans["adaptive"]["selection"]
    standalone_name = plans["full_image"]["selection"]
    policy = AdaptivePolicy(**plans["adaptive"]["policies"][adaptive_name]["target_95_accuracy"])
    classifier, metadata = load_classifier(adaptive_name, device, dataset["species"])
    frozen_attempts = read_population(run / "population" / adaptive_name / "responses.jsonl", rows)
    detector = make_detector(DETECTOR, str(device))
    trace = InferenceTrace(detector, classifier)
    pipeline = AdaptivePipeline(trace, classifier.species, trace, policy)
    cache = detector_cache(rows, dataset)
    counters = Counter()
    max_delta = 0
    max_detector_delta = 0
    comparison = []
    with (output / "responses.jsonl").open("x") as stream:
        for i, (row, frozen) in enumerate(zip(rows, frozen_attempts, strict=True), 1):
            data = verified_image_bytes(ROOT, row)
            trace.reset()
            with Image.open(BytesIO(data)) as image:
                response = pipeline.predict(image)
            attempt = {"photo_id": row["photo_id"], "image_sha256": row["file_sha256"],
                       "response": response.to_dict(), "trace": trace.to_dict()}
            encoded = json.dumps(attempt, allow_nan=False)
            stream.write(encoded + "\n")
            # Compare the same serialized representation used for persisted responses.
            attempt = json.loads(encoded)
            # Preserve raw inference and verify deterministic policy application using the cache.
            cached = replay(frozen, classifier.species, policy, cache[row["photo_id"]])
            checks = compare_attempt(cached, attempt)
            for key, val in checks.items():
                if isinstance(val, bool):
                    counters[key] += val
            max_delta = max(max_delta, checks["selected_max_probability_delta"])
            old, new = cached["trace"]["detections"], attempt["trace"]["detections"]
            if old and new and checks["detection_ids_and_crop_boxes_exact"]:
                max_detector_delta = max(max_detector_delta, *(abs(a["confidence"] - b["confidence"])
                                         for a, b in zip(old, new, strict=True)))
            if not checks["response_exact"]:
                comparison.append({"photo_id": row["photo_id"], **checks})
            if i % 100 == 0:
                stream.flush()
                print(f"Live {adaptive_name}: {i}/{len(rows)}", flush=True)
    write_json(output / "agreement.json", {
        "photos": len(rows), "classifier": metadata, "policy": plans["adaptive"]["policies"][adaptive_name],
        "counts": dict(counters), "max_selected_probability_delta": max_delta, "max_detector_confidence_delta": max_detector_delta,
        "nonidentical": comparison,
    })
    standalone = classifier if standalone_name == adaptive_name else load_classifier(
        standalone_name, device, dataset["species"])[0]
    approved_examples((standalone_name, standalone), (adaptive_name, classifier), plans,
                      output, detector, dataset["species"], device)
