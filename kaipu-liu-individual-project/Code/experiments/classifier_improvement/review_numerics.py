"""Diagnose differing single-image and batch-32 EfficientNet rankings."""

from io import BytesIO

import numpy as np
import torch
from PIL import Image

from review import ROOT, load_classifier, read_population, verified_image_bytes, write_json


def investigate(rows, dataset, device, run, output):
    name = "efficientnet_b0_224_recipe"
    attempts = read_population(run / "population" / name / "responses.jsonl", rows)
    with np.load(run / "batch32" / name / "vectors.npz") as batch:
        batch_probs = torch.from_numpy(batch["logits"]).softmax(1).numpy()
    single = np.array([a["trace"]["classifications"][0]["probabilities"] for a in attempts])
    batch_rank = np.argsort(-batch_probs, axis=1, kind="stable")[:, :3]
    single_rank = np.argsort(-single, axis=1, kind="stable")[:, :3]
    differing = np.flatnonzero((batch_rank != single_rank).any(axis=1)).tolist()
    classifier, _ = load_classifier(name, device, dataset["species"])
    groups = {}
    for index in differing:
        start = index // 32 * 32
        groups.setdefault(start, []).append(index)
    report = []
    for start, indices in groups.items():
        tensors = []
        for row in rows[start:start + 32]:
            with Image.open(BytesIO(verified_image_bytes(ROOT, row))) as image:
                from wildquest.detection.crops import prepare_image
                tensors.append(classifier._transform(prepare_image(image)))
        batch = torch.stack(tensors)
        results = {}
        for tf32 in (True, False):
            torch.backends.cudnn.allow_tf32 = tf32
            batch_result = classifier.forward_logits(batch).softmax(1).numpy()
            for index in indices:
                local = index - start
                single_result = classifier.forward_logits(batch[local:local+1]).softmax(1)[0].numpy()
                a, b = batch_result[local], single_result
                results.setdefault(index, {})[str(tf32)] = {
                    "batch_top3": np.argsort(-a, kind="stable")[:3].tolist(),
                    "single_top3": np.argsort(-b, kind="stable")[:3].tolist(),
                    "batch_top1_margin": float(np.sort(a)[-1] - np.sort(a)[-2]),
                    "single_top1_margin": float(np.sort(b)[-1] - np.sort(b)[-2]),
                    "batch_vs_single_max_delta": float(np.abs(a - b).max()),
                    "reference_batch_max_delta": float(np.abs(batch_probs[index] - a).max()),
                    "reference_single_max_delta": float(np.abs(single[index] - b).max()),
                }
        for index, variants in results.items():
            row = rows[index]
            report.append({"photo_id": row["photo_id"], "true_class_id": int(row["class_id"]),
                           "tf32_modes": variants})
    write_json(output, {"model": name, "differing_ranked_top3": len(differing), "cases": report})
