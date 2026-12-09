"""Apply frozen V2 policy to a recorded raw-response trace."""

import json

from wildquest.detection import Detection
from wildquest.inference.adaptive import AdaptivePipeline, rank_probabilities


def replay(attempt, species, policy, expected_entry):
    """Validate inputs and reapply the production evidence gate to raw vectors."""
    response = attempt["response"]
    pipeline = AdaptivePipeline(None, species, policy=policy)
    updated = []
    whole = response["whole_image"]
    localized = response["localized"]
    if tuple(response["oriented_size"] or ()) != expected_entry[0] or len(localized) != len(expected_entry[1]):
        raise ValueError("Cached response does not match the verified detector trace")
    for evidence in ([whole] if whole else []) + localized:
        box = {}
        if evidence["detection"] is not None:
            detection = evidence["detection"]
            box = {"detection": Detection(detection["category"], detection["confidence"], tuple(detection["box"])),
                   "crop_box": tuple(evidence["crop_box"]), "detection_id": evidence["detection_id"],
                   "detection_index": evidence["detection_index"]}
        raw = rank_probabilities(evidence["classification"]["probabilities"], species)
        updated.append(pipeline._evidence(raw, evidence["scope"], evidence["source"],
                                          disagreement=evidence["disagreement"], **box).to_dict())
    out_whole = updated[0] if whole else None
    out_local = updated[1:] if whole else updated
    status = response["status"]
    if status in {"ok", "abstained"}:
        status = "abstained" if all(e["review_reasons"] for e in (out_local or [out_whole])) else "ok"
    updated_response = {**response, "whole_image": out_whole, "localized": out_local, "status": status}
    return json.loads(json.dumps({**attempt, "response": updated_response}))
