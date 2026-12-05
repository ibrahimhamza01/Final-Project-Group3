"""Resume a photo submission from its durable detection plan and observation events."""

import json
from dataclasses import asdict
from functools import cache

from app.contracts import ResponseError, parse_prediction
from app.identification_store import IdentificationStore
from app.mock_data import choose_scenario
from app.photos import save_photo
from app.providers.inference import describe_failure, normalize_box
from app.providers.observations import StorageError, capture_time, choose_observed_at, photo_fingerprint, utc_now
from app.species import SPECIES
from wildquest.detection import Detection
from wildquest.detection.crops import is_valid_pixel_box
from wildquest.observations import ObservationError, RequestConflictError
from wildquest.observations.models import ObservationEvent, from_utc_text, to_utc_text


def run_identification(inference, observations, data, image, filename, scenario=None,
                       latitude=None, longitude=None, photo_dir=None, *,
                       keep_photo=None, provenance=None):
    """Process or restore the oriented upload using a provider or a lazy provider factory."""
    is_mock = observations.is_mock
    fingerprint = photo_fingerprint(data)
    scope = f"mock:{scenario or 'auto'}" if is_mock else "real"
    legacy = photo_fingerprint(data + (scenario or "auto").encode()) if is_mock else fingerprint
    provenance = {"mode": "mock" if is_mock else "real", **(provenance or {})}
    if is_mock:
        provenance["scenario"] = scenario or choose_scenario(data, filename)
    try:
        observed_at, source = choose_observed_at(
            capture_time(data), utc_now(), observations.max_future_skew_minutes,
        )
        store = IdentificationStore(observations)
        submission_id, legacy_ids = store.open_submission(
            observations.user_id, fingerprint, scope, legacy, image.size, observed_at, source,
            latitude, longitude, photo_dir is not None if keep_photo is None else keep_photo,
            provenance,
        )
    except StorageError as exc:
        return {"error": str(exc), "retry_steps": ["opening the submission"]}
    if legacy_ids:
        return {"legacy_ids": legacy_ids, "retry_steps": []}

    @cache
    def get_provider():
        provider = inference() if callable(inference) else inference
        if provider.is_mock != is_mock:
            raise ResponseError("The inference provider does not match this journal mode.")
        return provider

    new_outcomes, recording_errors = {}, {}
    save_error = None
    try:
        session, animals = store.snapshot(submission_id)
        saved_scenario = json.loads(session["provenance"]).get("scenario")
        if (session["width"], session["height"]) != image.size:
            return {"error": "The oriented photo dimensions differ from the original submission.",
                    "retry_steps": []}
        if session["state"] in ("pending", "detector_failed"):
            try:
                detections, errors = get_provider().detect_plan(image, saved_scenario)
                _validate_plan(detections, errors, image.size)
            except Exception as exc:
                detections, errors = (), [_failure("detector", exc)]
            plan_provenance = json.loads(session["provenance"]) if is_mock else provenance
            store.save_plan(submission_id, detections, errors, plan_provenance)
            session, animals = store.snapshot(submission_id)

        settings_changed = not is_mock and json.loads(session["provenance"]) != provenance
        for animal in animals:
            if animal["predictions"] is None:
                try:
                    if settings_changed:
                        raise RuntimeError("Resume unfinished classification with the original model settings.")
                    predictions, error = get_provider().classify_animal(
                        image, animal["detector_index"], _detection(animal), saved_scenario,
                    )
                    if error is not None:
                        _validate_errors([error])
                        predictions = None
                    else:
                        parsed = parse_prediction({
                            "status": "ok", "detections": [_response_animal(animal, image.size, predictions)],
                        }).animals[0]
                        predictions = [{"class_id": guess.class_id, "confidence": guess.confidence}
                                       for guess in parsed.top]
                except Exception as exc:
                    predictions = None
                    error = _failure("classifier", exc, animal["detector_index"])
                store.save_classification(animal, predictions, error)

        session, animals = store.snapshot(submission_id)
        if not session["retention_resolved"] and any(a["predictions"] is not None for a in animals):
            _resolve_retention(store, session, photo_dir, legacy, image)
            session, animals = store.snapshot(submission_id)

        for animal in animals:
            if animal["predictions"] is not None and animal["observation_id"] is None:
                _record(store, observations, session, animal, new_outcomes, recording_errors)
    except (StorageError, ResponseError) as exc:
        save_error = str(exc)

    try:
        return _entry(store, observations, submission_id, is_mock, new_outcomes,
                      recording_errors, save_error)
    except (StorageError, ResponseError) as exc:
        return {"error": str(exc), "retry_steps": ["reading the submission"]}


def _failure(stage, exc, index=None):
    return {"stage": stage, "error_type": type(exc).__name__, "message": str(exc),
            "detection_index": index}


def _validate_errors(errors):
    if not isinstance(errors, (tuple, list)) or any(
            not isinstance(error, dict)
            or error.get("stage") not in ("detector", "crop", "classifier")
            or not isinstance(error.get("message"), str) for error in errors):
        raise ResponseError("The inference failure details are malformed.")


def _validate_plan(detections, errors, size):
    _validate_errors(errors)
    if not isinstance(detections, (list, tuple)):
        raise ResponseError("The detection plan must contain a list of detections.")
    indices = set()
    for index, detection in detections:
        if type(index) is not int or index < 0 or index in indices:
            raise ResponseError("The detection plan has invalid or duplicate detector indices.")
        if (not isinstance(detection, Detection) or detection.category != "animal"
                or not is_valid_pixel_box(detection.box, size)):
            raise ResponseError("The detection plan has an invalid box.")
        if type(detection.confidence) not in (int, float) or not 0 <= detection.confidence <= 1:
            raise ResponseError("The detection plan has an invalid confidence.")
        indices.add(index)


def _detection(animal):
    return Detection("animal", animal["detector_confidence"], tuple(json.loads(animal["box"])))


def _response_animal(animal, size, predictions):
    return {"animal_id": animal["id"], "request_id": animal["request_id"],
            "detection_index": animal["detector_index"],
            "box": normalize_box(_detection(animal).box, size),
            "detector_confidence": animal["detector_confidence"], "predictions": predictions}


def _resolve_retention(store, session, photo_dir, fingerprint, image):
    image_ref = notice = None
    if session["keep_photo"]:
        try:
            if photo_dir is None:
                raise ValueError("the photo folder is unavailable")
            image_ref = save_photo(photo_dir, fingerprint, image)
        except (OSError, ValueError) as exc:
            notice = (f"A copy of this photo could not be kept ({exc}). "
                      "Observations can still be saved without a photo.")
    store.finalize_retention(session["id"], image_ref, notice)


def _event(session, animal):
    prediction = json.loads(animal["predictions"])[0]
    event = ObservationEvent.from_dict(
        {"request_id": animal["request_id"], "user_id": session["user_id"],
         "class_id": prediction["class_id"], "confidence": prediction["confidence"],
         "observed_at": session["observed_at"], "latitude": session["latitude"],
         "longitude": session["longitude"], "image_ref": session["image_ref"]},
        len(SPECIES),
    )
    return dict(asdict(event), observed_at=to_utc_text(event.observed_at))


def _record(store, observations, session, animal, new_outcomes, recording_errors):
    animal_id = animal["id"]
    if animal["recording_error"] and json.loads(animal["recording_error"])["stage"] == "conflict":
        return
    try:
        if animal["event"] is None:
            animal = store.save_event(animal, _event(session, animal))
            if animal["observation_id"] is not None:
                return

        outcome = observations.record_event(json.loads(animal["event"]))
        if outcome.get("request_id") != animal["request_id"]:
            raise RequestConflictError("The journal returned a different animal's request.")
        store.mark_recorded(animal, outcome["observation_id"])
        new_outcomes[animal_id] = outcome
    except (ObservationError, StorageError) as exc:
        if isinstance(exc, RequestConflictError):
            stage = "conflict"
            message = f"Observation conflict requires attention. {exc}"
        else:
            stage = "storage"
            message = f"Saving to your journal could not be confirmed. {exc}"
        recording_errors[animal_id] = {"stage": stage, "message": message}
        try:
            store.recording_failed(animal, stage, message)
        except StorageError:
            # The immutable event remains available even if bookkeeping is unavailable.
            pass


def _entry(store, observations, submission_id, is_mock, new_outcomes, recording_errors, save_error):
    session, animals = store.snapshot(submission_id)
    size = session["width"], session["height"]
    errors = json.loads(session["detection_errors"])
    failed_classifications = [json.loads(a["classification_error"]) for a in animals
                              if a["classification_error"]]
    messages = [describe_failure(error) for error in errors + failed_classifications]
    detections, outcomes = [], []
    retry_steps = []
    if session["state"] in ("pending", "detector_failed"):
        retry_steps.append("animal detection")
    unfinished = sum(a["predictions"] is None for a in animals)
    if unfinished:
        retry_steps.append(f"classification for {unfinished} unfinished animal{'s' if unfinished != 1 else ''}")
    pending_saves = 0
    for animal in animals:
        if animal["predictions"] is None:
            continue
        animal_id = animal["id"]
        row = _response_animal(animal, size, json.loads(animal["predictions"]))
        detections.append(row)
        outcome = None
        if animal["observation_id"] is not None:
            try:
                stored = observations.recorded_event(json.loads(animal["event"]), animal["observation_id"])
                outcome = new_outcomes.get(animal_id, stored)
                # Status can change in the journal between recording and rendering.
                outcome = dict(outcome, status=stored["status"], total_xp=stored["total_xp"])
            except ObservationError as exc:
                outcome = {"error": f"Observation conflict requires attention. {exc}"}
            except StorageError as exc:
                outcome = {"error": str(exc)}
                pending_saves += 1
        else:
            error = (recording_errors.get(animal_id)
                     or json.loads(animal["recording_error"] or "null"))
            if error is None or error["stage"] != "conflict":
                pending_saves += 1
            if error:
                outcome = {"error": error["message"]}
        if outcome:
            outcomes.append(dict(outcome, animal_id=animal_id, request_id=animal["request_id"]))
    if pending_saves:
        retry_steps.append("observation saving")

    status = "ok" if detections else ("error" if retry_steps else "no_animal")
    message = None
    if status == "error":
        message = messages[0] if messages else save_error or "Animal classification is unfinished."
    result = parse_prediction({
        "status": status, "is_mock": is_mock, "detections": detections,
        "message": message,
        "warnings": messages if detections else messages[1:],
    })
    return {"submission_id": submission_id, "result": result, "outcomes": outcomes,
            "observed_at": from_utc_text(session["observed_at"]), "time_source": session["time_source"],
            "has_location": session["latitude"] is not None, "retry_steps": retry_steps,
            "notices": [session["retention_notice"]] if session["retention_notice"] else [],
            "save_error": save_error, "recorded_count": sum(a["observation_id"] is not None for a in animals)}
