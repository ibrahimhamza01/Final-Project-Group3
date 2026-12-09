"""Resume a photo submission from its durable detection plan and observation events."""

import json
from dataclasses import asdict
from functools import cache
from hashlib import sha256

from app.automatic_acceptance import POLICY as AUTOMATIC_ACCEPTANCE_POLICY
from app.contracts import ResponseError, parse_prediction
from app.identification_store import IdentificationStore
from app.inference_compatibility import implementation_matches
from app.mock_data import choose_scenario
from app.photos import photo_path, save_photo
from app.providers.inference import INFERENCE_IMPLEMENTATION, describe_failure, normalize_box, v2_provenance
from app.providers.observations import StorageError, capture_time, choose_observed_at, photo_fingerprint, utc_now
from app.species import SPECIES
from wildquest.detection import Detection
from wildquest.detection.crops import is_valid_pixel_box
from wildquest.observations import ObservationError, RequestConflictError
from wildquest.observations.models import (DISCOVERY_REQUEST_PREFIX, ObservationEvent,
                                           from_utc_text, to_utc_text)
from wildquest.inference.adaptive import AdaptivePipeline, AdaptivePolicy, PlannedAnimal, rank_probabilities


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


def _resolve_retention(store, session, photo_dir, fingerprint, image, *, lossless=False):
    image_ref = notice = None
    if session["keep_photo"]:
        try:
            if photo_dir is None:
                raise ValueError("the photo folder is unavailable")
            image_ref = save_photo(photo_dir, fingerprint, image, lossless=True) if lossless else (
                save_photo(photo_dir, fingerprint, image))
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
         "longitude": session["longitude"], "image_ref": session["image_ref"],
         "requires_verification": animal["request_id"].startswith(DISCOVERY_REQUEST_PREFIX)},
        len(SPECIES),
    )
    return dict(asdict(event), observed_at=to_utc_text(event.observed_at))


def _record(store, observations, session, animal, new_outcomes, recording_errors, *, photo_dir=None):
    animal_id = animal["id"]
    if animal["recording_error"] and json.loads(animal["recording_error"])["stage"] == "conflict":
        return
    try:
        if animal["event"] is None:
            animal = store.save_event(animal, _event(session, animal))
            if animal["observation_id"] is not None:
                return

        event = json.loads(animal["event"])
        outcome = (observations.record_event(event) if photo_dir is None
                   else observations.record_event(event, photo_dir=photo_dir))
        if outcome.get("request_id") != animal["request_id"]:
            raise RequestConflictError("The journal returned a different animal's request.")
        store.mark_recorded(animal, outcome["observation_id"])
        if new_outcomes is not None:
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


def _v2_scope(experience, is_mock, scenario):
    mode = f"mock:{scenario or 'auto'}" if is_mock else "real"
    return f"v2-{experience}:{mode}", mode


def _check_session(session, observations, experience):
    if (session is None or session["user_id"] != observations.user_id
            or not session["scope"].startswith(f"v2-{experience}:")):
        raise ValueError("This submission does not belong to this profile and activity.")


def _planned(animal):
    return PlannedAnimal(animal["detector_index"], _detection(animal),
                         tuple(json.loads(animal["crop_box"])))


def _decision_pipeline(provenance):
    return AdaptivePipeline(None, provenance["species"], policy=AdaptivePolicy(**provenance["policy"]))


def _saved_scores(text, pipeline):
    return rank_probabilities(json.loads(text), pipeline.species) if text is not None else None


def process_v2(config, observations, get_inference, experience, *, data=None, image=None,
               filename="", scenario=None, latitude=None, longitude=None, keep_photo=False,
               submission_id=None, discovery_source=None):
    """Submit original pixels or resume a retained capture. Completed stages are first-write-wins."""
    store = IdentificationStore(observations)
    discovery = experience == "discovery"
    if experience not in ("gallery", "discovery") or config.is_mock != observations.is_mock:
        raise ValueError("Invalid inference activity or journal mode.")
    if discovery_source is not None and (not discovery or discovery_source not in ("upload", "camera")):
        raise ValueError("Invalid discovery photo source.")

    @cache
    def current_provenance(scenario):
        return v2_provenance(config, experience, scenario)

    opening = submission_id is None
    if opening:
        if data is None or image is None:
            raise ValueError("Provide the original photo to start a submission.")
        scope, historical = _v2_scope(experience, config.is_mock, scenario)
        selected = (scenario or choose_scenario(data, filename)) if config.is_mock else None
        legacy_digest = (photo_fingerprint(data + (scenario or "auto").encode())
                         if config.is_mock else photo_fingerprint(data))
        observed_at, time_source = choose_observed_at(
            capture_time(data), utc_now(), observations.max_future_skew_minutes,
        )
        submission_id, legacy_ids = store.open_submission(
            observations.user_id, photo_fingerprint(data), scope, legacy_digest if discovery else None,
            image.size, observed_at, time_source, latitude, longitude, discovery and keep_photo,
            lambda: current_provenance(selected),
            historical_scope=historical if discovery else None,
            pixel_digest=sha256(image.tobytes()).hexdigest(),
            discovery_source=discovery_source,
            automatic_policy=AUTOMATIC_ACCEPTANCE_POLICY if discovery and not config.is_mock else None,
        )
        if legacy_ids:
            return {"legacy_ids": legacy_ids, "retry_steps": []}
    session, animals = store.snapshot(submission_id)
    if opening and session is not None and not session["scope"].startswith("v2-"):
        return _historical_entry(store, observations, session, animals)
    _check_session(session, observations, experience)

    pending_plan = discovery and session["state"] in ("pending", "detector_failed")
    needs_pixels = pending_plan or session["whole_evidence"] is None or any(
        animal["crop_raw"] is None for animal in animals)
    provenance = json.loads(session["provenance"])
    recording_errors = {}
    save_error = setup_error = None

    retained = image is None and needs_pixels and session["image_ref"]
    if retained:
        from app.render import ImageLoadError, load_image

        path = photo_path(config.photo_dir, session["image_ref"])
        if path:
            try:
                image = load_image(path.read_bytes())
            except (ImageLoadError, OSError):
                setup_error = "The retained photo could not be read."
    if image is not None and (image.size != (session["width"], session["height"])
                              or sha256(image.tobytes()).hexdigest() != session["pixel_digest"]):
        if not retained:
            raise ValueError("The photo pixels differ from the original submission.")
        setup_error = "The retained photo pixels differ from the original submission."
        image = None

    @cache
    def backend():
        provider = get_inference(provenance)
        if provider.is_mock != observations.is_mock:
            raise ResponseError("The inference provider does not match this journal mode.")
        return provider

    @cache
    def compatible():
        nonlocal setup_error
        try:
            saved_implementation = provenance.get("implementation_sha256")
            if not implementation_matches(saved_implementation, INFERENCE_IMPLEMENTATION):
                raise ValueError("Unfinished inference requires the original implementation.")
            expected = current_provenance(provenance.get("scenario"))
            if provenance != {**expected, "implementation_sha256": saved_implementation}:
                raise ValueError("Resume unfinished inference with the original model and policy settings.")
        except (OSError, KeyError, ValueError) as exc:
            setup_error = str(exc)
            return False
        return True

    try:
        if discovery and not session["retention_resolved"] and image is not None:
            _resolve_retention(store, session, config.photo_dir, session["fingerprint"], image,
                               lossless=True)
        if needs_pixels and image is not None and compatible():
            if session["whole_evidence"] is None:
                try:
                    raw = backend().classify(image)
                    evidence = _decision_pipeline(provenance).whole_evidence(raw).to_dict()
                except Exception as exc:
                    store.save_whole(submission_id, None, None, _failure("classifier", exc))
                else:
                    store.save_whole(submission_id, raw.probabilities, evidence, None)
            if pending_plan:
                try:
                    plan = backend().pipeline.detection_plan(image)
                except Exception as exc:
                    store.save_plan(submission_id, (), [_failure("detector", exc)], provenance,
                                    crop_boxes={})
                else:
                    store.save_plan(
                        submission_id, [(animal.index, animal.detection) for animal in plan.animals],
                        [asdict(error) for error in plan.errors], provenance,
                        accepted_count=plan.accepted_count,
                        crop_boxes={animal.index: animal.crop_box for animal in plan.animals},
                    )
            session, animals = store.snapshot(submission_id)
            for animal in animals:
                if animal["crop_raw"] is not None:
                    continue
                crop_plan = _planned(animal)
                stage = "crop"
                try:
                    crop = image.crop(crop_plan.crop_box)
                    stage = "classifier"
                    raw = backend().classify(crop, crop_plan.index)
                except Exception as exc:
                    store.save_crop(animal, None, _failure(stage, exc, crop_plan.index))
                else:
                    store.save_crop(animal, raw.probabilities, None)

        if discovery:
            session, animals = store.snapshot(submission_id)
            single = session["accepted_detections"] == 1
            unfinished = [animal for animal in animals
                          if animal["crop_raw"] is not None and animal["predictions"] is None]
            if unfinished and (not single or session["whole_raw"] is not None) and compatible():
                pipeline = _decision_pipeline(provenance)
                full = _saved_scores(session["whole_raw"], pipeline) if single else None
                for animal in unfinished:
                    crop = _saved_scores(animal["crop_raw"], pipeline)
                    evidence = pipeline.localized_evidence(_planned(animal), crop, full=full).to_dict()
                    store.save_classification(animal, evidence["classification"]["top3"], None, evidence=evidence)
            session, animals = store.snapshot(submission_id)
            for animal in animals:
                if (animal["localized_evidence"] is not None and animal["observation_id"] is None
                        and session["retention_resolved"]):
                    _record(store, observations, session, animal, None, recording_errors, photo_dir=config.photo_dir)
    except StorageError as exc:
        save_error = str(exc)

    return _v2_entry(store, observations, submission_id, discovery,
                     recording_errors, save_error=save_error, setup_error=setup_error)


def _historical_entry(store, observations, session, animals):
    errors = {}
    for animal in animals:
        if animal["event"] is None or animal["observation_id"] is not None:
            continue
        try:
            # An upgrade can reconcile links for commits from the previous app.
            existing = observations.recorded_event(json.loads(animal["event"]))
            if existing is not None:
                store.mark_recorded(animal, existing["observation_id"])
        except (ObservationError, StorageError) as exc:
            errors[animal["id"]] = {"stage": "storage", "message": str(exc)}
    entry = _entry(store, observations, session["id"], observations.is_mock, {}, errors, None)
    entry.update(legacy_session=True, retry_steps=[])
    return entry


def _v2_entry(store, observations, submission_id, discovery, recording_errors,
              *, save_error=None, setup_error=None):
    session, animals = store.snapshot(submission_id)
    provenance = json.loads(session["provenance"])
    compatible_implementation = implementation_matches(provenance.get("implementation_sha256"),
                                                        INFERENCE_IMPLEMENTATION)
    size = session["width"], session["height"]
    whole = json.loads(session["whole_evidence"] or "null")
    errors = json.loads(session["detection_errors"])
    steps = []
    if whole is None:
        steps.append("whole-image classification")
        if session["whole_error"]:
            errors.append(json.loads(session["whole_error"]))
    if discovery and session["state"] in ("pending", "detector_failed"):
        steps.append("animal detection")
    if any(animal["crop_raw"] is None for animal in animals):
        steps.append("unfinished crop classification")
    errors.extend(json.loads(animal["classification_error"]) for animal in animals
                  if animal["classification_error"])

    rows, pending_saves = [], False
    for animal in animals:
        evidence = json.loads(animal["localized_evidence"] or "null")
        provisional = compatible_implementation and evidence is None and animal["crop_raw"] is not None
        if provisional:
            if session["accepted_detections"] != 1 or session["whole_raw"] is not None:
                pending_saves = True
            pipeline = _decision_pipeline(provenance)
            crop = _saved_scores(animal["crop_raw"], pipeline)
            evidence = pipeline.localized_evidence(_planned(animal), crop).to_dict()
        outcome = None
        if animal["event"] is not None:
            try:
                outcome = observations.recorded_event(
                    json.loads(animal["event"]), animal["observation_id"], show_award=True)
            except ObservationError as exc:
                outcome = {"error": f"Observation conflict requires attention. {exc}"}
            except StorageError as exc:
                outcome = {"error": str(exc)}
                pending_saves = True
        if animal["observation_id"] is None and animal["localized_evidence"] is not None:
            error = (recording_errors.get(animal["id"])
                     or json.loads(animal["recording_error"] or "null"))
            if error is None or error["stage"] != "conflict":
                pending_saves = True
            if error and outcome is None:
                outcome = {"error": error["message"]}
        if animal["localized_evidence"] is None and not compatible_implementation:
            steps.append("finalizing localized evidence")
        rows.append({"animal_id": animal["id"], "request_id": animal["request_id"],
                     "box": normalize_box(_detection(animal).box, size),
                     "detector_confidence": animal["detector_confidence"],
                     "evidence": evidence, "provisional": provisional, "outcome": outcome})
    if steps and not compatible_implementation:
        setup_error = "Unfinished inference requires the original implementation."
        steps = []
    if pending_saves or save_error:
        steps.append("saving the submission")
    return {"submission_id": submission_id, "whole": whole, "animals": rows,
            "localization_failed": discovery and session["state"] in ("pending", "detector_failed"),
            "retry_steps": steps, "warnings": [describe_failure(error) for error in errors],
            "setup_error": setup_error, "save_error": save_error, "provenance": provenance,
            "discovery_source": session["discovery_source"],
            "image_ref": session["image_ref"], "retention_notice": session["retention_notice"],
            "observed_at": from_utc_text(session["observed_at"]), "time_source": session["time_source"],
            "has_location": session["latitude"] is not None}


def read_v2(observations, experience, submission_id, *, historical=False):
    store = IdentificationStore(observations)
    session, animals = store.snapshot(submission_id)
    if (historical and experience == "discovery" and session is not None
            and session["user_id"] == observations.user_id
            and not session["scope"].startswith("v2-")):
        return _historical_entry(store, observations, session, animals)
    _check_session(session, observations, experience)
    return _v2_entry(store, observations, submission_id, experience == "discovery", {})
