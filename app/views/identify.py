"""Gallery identification and wildlife discovery."""

import streamlit as st
from wildquest.observations import ObservationError

from app.components import (DISCOVERY_SOURCE_LABELS, REVIEW_LABELS, confidence_text, nice_time,
                            page_header, status_badge, xp_text)
from app.contracts import evidence_guesses
from app.identification_sessions import process_v2, read_v2
from app.identification_store import IdentificationStore
from app.photos import load_retained_photo
from app.providers.observations import StorageError, photo_fingerprint
from app.render import ImageLoadError, box_color, draw_detection_boxes, load_image
from app.species import SPECIES

LIMITATIONS = ("WildQuest suggests from 25 supported species. An unsupported species or a photo "
               "without wildlife can still receive a confident suggestion.")
SOURCES = {"full_image": "Whole image", "crop": "Padded animal crop", "fusion": "Whole image + padded animal crop"}
REASONS = {"low_confidence": "Low confidence", "small_class_margin": "Similar scores for the top species",
           "small_crop": "Small animal crop", "full_crop_disagreement": "Whole image and crop disagree"}
PHOTO_TYPES = ["jpg", "jpeg", "png", "webp"]
DISCOVERY_INPUTS = {"camera": "Live camera capture", "upload": "Upload photograph"}


def _details():
    with st.expander("Observation details (optional)"):
        keep = st.checkbox("Keep a copy for review, History and restart recovery", value=True, key="keep",
                           help="Model acceptance and human approval require the saved photo. WildQuest stores it locally "
                                "with photo metadata removed.")
        left, right = st.columns(2)
        latitude = left.number_input("Latitude", min_value=-90.0, max_value=90.0, value=None,
                                     format="%.5f", key="lat")
        longitude = right.number_input("Longitude", min_value=-180.0, max_value=180.0, value=None,
                                       format="%.5f", key="lon")
    return latitude, longitude, keep


def render_suggestion(evidence, scope, *, heading=None, show_top=False):
    top = evidence_guesses(evidence, scope)
    best = top[0]
    if heading:
        st.markdown(f"**{heading}**")
    st.markdown(f"**Suggested species · {best.common_name}**")
    st.caption(f"{best.scientific_name} · {SPECIES[best.class_id].group} · {SOURCES[evidence['source']]}")
    st.progress(best.confidence, text=f"Calibrated confidence {confidence_text(best.confidence)}")
    if evidence["identification_status"] == "abstained":
        reasons = ", ".join(REASONS[reason] for reason in evidence["review_reasons"])
        st.warning(f"Model abstained · {reasons}.")
    else:
        st.caption("Meets the model’s confidence policy.")
    with st.expander("Top 3 predictions", expanded=show_top or scope == "whole_image"):
        st.table([{"Species": guess.common_name, "Scientific name": guess.scientific_name,
                   "Confidence": confidence_text(guess.confidence)} for guess in top])


def _legacy(entry):
    if entry.get("legacy_ids"):
        st.info("This photo already has observations in History from an earlier version.")
        return
    st.info("This is a saved submission from the earlier inference provider.")
    outcomes = {outcome["animal_id"]: outcome for outcome in entry["outcomes"]}
    for animal in entry["result"].animals:
        outcome = outcomes.get(animal.animal_id, {})
        status = outcome.get("status")
        st.markdown(f"**{animal.best.common_name}** · {confidence_text(animal.best.confidence)}"
                    + (f" · {status_badge(status)}" if status else ""), unsafe_allow_html=True)
        if outcome.get("error"):
            st.error(outcome["error"])


def _open_review(observation_id):
    st.session_state["review_target"] = observation_id
    st.session_state["page"] = "Review"


def _results(entry, image, discovery, *, key, can_retry):
    if entry.get("legacy_session") or entry.get("legacy_ids"):
        if image is not None:
            result = entry.get("result")
            st.image(draw_detection_boxes(image, [animal.box for animal in result.animals])
                     if result else image, width="stretch")
        _legacy(entry)
        return False

    left, right = st.columns([3, 2], gap="large")
    animals = entry["animals"]
    if image is not None:
        left.image(draw_detection_boxes(image, [animal["box"] for animal in animals])
                   if animals else image, width="stretch")
    if discovery:
        left.caption(DISCOVERY_SOURCE_LABELS[entry["discovery_source"]])
        time_source = "photo timestamp" if entry["time_source"] == "photo" else "submission"
        location = "shared" if entry["has_location"] else "unshared"
        left.caption(f"{nice_time(entry['observed_at'].isoformat())} ({time_source}) · location {location}")

    with right:
        for error in (entry["setup_error"], entry["save_error"]):
            if error:
                st.error(error)
        for warning in entry["warnings"]:
            st.warning(warning)
        if entry["retention_notice"]:
            st.info(entry["retention_notice"])
        if discovery:
            if entry["localization_failed"]:
                st.warning("Animal localization is unfinished.")
            elif not animals:
                st.info("No animal was localized. This capture has no localized observations.")
            else:
                st.subheader(f"Found {len(animals)} animal{'s' if len(animals) != 1 else ''}")
            for index, animal in enumerate(animals):
                with st.container(border=True):
                    st.markdown(f"<span style='color:{box_color(index)}'>■</span> "
                                f"**Animal {index + 1}**", unsafe_allow_html=True)
                    if animal["evidence"]:
                        render_suggestion(animal["evidence"], "localized")
                    else:
                        st.warning("Species classification is unfinished.")
                    if animal["provisional"]:
                        st.caption("Provisional crop suggestion. The whole-image result is needed for fusion.")
                    outcome = animal["outcome"]
                    if outcome:
                        if outcome.get("error"):
                            st.error(outcome["error"])
                        else:
                            model_accepted = outcome.get("automatic_policy") is not None
                            st.markdown(status_badge(outcome["status"], model_accepted=model_accepted),
                                        unsafe_allow_html=True)
                            verified = outcome["verified_class_id"]
                            if verified is not None:
                                label = "Model-accepted species" if model_accepted else "Verified species"
                                st.markdown(f"**{label} · {SPECIES[verified].common_name}**")
                            decision = outcome["review_decision"]
                            if decision:
                                st.caption(REVIEW_LABELS[decision])
                            st.markdown(xp_text(outcome))
                            if outcome["status"] == "NEEDS_REVIEW":
                                observation_id = outcome["observation_id"]
                                st.button("Review observation", key=f"review:{key}:{observation_id}",
                                          on_click=_open_review, args=(observation_id,))
                    st.caption(f"Animal detector confidence {confidence_text(animal['detector_confidence'])}")

        if entry["whole"]:
            render_suggestion(entry["whole"], "whole_image",
                              heading="Whole-image suggestion" if discovery else None)
            if discovery:
                st.caption("Photo-level evidence. A journal entry requires a localized animal.")
        if entry["retry_steps"]:
            st.caption("Unfinished · " + ", ".join(entry["retry_steps"]))
            if can_retry:
                return st.button("Try again", key=f"retry:{key}")
            st.caption("The original pixels are needed to retry unfinished inference.")
    return False


def _run(config, observations, get_inference, experience, **kwargs):
    try:
        with st.spinner("Processing photo…"):
            return process_v2(config, observations, get_inference, experience, **kwargs)
    except (ImageLoadError, StorageError, OSError, KeyError, ValueError) as exc:
        st.error(str(exc))
        return None


def _recent(config, observations, get_inference, experience):
    store = IdentificationStore(observations)
    rows = {row["id"]: row for row in store.recent(observations.user_id, experience)}
    if not rows:
        return
    selected = st.selectbox(
        "Saved submissions", [None, *rows], key=f"recent:{experience}",
        format_func=lambda key: (f"{nice_time(rows[key]['observed_at'])} · {key[:8]}"
                                 if key else "Choose a saved result"),
    )
    if selected is None:
        return
    entry = read_v2(observations, experience, selected)
    image = None
    if entry["image_ref"]:
        capture, _ = store.snapshot(selected)
        try:
            image = load_retained_photo(config.photo_dir, capture)
        except ObservationError as exc:
            st.warning(str(exc))
    # Storage reconciliation can run without pixels when an immutable result already exists.
    storage_pending = "saving the submission" in entry["retry_steps"]
    if _results(entry, image, experience == "discovery", key=selected,
                can_retry=image is not None or storage_pending):
        if _run(config, observations, get_inference, experience, submission_id=selected):
            st.rerun()


def render(config, observations, scenario, get_inference, *, discovery=False):
    experience = "discovery" if discovery else "gallery"
    discovery_source = None
    if discovery:
        page_header("Wildlife Discovery", "Submit a wildlife photo to identify and record localized animals.")
        discovery_source = st.radio("Photo source", list(DISCOVERY_INPUTS),
                                    format_func=DISCOVERY_INPUTS.get, horizontal=True, key="discovery_source")
        if discovery_source == "camera":
            photo = st.camera_input("Take a wildlife photo", key="camera")
        else:
            photo = st.file_uploader("Upload a discovery photograph", type=PHOTO_TYPES, key="discovery_upload")
        latitude, longitude, keep = _details()
    else:
        page_header("Photo Identification", "Get a species suggestion for a photo from your gallery.")
        photo = st.file_uploader("Upload a wildlife photo", type=PHOTO_TYPES, key="upload")
        latitude = longitude = None
        keep = False
    st.caption(LIMITATIONS)
    if discovery and not config.is_mock:
        st.caption("Strong single-animal results with a saved photo may earn XP automatically. "
                   "The model can accept the wrong species, including when the pictured animal falls "
                   "outside its 25 supported species. Other localized results go to Review.")

    if photo is None:
        st.session_state.pop(f"result:{experience}", None)
        _recent(config, observations, get_inference, experience)
        return

    data = photo.getvalue()
    try:
        image = load_image(data)
    except ImageLoadError as exc:
        st.error(str(exc))
        return
    key = (str(config.db_path), observations.user_id, photo_fingerprint(data), scenario)
    state_key = f"result:{experience}"
    saved = st.session_state.get(state_key)
    if saved and saved[0] != key:
        saved = None
    if saved is None:
        left, right = st.columns([3, 2], gap="large")
        left.image(image, width="stretch")
        button = "Submit discovery" if discovery else "Identify photo"
        if not right.button(button, type="primary", key=f"submit:{experience}"):
            return
    else:
        entry = saved[1]
        if entry.get("submission_id") and not entry.get("legacy_session"):
            current = read_v2(observations, experience, entry["submission_id"])
            for field in ("setup_error", "save_error"):
                if current["retry_steps"] and entry.get(field) and not current[field]:
                    current[field] = entry[field]
            entry = current
            st.session_state[state_key] = (key, entry)
        elif entry.get("legacy_session"):
            entry = read_v2(observations, experience, entry["submission_id"], historical=True)
        if not _results(entry, image, discovery, key=experience, can_retry=True):
            return

    entry = _run(config, observations, get_inference, experience, data=data, image=image,
                 filename=photo.name, scenario=scenario, latitude=latitude, longitude=longitude,
                 keep_photo=keep, discovery_source=discovery_source)
    if entry is not None:
        st.session_state[state_key] = (key, entry)
        st.rerun()
