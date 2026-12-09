"""Review one localized observation at a time using its persisted evidence."""

import json

import streamlit as st
from wildquest.observations import ObservationError, ObservationNotFoundError, ReviewDecision

from app.components import DISCOVERY_SOURCE_LABELS, confidence_text, nice_time, page_header, xp_text
from app.identification_store import IdentificationStore
from app.photos import load_review_photo
from app.providers.inference import normalize_box
from app.render import draw_detection_boxes
from app.species import SPECIES
from app.views.identify import render_suggestion


def render(config, observations):
    page_header("Review observations", "Check the animal in each capture before confirming a species.")
    st.caption("Decisions are saved under your local profile for your journal and collection. "
               "Local self-review does not provide independent scientific or expert verification.")
    receipt = st.session_state.pop("review_receipt", None)
    if receipt and receipt[:2] == (str(config.db_path), observations.user_id):
        st.success(receipt[2])
    pending = {row["id"]: row for row in observations.history(status="NEEDS_REVIEW")}
    if not pending:
        st.info("No observations are awaiting review. Find automatically accepted discoveries in History.")
        return

    target = st.session_state.pop("review_target", None)
    if target in pending:
        st.session_state["review_observation"] = target
    observation_id = st.selectbox(
        "Pending observations", list(pending), key="review_observation",
        format_func=lambda key: (f"{SPECIES[pending[key]['class_id']].common_name} · "
                                 f"{nice_time(pending[key]['observed_at'])} · #{key}"),
    )
    row = pending[observation_id]
    suggested_id = row["class_id"]
    store = IdentificationStore(observations)
    capture = store.review_capture(observations.user_id, row["request_id"], observation_id)
    image = None
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.caption(DISCOVERY_SOURCE_LABELS[capture["discovery_source"] if capture is not None else None])
        try:
            image = load_review_photo(config.photo_dir, capture)
        except ObservationError as exc:
            st.warning(f"{exc} Approval requires the saved original capture. "
                       "You can leave this observation pending or reject it.")
        if image is not None:
            box = normalize_box(json.loads(capture["box"]), image.size)
            st.image(draw_detection_boxes(image, [box]), caption="Saved capture and animal detection",
                     width="stretch")
            with st.expander("Inspect animal crop", expanded=True):
                st.image(image.crop(tuple(json.loads(capture["crop_box"]))), width="content")
        location = "Location shared" if row["latitude"] is not None else "Location unavailable"
        st.caption(f"{nice_time(row['observed_at'])} · {location}")
        if row["latitude"] is not None:
            with st.expander("Capture coordinates"):
                st.text(f"{row['latitude']:.5f}, {row['longitude']:.5f}")

    with right:
        if capture is not None:
            render_suggestion(json.loads(capture["localized_evidence"]), "localized", show_top=True)
            provenance = json.loads(capture["provenance"])
            with st.expander("Model provenance"):
                st.json(provenance, expanded=False)
        else:
            st.markdown(f"**Suggested species · {SPECIES[suggested_id].common_name}**")
            st.caption(f"Original model confidence {confidence_text(row['confidence'])}")
        _decision(config, observations, observation_id, suggested_id, image is not None)


def _decision(config, observations, observation_id, suggested_id, can_approve):
    labels = {"approve": "Approve suggested species", "correct": "Correct and approve",
              "reject": "Reject observation"}
    actions = list(labels) if can_approve else ["reject"]
    action = st.radio("Decision", actions, index=None, format_func=labels.get,
                      key=f"review_action:{observation_id}")
    if action is None:
        return
    corrected = reason = None
    if action == "approve":
        decision = ReviewDecision.APPROVE
    elif action == "correct":
        decision = ReviewDecision.CORRECT_AND_APPROVE
        corrected = st.selectbox(
            "Verified species",
            sorted((sp.class_id for sp in SPECIES if sp.class_id != suggested_id),
                   key=lambda key: SPECIES[key].common_name),
            index=None, format_func=lambda key: SPECIES[key].common_name,
            key=f"review_species:{observation_id}",
        )
        reason = st.text_area("Correction reason", max_chars=256, key=f"correction_reason:{observation_id}")
    else:
        categories = {ReviewDecision.REJECT_UNSUPPORTED: "Unsupported species",
                      ReviewDecision.REJECT_INVALID: "Invalid or unidentifiable observation"}
        decision = st.selectbox("Rejection category", list(categories), index=None,
                                format_func=categories.get, key=f"review_category:{observation_id}")
        reason = st.text_area("Rejection reason", max_chars=256, key=f"rejection_reason:{observation_id}")

    st.caption("This decision is final.")
    incomplete = (decision is None or (action == "correct" and corrected is None)
                  or (action != "approve" and not reason.strip()))
    if not st.button("Save review", type="primary", disabled=incomplete, key=f"save_review:{observation_id}"):
        return
    try:
        result = observations.review(observation_id, decision, config.photo_dir,
                                     corrected_class_id=corrected, reason=reason)
    except (ObservationError, ObservationNotFoundError) as exc:
        st.error(str(exc))
        return
    species = result.observation.verified_class_id
    if result.outcome.value == "DUPLICATE_REQUEST":
        message = "This review was already recorded."
    else:
        message = f"Verified {SPECIES[species].common_name}." if species is not None else "Observation rejected."
        message += " " + xp_text(result.to_dict())
    st.session_state["review_receipt"] = (str(config.db_path), observations.user_id, message)
    st.rerun()
