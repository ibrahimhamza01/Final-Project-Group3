"""Identify page: photo in, animals detected and classified, observations recorded."""

import streamlit as st

from app.components import pct, nice_time, page_header, status_badge, xp_text
from app.contracts import ResponseError, associate_outcomes
from app.identification_sessions import run_identification
from app.providers.observations import photo_fingerprint
from app.render import ImageLoadError, box_color, draw_boxes, load_image

SOURCES = ("📁 Upload a photo", "📷 Use the camera")


def _photo_input():
    source = st.radio("Photo source", SOURCES, horizontal=True, key="photo_source",
                      label_visibility="collapsed")
    if source == SOURCES[1]:
        return st.camera_input("Take a photo of the animal", key="camera")
    return st.file_uploader("Upload a wildlife photo", type=["jpg", "jpeg", "png", "webp"],
                            key="upload")


def _details():
    """Optional observation details. Returns (latitude, longitude, keep_photo)."""
    with st.expander("Observation details (optional)"):
        keep = st.checkbox("Keep a copy of this photo for my history", value=True, key="keep",
                           help="Saved only on this computer, in the app's data folder.")
        st.caption("Location is optional. It only helps tell separate encounters apart and "
                   "is never shown as precise coordinates.")
        col1, col2 = st.columns(2)
        latitude = col1.number_input("Latitude", min_value=-90.0, max_value=90.0, value=None,
                                     format="%.5f", placeholder="e.g. 38.89950", key="lat")
        longitude = col2.number_input("Longitude", min_value=-180.0, max_value=180.0,
                                      value=None, format="%.5f", placeholder="e.g. -77.04910",
                                      key="lon")
    return latitude, longitude, keep


def _animal_card(index, animal, outcome, is_mock, review_threshold):
    """Species, status and XP first; the detailed scores fold away underneath."""
    with st.container(border=True):
        best = animal.best
        badge = status_badge(outcome["status"]) if outcome and outcome.get("status") else ""
        st.markdown(
            f"<span style='color:{box_color(index)};font-weight:800'>■ {index + 1}</span>&nbsp; "
            f"<span class='wq-species'>{best.common_name}</span> &nbsp;{badge}<br>"
            f"<span class='wq-sci'>{best.scientific_name}</span>", unsafe_allow_html=True)
        if outcome and outcome.get("error"):
            st.error(outcome["error"])
        elif outcome:
            st.markdown(xp_text(outcome))
        else:
            st.warning("Observation saving is unfinished.")
        status = outcome.get("status") if outcome else None
        if status == "NEEDS_REVIEW":
            st.warning(f"Not sure: confidence is below {pct(review_threshold)}, so this is saved "
                       "as **Needs review**. It earns no XP and doesn't count as a discovery "
                       "unless a reviewer approves it.")
        with st.expander(f"Confidence details · {pct(best.confidence)}"):
            st.progress(best.confidence, text=f"Classifier confidence {pct(best.confidence)}")
            if status == "VERIFIED":
                st.caption(f"Verified automatically (confidence at or above "
                           f"{pct(review_threshold)}).")
            st.caption("Top 3 possibilities" + (" (demo prediction)" if is_mock else ""))
            st.table([{"#": rank, "Species": g.common_name, "Scientific name": g.scientific_name,
                       "Confidence": pct(g.confidence)} for rank, g in enumerate(animal.top, 1)])
            st.caption(f"Animal detector confidence: {pct(animal.detector_confidence)}")


def _retry_button(container, key, help_text):
    return container.button("🔄 Try again", key=f"retry:{key}", help=help_text)


def _show_results(entry, image, name, observations, key="photo"):
    """Draw the result. Returns True when the user asked to try again."""
    left, right = st.columns([3, 2], gap="large")
    result = entry.get("result")
    steps = entry["retry_steps"]
    retry_help = "Retry " + " and ".join(steps) + "." if steps else ""
    if entry.get("legacy_ids"):
        left.image(image, caption=name, width="stretch")
        count = len(entry["legacy_ids"])
        right.info(f"This photo was recorded by a previous version. See its {count} journal "
                   f"{'entry' if count == 1 else 'entries'} in History. The original detection "
                   "plan is unavailable, so this submission cannot be resumed.")
        return False
    if result is None or result.status == "error":
        left.image(image, caption=name, width="stretch")
        right.error(entry.get("error") or result.message)
        for warning in result.warnings if result else ():
            right.warning(warning)
        if steps:
            right.caption(retry_help)
        return bool(steps) and _retry_button(right, key, retry_help)
    if result.status == "no_animal":
        left.image(image, caption=name, width="stretch")
        right.warning("**No animal found in this photo.**\n\nTry a photo where the animal is "
                      "larger in the frame, in focus, and clear of branches or grass.")
        return False

    left.image(draw_boxes(image, result.animals), caption=name, width="stretch")
    when = nice_time(entry["observed_at"].isoformat())
    time_source = "photo capture" if entry["time_source"] == "photo" else "upload"
    left.caption(f"Original observation time {when} ({time_source}) · location "
                 f"{'shared' if entry['has_location'] else 'unshared'}")

    try:
        outcomes = associate_outcomes(result, entry["outcomes"])
    except ResponseError as exc:
        right.error(f"Observation conflict requires attention. {exc}")
        outcomes = {}
    saved = [o for o in outcomes.values() if not o.get("error")]
    count = len(result.animals)
    with right:
        st.subheader(f"Found {count} animal{'s' if count != 1 else ''}")
        if entry.get("save_error"):
            st.error(entry["save_error"])
        if saved:
            new = [o for o in saved if o["outcome"] != "DUPLICATE_REQUEST"]
            already = len(saved) - len(new)
            gained = sum(o["xp_awarded"] for o in saved)
            line = (f"Recorded {len(new)} observation{'s' if len(new) != 1 else ''} · "
                    f"<span class='wq-xp'>+{gained} XP</span> · total {saved[0]['total_xp']} XP")
            if already and new:
                line += f" · {already} already in your journal"
            elif already:
                prefix = "This photo is already recorded" if already == count and not steps else (
                    f"{already} already in your journal")
                line = (f"{prefix} · <span class='wq-xp'>+0 XP</span> · total "
                        f"{saved[0]['total_xp']} XP")
            st.markdown(line, unsafe_allow_html=True)
            names = [animal.best.common_name for animal in result.animals
                     if outcomes.get(animal.animal_id, {}).get("new_species")]
            if names:
                st.success("🌟 New in your collection: " + ", ".join(names))
        if entry["recorded_count"] > len(saved):
            st.caption(f"{entry['recorded_count']} linked journal entries. Some statuses "
                       "could not be displayed.")
        for warning in result.warnings:
            st.warning(warning)
        for notice in entry["notices"]:
            st.info(notice)
        if steps:
            st.caption(retry_help)
        retry = bool(steps) and _retry_button(st, key, retry_help)
        threshold = observations.review_threshold
        for i, animal in enumerate(result.animals):
            _animal_card(i, animal, outcomes.get(animal.animal_id), result.is_mock, threshold)
    st.caption("Confidence is the model's estimate, not a guarantee. Uncertain identifications "
               "stay pending until reviewed.")
    return retry


def render(config, observations, scenario, get_inference):
    page_header("Identify wildlife", "Add a photo and WildQuest finds each animal, names the "
                "species and adds it to your field journal.")
    photo = _photo_input()
    latitude, longitude, keep = _details()
    if photo is None:
        st.session_state.pop("identified", None)
        st.info("Upload a photo of a mammal, bird, reptile or amphibian from the DMV area "
                "to see what WildQuest finds.")
        return
    data = photo.getvalue()
    name = getattr(photo, "name", "camera photo")
    try:
        image = load_image(data)
    except ImageLoadError as exc:
        st.error(f"{exc} Please upload a JPG, PNG or WebP photo.")
        return

    # Keep only the presentation for the current uploader instance.
    key = (str(config.db_path), observations.user_id, photo_fingerprint(data),
           getattr(photo, "file_id", name), scenario)
    cached = st.session_state.get("identified")
    retrying = st.session_state.pop("retry", None) == key
    if cached is None or cached[0] != key or retrying:
        if not retrying:
            left, right = st.columns([3, 2], gap="large")
            left.image(image, caption=name, width="stretch")
            right.markdown("#### Ready to identify")
            right.caption("Each identified animal becomes a journal entry. If this photo was "
                          "submitted earlier, its original time, location and photo preference "
                          "are used.")
            if not right.button("🔍 Identify animals", type="primary", key=f"identify:{key}",
                                width="stretch"):
                return
        try:
            with st.spinner("Processing this photo…"):
                entry = run_identification(
                    lambda: get_inference(config), observations, data, image, name, scenario,
                    latitude, longitude, config.photo_dir, keep_photo=keep,
                    provenance=config.inference_provenance)
        except ValueError as exc:
            st.error(str(exc))
            return
        st.session_state["identified"] = (key, entry)
        st.rerun()
    if _show_results(cached[1], image, name, observations, key):
        st.session_state["retry"] = key
        st.rerun()
