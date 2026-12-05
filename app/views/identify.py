"""Identify page: photo in, animals detected and classified, observations recorded."""

import streamlit as st

from app.components import pct, nice_time, page_header, status_badge, xp_text
from app.contracts import ResponseError, parse_prediction
from app.photos import parse_location, save_photo
from app.providers.inference import ModelSetupError
from app.providers.observations import (StorageError, capture_time, choose_observed_at,
                                        photo_fingerprint, utc_now)
from app.render import ImageLoadError, box_color, draw_boxes, load_image

SOURCES = ("📁 Upload a photo", "📷 Use the camera")


def run_identification(inference, observations, data, image, filename, scenario,
                       latitude=None, longitude=None, photo_dir=None):
    """Identify the photo, then record each animal. Safe to repeat for the same photo.

    Nothing is recorded (and no photo kept) unless at least one animal was identified.
    Repeating it (a retry) keeps the animals already recorded: they come back as
    DUPLICATE_REQUEST with 0 XP, and only newly identified animals are added.
    """
    try:
        result = parse_prediction(inference.predict(data, filename, scenario, image=image))
    except ResponseError as exc:
        return {"error": f"The identification service sent an unexpected response ({exc})."}
    except Exception as exc:  # never crash the page on a runtime model failure
        return {"error": f"Something went wrong while identifying this photo: {exc}"}
    entry = {"result": result, "outcomes": [], "observed_at": None, "time_source": None,
             "has_location": latitude is not None, "notices": [], "save_error": None}
    if result.status != "ok":
        return entry
    observed_at, source = choose_observed_at(capture_time(data), utc_now())
    entry["observed_at"], entry["time_source"] = observed_at, source
    fingerprint = photo_fingerprint(data)
    if result.is_mock:  # each demo scenario is its own demo submission
        fingerprint = photo_fingerprint(data + (scenario or "auto").encode())
    image_ref = None
    if photo_dir:
        try:
            image_ref = save_photo(photo_dir, fingerprint, image)
        except (OSError, ValueError) as exc:
            entry["notices"].append(
                f"A copy of this photo could not be kept ({exc}). The observation is still "
                "saved, just without a photo in your history.")
    try:
        entry["outcomes"] = observations.record_photo(fingerprint, result.animals, observed_at,
                                                      latitude, longitude, image_ref)
    except StorageError as exc:
        entry["save_error"] = str(exc)
    return entry


def can_retry(entry) -> bool:
    """Offer "Try again" when identification or saving failed, fully or for some animals."""
    result = entry.get("result")
    if result is None or result.status == "error":
        return True
    return bool(result.warnings or entry.get("save_error")
                or any(o.get("error") for o in entry.get("outcomes", [])))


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
        if outcome:
            st.markdown(xp_text(outcome))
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
    retry_help = ("Run identification again. Animals already saved are kept and never earn "
                  "XP twice.")
    if result is None or result.status == "error":
        left.image(image, caption=name, width="stretch")
        right.error(entry.get("error") or result.message)
        right.caption("Nothing was saved for this photo.")
        return _retry_button(right, key, retry_help)
    if result.status == "no_animal":
        left.image(image, caption=name, width="stretch")
        right.warning("**No animal found in this photo.**\n\nTry a photo where the animal is "
                      "larger in the frame, in focus, and not hidden behind branches or grass. "
                      "Nothing was saved.")
        return False

    left.image(draw_boxes(image, result.animals), caption=name, width="stretch")
    when = ("from the photo: " + nice_time(entry["observed_at"].isoformat())
            if entry["time_source"] == "photo" else "the upload time (no capture time in photo)")
    left.caption(f"Observation time {when} · location "
                 f"{'shared' if entry.get('has_location') else 'not shared'}")

    outcomes = {o["index"]: o for o in entry["outcomes"]}
    saved = [o for o in entry["outcomes"] if not o.get("error")]
    count = len(result.animals)
    with right:
        st.subheader(f"Found {count} animal{'s' if count != 1 else ''}")
        if entry.get("save_error"):
            st.error("These animals were identified but **not saved** to your journal. "
                     + entry["save_error"])
        elif saved:
            new = [o for o in saved if o["outcome"] != "DUPLICATE_REQUEST"]
            already = len(saved) - len(new)
            gained = sum(o["xp_awarded"] for o in saved)
            line = (f"Recorded {len(new)} observation{'s' if len(new) != 1 else ''} · "
                    f"<span class='wq-xp'>+{gained} XP</span> · total {saved[0]['total_xp']} XP")
            if already and new:
                line += f" · {already} already in your journal"
            elif already:
                line = (f"Already in your journal · <span class='wq-xp'>+0 XP</span> · total "
                        f"{saved[0]['total_xp']} XP")
            st.markdown(line, unsafe_allow_html=True)
            names = [result.animals[o["index"]].best.common_name for o in saved
                     if o["new_species"]]
            if names:
                st.success("🌟 New in your collection: " + ", ".join(names))
        for warning in result.warnings:
            st.warning(warning)
        for notice in entry.get("notices", []):
            st.info(notice)
        retry = can_retry(entry) and _retry_button(st, key, retry_help)
        threshold = observations.review_threshold
        for i, animal in enumerate(result.animals):
            _animal_card(i, animal, outcomes.get(i), result.is_mock, threshold)
    st.caption("Confidence is the model's estimate, not a guarantee. Uncertain identifications "
               "stay pending until reviewed.")
    return retry


def render(config, observations, scenario, get_inference):
    page_header("Identify wildlife", "Add a photo and WildQuest finds each animal, names the "
                "species and adds it to your field journal.")
    photo = _photo_input()
    latitude, longitude, keep = _details()
    if photo is None:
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

    # Results are cached per photo (and demo scenario) so reruns never record again.
    # "Try again" replaces the cached result by running identification once more.
    key = f"{photo_fingerprint(data)}:{scenario or 'auto'}"
    results = st.session_state.setdefault("identified", {})
    retrying = st.session_state.get("retry") == key
    if key not in results or retrying:
        st.session_state.pop("retry", None)
        left, right = st.columns([3, 2], gap="large")
        if not retrying:
            left.image(image, caption=name, width="stretch")
            right.markdown("#### Ready to identify")
            right.caption("Each animal found becomes an observation in your history. Uncertain "
                          "identifications are saved for review and earn no XP.")
            if not right.button("🔍 Identify animals", type="primary", key=f"identify:{key}",
                                width="stretch"):
                return
        try:
            latitude, longitude = parse_location(latitude, longitude)
        except ValueError as exc:
            right.error(str(exc))
            return
        try:
            inference = get_inference(config)
        except ModelSetupError as exc:
            right.error(str(exc))
            return
        with st.spinner("Looking for animals and identifying species…"):
            results[key] = run_identification(
                inference, observations, data, image, name, scenario, latitude, longitude,
                config.photo_dir if keep else None)
        st.rerun()
    if _show_results(results[key], image, name, observations, key):
        st.session_state["retry"] = key
        st.rerun()
