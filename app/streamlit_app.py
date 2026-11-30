"""WildQuest app (issues #13 and #19).

Run from the repository root:
    streamlit run app/streamlit_app.py                 # real models and real database
    streamlit run app/streamlit_app.py -- --mode mock  # clearly labelled demo mode
"""

import sys
from datetime import datetime
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import load_config, local_user_id  # noqa: E402
from app.contracts import ResponseError, parse_prediction  # noqa: E402
from app.mock_data import SCENARIOS, MockInferenceProvider  # noqa: E402
from app.providers.inference import ModelSetupError, build_real_pipeline  # noqa: E402
from app.providers.inference import RealInferenceProvider  # noqa: E402
from app.providers.observations import (ObservationProvider, capture_time,  # noqa: E402
                                        choose_observed_at, photo_fingerprint, utc_now)
from app.render import ImageLoadError, box_color, draw_boxes, load_image  # noqa: E402
from app.species import SPECIES  # noqa: E402

PAGES = ("Identify", "Collection", "History")
AUTO = "Automatic (based on photo)"
SCENARIO_LABELS = {"single": "One animal", "multiple": "Several animals",
                   "uncertain": "Uncertain prediction", "no_animal": "No animal found",
                   "error": "Service error"}
STATUS_LABELS = {"VERIFIED": "✅ Verified", "NEEDS_REVIEW": "🕒 Needs review",
                 "REJECTED": "❌ Rejected"}
OUTCOME_LABELS = {"FIRST_DISCOVERY": "New species discovered", "NEW_ENCOUNTER": "New encounter",
                  "SAME_ENCOUNTER": "Same encounter", "DAILY_LIMIT_REACHED": "Daily limit reached",
                  "PENDING_REVIEW": "Pending review", "REJECTED": "Rejected",
                  "DUPLICATE_REQUEST": "Already recorded",
                  "NO_XP": "No XP (repeat encounter or daily limit)"}


@st.cache_resource(show_spinner="Loading MegaDetector and the species classifier…")
def get_pipeline(_config, cache_key):
    """Loaded once per configuration (cache_key), not on every Streamlit rerun."""
    return build_real_pipeline(_config)


def get_inference(config):
    if config.is_mock:
        return MockInferenceProvider()
    return RealInferenceProvider(get_pipeline(config, repr(config)))


def pct(value):
    return f"{value * 100:.0f}%"


def nice_time(text):
    try:
        moment = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
        return moment.astimezone().strftime("%b %d, %Y %H:%M")
    except (TypeError, ValueError):
        return text or "—"


def sidebar(observations, config):
    st.sidebar.title("🦝 WildQuest")
    summary = observations.summary()
    col1, col2 = st.sidebar.columns(2)
    col1.metric("XP", summary["total_xp"])
    col2.metric("Species", f"{summary['discovered_species']}/{summary['total_species']}")
    page = st.sidebar.radio("Go to", PAGES, key="page")
    scenario = None
    if config.is_mock:
        with st.sidebar.expander("Demo settings"):
            choice = st.selectbox("Mock result",
                                  [AUTO] + [SCENARIO_LABELS[s] for s in SCENARIOS],
                                  key="scenario",
                                  help="Force a specific demo result to see each screen state.")
        if choice != AUTO:
            scenario = next(s for s, label in SCENARIO_LABELS.items() if label == choice)
    st.sidebar.caption(("Demo mode" if config.is_mock else "Real mode") + f" · profile "
                       f"`{observations.user_id}`")
    return page, scenario


def xp_line(outcome):
    if outcome.get("error"):
        return f"⚠️ Not saved: {outcome['error']}"
    if outcome["xp_awarded"]:
        label = OUTCOME_LABELS.get(outcome["outcome"], outcome["outcome"])
        star = "🌟 " if outcome["new_species"] else ""
        return f"{star}**+{outcome['xp_awarded']} XP**: {label}"
    return f"**0 XP**: {outcome['reason'] or OUTCOME_LABELS.get(outcome['outcome'], '')}"


def show_animal(index, animal, outcome, is_mock, review_threshold):
    with st.container(border=True):
        best = animal.best
        st.markdown(f"<span style='color:{box_color(index)};font-weight:700'>Box {index + 1}</span>"
                    f" &nbsp; **{best.common_name}** · *{best.scientific_name}*",
                    unsafe_allow_html=True)
        st.progress(best.confidence, text=f"Classifier confidence {pct(best.confidence)}")
        status = outcome.get("status") if outcome else None
        if status == "VERIFIED":
            st.success(f"{STATUS_LABELS['VERIFIED']}: confidence is at or above "
                       f"{pct(review_threshold)}, so this counts toward your collection.")
        elif status == "NEEDS_REVIEW":
            st.warning(f"{STATUS_LABELS['NEEDS_REVIEW']}: confidence is below "
                       f"{pct(review_threshold)}. Saved as uncertain; it earns no XP and "
                       "does not count as a discovery unless a reviewer approves it.")
        elif status == "REJECTED":
            st.error(STATUS_LABELS["REJECTED"])
        if outcome:
            st.markdown(xp_line(outcome))
        st.caption("Top 3 possibilities" + (" (demo prediction)" if is_mock else ""))
        st.table([{"Rank": rank, "Species": g.common_name, "Scientific name": g.scientific_name,
                   "Confidence": pct(g.confidence)} for rank, g in enumerate(animal.top, 1)])
        st.caption(f"Animal detector confidence: {pct(animal.detector_confidence)}")


def run_identification(inference, observations, data, image, filename, scenario):
    """Identify the photo, then record each animal. Idempotent for the same photo."""
    try:
        result = parse_prediction(inference.predict(data, filename, scenario, image=image))
    except ResponseError as exc:
        return {"error": f"The identification service sent an unexpected response ({exc})."}
    except Exception as exc:  # never crash the page on a runtime model failure
        return {"error": f"Something went wrong while identifying this photo: {exc}"}
    entry = {"result": result, "outcomes": [], "observed_at": None, "time_source": None}
    if result.status == "ok":
        observed_at, source = choose_observed_at(capture_time(data), utc_now())
        entry["observed_at"], entry["time_source"] = observed_at, source
        fingerprint = photo_fingerprint(data)
        if result.is_mock:  # each demo scenario is its own demo submission
            fingerprint = photo_fingerprint(data + (scenario or "auto").encode())
        entry["outcomes"] = observations.record_photo(fingerprint, result.animals, observed_at)
    return entry


def identify_page(config, observations, scenario):
    st.header("Identify an animal")
    upload = st.file_uploader("Upload a wildlife photo", type=["jpg", "jpeg", "png", "webp"])
    if upload is None:
        st.info("Upload a photo of a mammal, bird, reptile or amphibian from the DMV area "
                "to see what WildQuest finds.")
        return
    data = upload.getvalue()
    try:
        image = load_image(data)
    except ImageLoadError as exc:
        st.error(f"{exc} Please upload a JPG, PNG or WebP photo.")
        return

    # Results are cached per photo (and demo scenario) so reruns never re-record.
    key = f"{photo_fingerprint(data)}:{scenario or 'auto'}"
    results = st.session_state.setdefault("identified", {})
    if key not in results:
        left, right = st.columns([3, 2])
        left.image(image, caption=upload.name, width="stretch")
        if not right.button("🔍 Identify animals", type="primary", key=f"identify:{key}"):
            right.caption("WildQuest will find each animal, name the species and add it to "
                          "your collection.")
            return
        try:
            inference = get_inference(config)
        except ModelSetupError as exc:
            right.error(str(exc))
            return
        with st.spinner("Looking for animals and identifying species…"):
            results[key] = run_identification(inference, observations, data, image,
                                              upload.name, scenario)
        st.rerun()

    entry = results[key]
    left, right = st.columns([3, 2])
    result = entry.get("result")
    if result is None or result.status == "error":
        left.image(image, caption=upload.name, width="stretch")
        right.error(entry.get("error") or result.message)
        right.caption("Nothing was saved for this photo.")
        return
    if result.status == "no_animal":
        left.image(image, caption=upload.name, width="stretch")
        right.warning("**No animal found in this photo.**\n\n"
                      "Try a photo where the animal is larger in the frame, in focus, "
                      "and not hidden behind branches or grass. Nothing was saved.")
        return

    left.image(draw_boxes(image, result.animals), caption=upload.name, width="stretch")
    if entry["time_source"] == "photo":
        left.caption(f"Observation time from the photo: {nice_time(entry['observed_at'].isoformat())}")
    else:
        left.caption("No capture time in the photo, so the upload time was used.")
    count = len(result.animals)
    saved = [o for o in entry["outcomes"] if not o.get("error")]
    gained = sum(o["xp_awarded"] for o in saved)
    right.subheader(f"Found {count} animal{'s' if count != 1 else ''}")
    if saved:
        right.caption(f"Recorded {len(saved)} observation{'s' if len(saved) != 1 else ''} · "
                      f"+{gained} XP · total {saved[0]['total_xp']} XP")
    for warning in result.warnings:
        right.warning(warning)
    threshold = observations.review_threshold
    outcomes = {o["index"]: o for o in entry["outcomes"]}
    with right:
        for i, animal in enumerate(result.animals):
            show_animal(i, animal, outcomes.get(i), result.is_mock, threshold)
    st.caption("Confidence is the model's estimate, not a guarantee. Uncertain identifications "
               "stay pending until reviewed.")


def collection_page(observations):
    st.header("Your collection")
    summary = observations.summary()
    collection = observations.collection()
    st.progress(collection["progress"],
                text=f"{collection['discovered']} of {collection['total_species']} species "
                     f"discovered ({pct(collection['progress'])})")
    cols = st.columns(4)
    cols[0].metric("Total XP", summary["total_xp"])
    cols[1].metric("Observations", summary["observations"])
    cols[2].metric("Verified", summary["verified"])
    cols[3].metric("Needs review", summary["needs_review"])

    for group in ("Bird", "Mammal", "Reptile", "Amphibian"):
        st.subheader(group + "s")
        entries = [e for e in collection["species"] if SPECIES[e["class_id"]].group == group]
        grid = st.columns(4)
        for i, entry in enumerate(entries):
            sp = SPECIES[entry["class_id"]]
            with grid[i % 4].container(border=True):
                if entry["discovered"]:
                    st.markdown(f"✅ **{sp.common_name}**")
                    st.caption(f"*{sp.scientific_name}*  \n"
                               f"Seen {entry['verified_observations']}× · "
                               f"best {pct(entry['best_confidence'])}  \n"
                               f"First seen {nice_time(entry['first_seen'])}")
                else:
                    st.markdown("🔒 **Not discovered yet**")
                    pending = entry["pending_review"]
                    hint = f" · {pending} awaiting review" if pending else ""
                    st.caption(f"A {group.lower()}{hint}")


def history_page(observations):
    st.header("Observation history")
    rows = observations.history()
    if not rows:
        st.info("No observations yet. Identify an animal to start your collection.")
        return
    st.dataframe([{
        "When": nice_time(r["observed_at"]),
        "Species": SPECIES[r["class_id"]].common_name,
        "Confidence": pct(r["confidence"]),
        "Status": STATUS_LABELS.get(r["status"], r["status"]),
        "Result": OUTCOME_LABELS.get(r["outcome"], r["outcome"]),
        "XP": r["xp_awarded"],
        "Encounter": r["encounter_id"] or "—",
    } for r in rows], hide_index=True, width="stretch", height=36 * (len(rows) + 1) + 3)


def main():
    st.set_page_config(page_title="WildQuest", page_icon="🦝", layout="wide")
    config = load_config(sys.argv[1:])
    observations = ObservationProvider(config.db_path, config.gamification_config,
                                       local_user_id(config))
    page, scenario = sidebar(observations, config)
    if config.is_mock:
        st.info("🧪 **Demo mode.** Predictions on this screen are mock data, not real model "
                "output. Demo observations are saved to a separate demo database.")
    if page == "Identify":
        identify_page(config, observations, scenario)
    elif page == "Collection":
        collection_page(observations)
    else:
        history_page(observations)


main()