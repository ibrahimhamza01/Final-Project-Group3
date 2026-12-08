"""WildQuest app (issues #13 and #19).

Run from the repository root:
    streamlit run app/streamlit_app.py                 # real models and real database
    streamlit run app/streamlit_app.py -- --mode mock  # clearly labelled demo mode
"""

import sys
from threading import Lock
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.components import inject_css  # noqa: E402
from app.config import load_config, local_user_id  # noqa: E402
from app.identification_store import IdentificationStore  # noqa: E402
from app.mock_data import SCENARIOS  # noqa: E402
from app.providers.inference import (  # noqa: E402
    DetectorResource, V2InferenceProvider, load_app_classifier,
)
from app.providers.observations import ObservationProvider, StorageError  # noqa: E402
from app.views import collection, history, identify, profile, review  # noqa: E402

PAGES = ("Photo Identification", "Wildlife Discovery", "Review", "Collection", "History", "Profile")
PAGE_ICONS = {"Photo Identification": "🔍", "Wildlife Discovery": "📷",
              "Review": "☑️", "Collection": "📖", "History": "🗒️", "Profile": "🧭"}
AUTO = "Automatic (based on photo)"
SCENARIO_LABELS = {"single": "One animal", "multiple": "Several animals",
                   "uncertain": "Uncertain prediction", "no_animal": "No animal found",
                   "error": "Service error"}


@st.cache_resource(show_spinner=False)
def get_classifier(settings):
    return load_app_classifier(settings), Lock()


@st.cache_resource(show_spinner=False)
def get_detector_resource():
    return DetectorResource()


def get_inference(provenance):
    return V2InferenceProvider(provenance, get_classifier, get_detector_resource)


def sidebar(observations, config):
    st.sidebar.markdown("<div class='wq-hero'><h1>🦝 WildQuest</h1>"
                        "<p>DMV wildlife field journal</p></div>", unsafe_allow_html=True)
    summary = observations.summary()
    col1, col2 = st.sidebar.columns(2)
    col1.metric("XP", summary["total_xp"])
    col2.metric("Species", f"{summary['discovered_species']}/{summary['total_species']}")
    page = st.sidebar.radio("Go to", PAGES, key="page",
                            format_func=lambda p: f"{PAGE_ICONS[p]}  {p}")
    scenario = None
    if config.is_mock:
        with st.sidebar.expander("Demo settings"):
            choice = st.selectbox("Mock result",
                                  [AUTO] + [SCENARIO_LABELS[s] for s in SCENARIOS],
                                  key="scenario",
                                  help="Force a specific demo result to see each screen state.")
        if choice != AUTO:
            scenario = next(s for s, label in SCENARIO_LABELS.items() if label == choice)
    st.sidebar.caption(("🧪 Demo mode (mock predictions)" if config.is_mock
                        else "Real mode · ConvNeXt-Small 384"))
    return page, scenario


def main():
    st.set_page_config(page_title="WildQuest", page_icon="🦝", layout="wide")
    inject_css()
    try:
        config = load_config(sys.argv[1:])
    except ValueError as exc:
        st.error(str(exc))
        return
    try:
        user_id = local_user_id(config)
    except OSError as exc:
        st.error(f"WildQuest could not create its data folder {config.data_dir} ({exc}). "
                 "Choose a writable folder with --data-dir.")
        return
    observations = ObservationProvider(config.db_path, config.gamification_config, user_id,
                                       is_mock=config.is_mock)
    try:
        IdentificationStore(observations)  # Check journal mode before rendering its contents.
        page, scenario = sidebar(observations, config)
        if config.is_mock:
            st.info("🧪 **Demo mode.** Predictions on this screen are mock data, not real "
                    "model output. Demo observations are saved to a separate demo database.")
        if page in PAGES[:2]:
            identify.render(config, observations, scenario, get_inference,
                            discovery=page == "Wildlife Discovery")
        elif page == "Review":
            review.render(config, observations)
        elif page == "Collection":
            collection.render(observations)
        elif page == "History":
            history.render(config, observations)
        else:
            profile.render(config, observations)
    except StorageError as exc:
        st.error(f"⚠️ {exc}")
        st.caption("Once the journal is available, reload to check your saved observations.")


main()
