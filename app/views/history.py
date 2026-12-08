"""History page: every stored observation, with thumbnails and filters."""

import streamlit as st

from app.components import OUTCOME_LABELS, STATUS_LABELS, nice_time, page_header, pct
from app.photos import thumbnail_data_uri
from app.species import SPECIES


def filter_history(rows, class_ids=(), statuses=()):
    """Keep rows matching any selected species and any selected status (empty = all)."""
    return [r for r in rows
            if (not class_ids or r["class_id"] in class_ids)
            and (not statuses or r["status"] in statuses)]


def table_rows(rows, photo_dir):
    return [{
        "Photo": thumbnail_data_uri(photo_dir, r.get("image_ref")),
        "When": nice_time(r["observed_at"]),
        "Species": SPECIES[r["class_id"]].common_name,
        "Confidence": r["confidence"],
        "Status": STATUS_LABELS.get(r["status"], r["status"]),
        "Result": OUTCOME_LABELS.get(r["outcome"], r["outcome"]),
        "XP": r["xp_awarded"],
        "Encounter": f"#{r['encounter_id']}" if r.get("encounter_id") else "—",
        # Precise coordinates are never shown, only whether a location was shared.
        "Location": "📍 Shared" if r.get("latitude") is not None else "—",
    } for r in rows]


def render(config, observations):
    page_header("Observation history", "Every animal you've recorded, newest first.")
    rows = observations.history()
    if not rows:
        st.info("No observations yet. Submit a camera capture in Wildlife Discovery to start your field journal.")
        return
    seen = sorted({r["class_id"] for r in rows}, key=lambda c: SPECIES[c].common_name)
    f1, f2 = st.columns(2)
    species = f1.multiselect("Species", seen, format_func=lambda c: SPECIES[c].common_name,
                             key="history_species", placeholder="All species")
    statuses = f2.multiselect("Status", list(STATUS_LABELS), format_func=STATUS_LABELS.get,
                              key="history_status", placeholder="All statuses")
    shown = filter_history(rows, species, statuses)
    pending = sum(r["status"] == "NEEDS_REVIEW" for r in shown)
    st.caption(f"Showing {len(shown)} of {len(rows)} observations"
               + (f" · {pending} pending review (not counted as discoveries)" if pending else ""))
    if not shown:
        st.info("No observations match these filters.")
        return
    row_height = 56 if any(r.get("image_ref") for r in shown) else 35
    st.dataframe(
        table_rows(shown, config.photo_dir), hide_index=True, width="stretch",
        height=min(row_height * len(shown) + 38 + 3, 640), row_height=row_height,
        column_config={
            "Species": "Suggested / verified species",
            "Photo": st.column_config.ImageColumn("Photo", width="small"),
            "Confidence": st.column_config.ProgressColumn("Confidence", min_value=0,
                                                          max_value=1, format="percent"),
            "XP": st.column_config.NumberColumn("XP", format="%d"),
        })