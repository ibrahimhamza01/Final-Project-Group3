"""History page: every stored observation, with thumbnails and filters."""

import streamlit as st

from app.components import (DISCOVERY_SOURCE_LABELS, MODEL_ACCEPTED_LABEL, OUTCOME_LABELS, REVIEW_LABELS, STATUS_LABELS,
                            confidence_text, nice_time, page_header)
from app.identification_store import IdentificationStore
from app.photos import thumbnail_data_uri
from app.species import SPECIES

FILTER_STATUS_LABELS = {**STATUS_LABELS, "VERIFIED": "Accepted"}


def display_class(row):
    return row["verified_class_id"] if row.get("verified_class_id") is not None else row["class_id"]


def filter_history(rows, class_ids=(), statuses=()):
    """Keep rows matching any selected species and any selected status (empty = all)."""
    return [r for r in rows
            if (not class_ids or display_class(r) in class_ids)
            and (not statuses or r["status"] in statuses)]


def table_rows(rows, photo_dir, *, sources=None):
    sources = sources or {}
    return [{
        "Photo": thumbnail_data_uri(photo_dir, r.get("image_ref")),
        "Photo source": DISCOVERY_SOURCE_LABELS[sources.get(r.get("request_id"))],
        "When": nice_time(r["observed_at"]),
        "Accepted species": (SPECIES[display_class(r)].common_name if r["status"] == "VERIFIED" else "—"),
        "Model suggestion": SPECIES[r["class_id"]].common_name,
        "Model confidence": confidence_text(r["confidence"]),
        "Status": MODEL_ACCEPTED_LABEL if r.get("automatic_policy") else STATUS_LABELS.get(r["status"], r["status"]),
        "Decision": (r["automatic_policy"] if r.get("automatic_policy") else
                     REVIEW_LABELS.get(r.get("review_decision"), "Historical" if r["status"] != "NEEDS_REVIEW" else "—")),
        "Reviewer": r.get("reviewer_id"),
        "Reviewed": nice_time(r.get("reviewed_at")),
        "Reason": r.get("review_reason"),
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
        st.info("No observations yet. Submit a photo in Wildlife Discovery to start your field journal.")
        return
    seen = sorted({display_class(r) for r in rows}, key=lambda c: SPECIES[c].common_name)
    f1, f2 = st.columns(2)
    species = f1.multiselect("Species", seen, format_func=lambda c: SPECIES[c].common_name,
                             key="history_species", placeholder="All species")
    statuses = f2.multiselect("Status", list(FILTER_STATUS_LABELS), format_func=FILTER_STATUS_LABELS.get,
                              key="history_status", placeholder="All statuses")
    shown = filter_history(rows, species, statuses)
    pending = sum(r["status"] == "NEEDS_REVIEW" for r in shown)
    st.caption(f"Showing {len(shown)} of {len(rows)} observations"
               + (f" · {pending} awaiting a decision on the Review page" if pending else ""))
    if any(row.get("automatic_policy") for row in shown):
        st.caption("Model acceptance can be wrong. Model-accepted entries are final in this version.")
    if not shown:
        st.info("No observations match these filters.")
        return
    row_height = 56 if any(r.get("image_ref") for r in shown) else 35
    sources = IdentificationStore(observations).discovery_sources(observations.user_id)
    st.dataframe(
        table_rows(shown, config.photo_dir, sources=sources), hide_index=True, width="stretch",
        height=min(row_height * len(shown) + 38 + 3, 640), row_height=row_height,
        column_config={
            "Photo": st.column_config.ImageColumn("Photo", width="small"),
            "XP": st.column_config.NumberColumn("XP", format="%d"),
        })
