"""Profile page: progress at a glance and recent discoveries."""

import streamlit as st

from app.components import GROUP_ICONS, MODEL_ACCEPTED_LABEL, nice_time, page_header, pct
from app.photos import photo_path
from app.species import SPECIES


def recent_discoveries(rows, limit=5):
    """The most recent first discoveries, newest first."""
    discoveries = [r for r in rows if r.get("outcome") == "FIRST_DISCOVERY"]
    return sorted(discoveries, key=lambda r: r.get("reviewed_at") or r.get("created_at", ""),
                  reverse=True)[:limit]


def render(config, observations):
    summary = observations.summary()
    page_header("Your profile", f"Local explorer profile · {observations.user_id}")
    cols = st.columns(5)
    cols[0].metric("Total XP", summary["total_xp"])
    cols[1].metric("Species", f"{summary['discovered_species']}/{summary['total_species']}")
    cols[2].metric("Observations", summary["observations"])
    cols[3].metric("Accepted", summary["verified"])
    cols[4].metric("Pending review", summary["needs_review"])
    progress = summary["discovered_species"] / summary["total_species"]
    st.progress(progress, text=f"Collection {pct(progress)} complete")

    st.subheader("Recent discoveries")
    recent = recent_discoveries(observations.history())
    if not recent:
        st.info("No discoveries yet. Verify a wildlife sighting to start your collection.")
        return
    for row in recent:
        sp = SPECIES[row["verified_class_id"]]
        with st.container(border=True):
            left, right = st.columns([1, 5], vertical_alignment="center")
            path = photo_path(config.photo_dir, row.get("image_ref"))
            if path:
                left.image(str(path), width="stretch")
            else:
                left.markdown(f"<div style='font-size:2.2rem;text-align:center'>"
                              f"{GROUP_ICONS.get(sp.group, '')}</div>", unsafe_allow_html=True)
            right.markdown(f"<span class='wq-species'>{sp.common_name}</span> · "
                           f"<span class='wq-sci'>{sp.scientific_name}</span>",
                           unsafe_allow_html=True)
            discovered_at = row["reviewed_at"] or row["created_at"]
            source = f" · {MODEL_ACCEPTED_LABEL}" if row.get("automatic_policy") else ""
            right.caption(f"Discovered {nice_time(discovered_at)} · +{row['xp_awarded']} XP{source}")
