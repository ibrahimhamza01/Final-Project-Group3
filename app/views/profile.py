"""Profile page: progress at a glance and recent discoveries."""

import streamlit as st

from app.components import GROUP_ICONS, nice_time, page_header, pct
from app.photos import photo_path
from app.species import SPECIES


def recent_discoveries(rows, limit=5):
    """The most recent first discoveries, newest first."""
    return [r for r in rows if r.get("outcome") == "FIRST_DISCOVERY"][:limit]


def render(config, observations):
    summary = observations.summary()
    page_header("Your profile", f"Local explorer profile · {observations.user_id}")
    cols = st.columns(5)
    cols[0].metric("Total XP", summary["total_xp"])
    cols[1].metric("Species", f"{summary['discovered_species']}/{summary['total_species']}")
    cols[2].metric("Observations", summary["observations"])
    cols[3].metric("Verified", summary["verified"])
    cols[4].metric("Pending review", summary["needs_review"])
    progress = summary["discovered_species"] / summary["total_species"]
    st.progress(progress, text=f"Collection {pct(progress)} complete")

    st.subheader("Recent discoveries")
    recent = recent_discoveries(observations.history())
    if not recent:
        st.info("No discoveries yet. Your first verified sighting of each species earns "
                "100 XP.")
        return
    for row in recent:
        sp = SPECIES[row["class_id"]]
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
            right.caption(f"Discovered {nice_time(row['observed_at'])} · "
                          f"+{row['xp_awarded']} XP · confidence {pct(row['confidence'])}")