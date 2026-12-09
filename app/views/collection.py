"""Collection page: all 25 species, discovered or not, with search and filters."""

import streamlit as st

from app.components import GROUP_ICONS, GROUP_ORDER, nice_time, page_header, pct
from app.species import SPECIES

SHOW_OPTIONS = ("All species", "Discovered", "Not yet discovered")


def filter_species(entries, query="", group="All groups", show=SHOW_OPTIONS[0]):
    """Filter collection entries by a name search, animal group and discovery state."""
    query = query.strip().lower()
    kept = []
    for entry in entries:
        sp = SPECIES[entry["class_id"]]
        if query and query not in sp.common_name.lower() and query not in sp.scientific_name.lower():
            continue
        if group != "All groups" and sp.group != group:
            continue
        if show == "Discovered" and not entry["discovered"]:
            continue
        if show == "Not yet discovered" and entry["discovered"]:
            continue
        kept.append(entry)
    return kept


def _card(entry):
    sp = SPECIES[entry["class_id"]]
    with st.container(border=True):
        if entry["discovered"]:
            st.markdown(f"{GROUP_ICONS.get(sp.group, '')} <span class='wq-species'>"
                        f"{sp.common_name}</span><br><span class='wq-sci'>{sp.scientific_name}"
                        "</span>", unsafe_allow_html=True)
            accepted = f" · {entry['model_accepted']} model accepted" if entry["model_accepted"] else ""
            st.caption(f"First seen {nice_time(entry['first_seen'])}  \n"
                       f"{entry['verified_observations']} accepted in {entry['encounters']} "
                       f"encounter{'s' if entry['encounters'] != 1 else ''}{accepted}")
        else:
            st.markdown(f"🔒 <span class='wq-species wq-locked'>{sp.common_name}</span><br>"
                        f"<span class='wq-sci'>{sp.scientific_name}</span>",
                        unsafe_allow_html=True)
            pending = entry["pending_review"]
            st.caption(f"Not discovered yet{f' · {pending} awaiting review' if pending else ''}")


def render(observations):
    collection, summary = observations.progress()
    page_header("Field guide collection",
                f"{collection['discovered']} of {collection['total_species']} DMV species "
                f"discovered ({pct(collection['progress'])})")
    cols = st.columns(4)
    cols[0].metric("Species discovered",
                   f"{collection['discovered']}/{collection['total_species']}")
    cols[1].metric("Total XP", summary["total_xp"])
    cols[2].metric("Accepted observations", summary["verified"])
    cols[3].metric("Awaiting review", summary["needs_review"])
    st.progress(collection["progress"])

    f1, f2, f3 = st.columns([2, 1, 1])
    query = f1.text_input("Search species", placeholder="e.g. heron or Procyon", key="search")
    group = f2.selectbox("Group", ("All groups",) + GROUP_ORDER, key="group")
    show = f3.selectbox("Show", SHOW_OPTIONS, key="show")
    entries = filter_species(collection["species"], query, group, show)
    if not entries:
        st.info("No species match these filters.")
        return
    for grp in GROUP_ORDER:
        members = [e for e in entries if SPECIES[e["class_id"]].group == grp]
        if not members:
            continue
        found = sum(e["discovered"] for e in members)
        st.subheader(f"{GROUP_ICONS[grp]} {grp}s · {found}/{len(members)}")
        grid = st.columns(4)
        for i, entry in enumerate(members):
            with grid[i % 4]:
                _card(entry)
