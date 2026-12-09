"""Shared look-and-feel for the WildQuest app: styles, badges, labels and formatting.

Colors come from .streamlit/config.toml; this module adds the few styles the theme
cannot express (status pills, species cards, the page header).
"""

from datetime import datetime
from html import escape

import streamlit as st

GROUP_ICONS = {"Bird": "🐦", "Mammal": "🦊", "Reptile": "🐢", "Amphibian": "🐸"}
GROUP_ORDER = ("Bird", "Mammal", "Reptile", "Amphibian")

# Status is always shown as icon + word, never by color alone.
STATUS_LABELS = {"VERIFIED": "✅ Verified", "NEEDS_REVIEW": "🕒 Pending verification",
                 "REJECTED": "❌ Rejected"}
OUTCOME_LABELS = {"FIRST_DISCOVERY": "New species discovered", "NEW_ENCOUNTER": "New encounter",
                  "SAME_ENCOUNTER": "Same encounter", "DAILY_LIMIT_REACHED": "Daily limit reached",
                  "PENDING_REVIEW": "Pending verification", "REJECTED": "Rejected",
                  "DUPLICATE_REQUEST": "Already recorded",
                  "NO_XP": "No XP (repeat encounter or daily limit)"}
REVIEW_LABELS = {"APPROVE": "Approved suggestion", "CORRECT_AND_APPROVE": "Corrected and approved",
                 "REJECT_UNSUPPORTED": "Unsupported species", "REJECT_INVALID": "Invalid or unidentifiable"}
DISCOVERY_SOURCE_LABELS = {"upload": "Uploaded photograph", "camera": "Live camera capture",
                           None: "Source not recorded"}
MODEL_ACCEPTED_LABEL = "Model accepted"

_CSS = """
<style>
.wq-hero {padding: 0.2rem 0 0.8rem 0; border-bottom: 1px solid #D9CFB8; margin-bottom: 1rem;}
.wq-hero h1 {font-family: Georgia, 'Times New Roman', serif; margin: 0; font-size: 2.1rem;}
.wq-hero p {color: #4A5A45; margin: 0.2rem 0 0 0;}
.wq-pill {display: inline-block; padding: 0.1rem 0.6rem; border-radius: 999px;
          font-size: 0.85rem; font-weight: 600; border: 1px solid transparent;}
.wq-VERIFIED {background: #DCEFD9; color: #1E5128; border-color: #A9D3A2;}
.wq-NEEDS_REVIEW {background: #FCEFCF; color: #6B4A00; border-color: #E8CF8A;}
.wq-REJECTED {background: #F6D9D5; color: #7A1F12; border-color: #E3AAA1;}
.wq-xp {font-weight: 700; color: #2E6B3F;}
.wq-species {font-family: Georgia, 'Times New Roman', serif; font-size: 1.15rem; font-weight: 700;}
.wq-sci {font-style: italic; color: #4A5A45;}
.wq-locked {color: #6E7A68;}
</style>
"""


def inject_css():
    st.markdown(_CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str = ""):
    sub = f"<p>{escape(subtitle)}</p>" if subtitle else ""
    st.markdown(f"<div class='wq-hero'><h1>{escape(title)}</h1>{sub}</div>",
                unsafe_allow_html=True)


def status_badge(status: str, *, model_accepted: bool = False) -> str:
    """HTML pill with an icon and a word, for st.markdown(..., unsafe_allow_html=True)."""
    label = MODEL_ACCEPTED_LABEL if model_accepted else STATUS_LABELS.get(status, status)
    return f"<span class='wq-pill wq-{escape(status)}'>{escape(label)}</span>"


def xp_text(outcome: dict) -> str:
    """One line explaining the XP an observation earned, including why it was zero."""
    if outcome.get("error"):
        return f"⚠️ Not saved: {outcome['error']}"
    label = OUTCOME_LABELS.get(outcome["outcome"], outcome["outcome"])
    if outcome["xp_awarded"]:
        star = "🌟 " if outcome.get("new_species") else ""
        return f"{star}**+{outcome['xp_awarded']} XP** · {label}"
    return f"**0 XP** · {outcome.get('reason') or label}"


def pct(value) -> str:
    return "—" if value is None else f"{value * 100:.0f}%"


def confidence_text(value) -> str:
    if 0 < value < 0.0001:
        return "<0.01%"
    return f"{value:.2%}"


def nice_time(text) -> str:
    try:
        moment = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
        return moment.astimezone().strftime("%b %d, %Y %H:%M")
    except (TypeError, ValueError):
        return text or "—"
