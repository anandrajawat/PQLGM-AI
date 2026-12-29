"""Semantic status pills, risk badges & compliance tags (never color-only)."""
from __future__ import annotations

import streamlit as st

from ui.theme import PALETTE, RISK_META


def risk_badge_html(level: str) -> str:
    key = (level or "").strip().lower()
    meta = RISK_META.get(key)
    if meta is None:
        if "crit" in key:
            meta = RISK_META["critical"]
        elif "high" in key:
            meta = RISK_META["high"]
        elif "med" in key or "mod" in key or "part" in key:
            meta = RISK_META["moderate"]
        elif "low" in key or "min" in key or "pass" in key or "align" in key or "comp" in key:
            meta = RISK_META["low"]
        else:
            meta = {"label": (level or "INFO").upper(), "color": PALETTE["accent_primary"], "bg": "rgba(56,189,248,0.12)", "border": "rgba(56,189,248,0.35)"}
    return (
        f'<span class="pq-badge" style="color:{meta["color"]};background:{meta["bg"]};'
        f'border-color:{meta["border"]};">{meta["label"]}</span>'
    )


def render_risk_badge(level: str) -> None:
    st.markdown(risk_badge_html(level), unsafe_allow_html=True)


def render_status_indicator(label: str, state_text: str, ok: bool = True) -> None:
    color = PALETTE["success"] if ok else PALETTE["warning"]
    st.markdown(
        f'<span class="pq-pill"><span class="pq-dot" style="background:{color};"></span>'
        f'<span>{label}:</span><strong style="color:#F8FAFC;">{state_text}</strong></span>',
        unsafe_allow_html=True,
    )


def render_compliance_status(status: str) -> None:
    render_risk_badge(status)
