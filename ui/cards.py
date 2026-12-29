"""Reusable KPI card & state-box components for PQLGM-AI."""
from __future__ import annotations

import streamlit as st

from ui.status import risk_badge_html
from ui.theme import PALETTE


def render_kpi_card(
    label: str,
    value: str,
    description: str = "",
    accent: str | None = None,
    badge: str | None = None,
) -> None:
    acc = accent or PALETTE["accent_primary"]
    badge_html = risk_badge_html(badge) if badge else ""
    st.markdown(
        f"""
        <div class="pq-kpi" style="--kpi-accent:{acc};">
          <div class="pq-kpi-top">
            <span class="pq-kpi-label">{label}</span>
            {badge_html}
          </div>
          <div class="pq-kpi-val">{value}</div>
          <div class="pq-kpi-sub">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, message: str) -> None:
    st.markdown(f'<div class="pq-state-box"><strong style="color:#F8FAFC;">{title}</strong><br/>{message}</div>', unsafe_allow_html=True)


def render_error_state(message: str) -> None:
    st.error(message)


def render_notice(text: str) -> None:
    st.markdown(f'<div class="pq-notice"><strong>Scientific Integrity:</strong> {text}</div>', unsafe_allow_html=True)
