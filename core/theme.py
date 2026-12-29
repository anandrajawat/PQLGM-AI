"""Enterprise UI compatibility bridge delegating directly to `ui/` design system.

Ensures consistent design across all 14 pages without duplicating CSS or calling
`st.set_page_config()` inside multipage `st.navigation()` child scripts.
"""
from __future__ import annotations

import plotly.graph_objects as go

from ui.components import (
    render_kpi_card,
    render_notice,
    render_page_header,
    style_plotly_chart,
)


def setup_page(title: str, subtitle: str, page_title: str | None = None, icon: str = "") -> None:
    # Emoji icons intentionally ignored in enterprise mode; clean typography only.
    render_page_header(title=title, description=subtitle, include_topbar=True)


def kpi_card(label: str, value: str, sub: str = "", accent: str = "#38BDF8", badge: str | None = None) -> None:
    render_kpi_card(label=label, value=value, description=sub, accent=accent, badge=badge)


def integrity_note(text: str) -> None:
    render_notice(text)


def apply_plotly_theme(fig: go.Figure, height: int = 340, title: str | None = None) -> go.Figure:
    return style_plotly_chart(fig, title=title, height=height)
