"""Standardized enterprise Plotly chart theming & container helpers."""
from __future__ import annotations

from typing import Any, Dict

import plotly.graph_objects as go
import streamlit as st

from ui.theme import PALETTE


def style_plotly_chart(
    fig: go.Figure,
    title: str | None = None,
    height: int = 340,
    x_title: str | None = None,
    y_title: str | None = None,
    show_legend: bool = True,
    left_margin: int = 56,
) -> go.Figure:
    layout: Dict[str, Any] = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#111827",
        font=dict(family="Inter, -apple-system, sans-serif", color="#CBD5E1", size=11),
        height=height,
        showlegend=show_legend,
        margin=dict(t=42 if title else 22, r=18, b=48, l=left_margin),
        xaxis=dict(
            gridcolor="#1E293B",
            zerolinecolor="#263449",
            linecolor="#263449",
            tickfont=dict(color="#94A3B8", size=10),
            title_font=dict(color="#CBD5E1", size=11),
        ),
        yaxis=dict(
            gridcolor="#1E293B",
            zerolinecolor="#263449",
            linecolor="#263449",
            tickfont=dict(color="#94A3B8", size=10),
            title_font=dict(color="#CBD5E1", size=11),
        ),
        legend=dict(
            bgcolor="rgba(17,24,39,0.75)",
            bordercolor="#263449",
            borderwidth=0,
            font=dict(size=10, color="#CBD5E1"),
        ),
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor=PALETTE["accent_primary"],
            font=dict(color="#F8FAFC", size=11),
        ),
    )
    if title:
        layout["title"] = dict(text=title, x=0.01, xanchor="left", font=dict(size=12.5, color="#F8FAFC"))
    if x_title:
        layout["xaxis"]["title"] = x_title
    if y_title:
        layout["yaxis"]["title"] = y_title
    fig.update_layout(**layout)
    return fig


def render_chart(fig: go.Figure, **kwargs: Any) -> None:
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "responsive": True}, **kwargs)
