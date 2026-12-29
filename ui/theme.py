"""Design tokens and semantic color palette for PQLGM-AI."""
from __future__ import annotations

PALETTE = {
    "bg_app": "#0B1120",
    "bg_secondary": "#111827",
    "bg_sidebar": "#0F172A",
    "bg_card": "#172235",
    "bg_card_hover": "#1E2D45",
    "border": "#263449",
    "border_subtle": "#1E293B",
    "accent_primary": "#38BDF8",
    "accent_secondary": "#818CF8",
    "success": "#22C55E",
    "warning": "#F59E0B",
    "high": "#F97316",
    "critical": "#EF4444",
    "text_primary": "#F8FAFC",
    "text_secondary": "#94A3B8",
    "text_muted": "#64748B",
}

RISK_META = {
    "critical": {"label": "CRITICAL", "color": "#EF4444", "bg": "rgba(239,68,68,0.14)", "border": "rgba(239,68,68,0.40)"},
    "high": {"label": "HIGH", "color": "#F97316", "bg": "rgba(249,115,22,0.14)", "border": "rgba(249,115,22,0.40)"},
    "medium": {"label": "MODERATE", "color": "#F59E0B", "bg": "rgba(245,158,11,0.14)", "border": "rgba(245,158,11,0.40)"},
    "moderate": {"label": "MODERATE", "color": "#F59E0B", "bg": "rgba(245,158,11,0.14)", "border": "rgba(245,158,11,0.40)"},
    "low": {"label": "LOW", "color": "#22C55E", "bg": "rgba(34,197,94,0.14)", "border": "rgba(34,197,94,0.40)"},
    "minimal": {"label": "MINIMAL", "color": "#22C55E", "bg": "rgba(34,197,94,0.14)", "border": "rgba(34,197,94,0.40)"},
    "maintain": {"label": "MAINTAIN", "color": "#38BDF8", "bg": "rgba(56,189,248,0.14)", "border": "rgba(56,189,248,0.40)"},
}

CHART_SERIES = ["#38BDF8", "#818CF8", "#22C55E", "#F59E0B", "#F97316", "#EF4444", "#A78BFA", "#14B8A6"]
