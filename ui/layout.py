"""Global console shell, compact status header, and section layout helpers."""
from __future__ import annotations

import streamlit as st

from core.config import DATA_DIR, MODELS_DIR
from ui.styles import ENTERPRISE_CSS


def inject_global_styles() -> None:
    st.markdown(ENTERPRISE_CSS, unsafe_allow_html=True)


def render_console_topbar() -> None:
    full_ds = (DATA_DIR / "integrated_pqctid.parquet").exists()
    qacin_ok = (MODELS_DIR / "qacin_full.pt").exists()
    xgb_ok = (MODELS_DIR / "xgboost_vuln.joblib").exists()
    ds_label = "PQCTID 250K" if full_ds else "Sample Mode"
    ds_dot = "#22C55E" if full_ds else "#F59E0B"
    mdl_label = "QACIN + XGB Ready" if (qacin_ok and xgb_ok) else "Partial Models"
    mdl_dot = "#22C55E" if (qacin_ok and xgb_ok) else "#F59E0B"

    st.markdown(
        f"""
        <div class="pq-topbar" role="banner">
          <div class="pq-topbar-left">
            <span class="pq-topbar-eyebrow">Enterprise Cryptographic Intelligence Console</span>
            <span class="pq-topbar-name">Post-Quantum Legal Governance of AI-Driven Blockchain Ecosystems</span>
          </div>
          <div class="pq-topbar-pills">
            <span class="pq-pill"><span class="pq-dot" style="background:{ds_dot};"></span>Dataset: {ds_label}</span>
            <span class="pq-pill"><span class="pq-dot" style="background:{mdl_dot};"></span>Models: {mdl_label}</span>
            <span class="pq-pill"><span class="pq-dot" style="background:#38BDF8;"></span>Mode: Inference-Only</span>
            <span class="pq-pill">v1.0.0</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_brand() -> None:
    with st.sidebar:
        st.markdown(
            """
            <div class="pq-brand">
              <div class="pq-brand-mark">RESEARCH CONSOLE</div>
              <div class="pq-brand-title">PQLGM-AI</div>
              <div class="pq-brand-sub">Post-Quantum Legal Governance &amp; Cryptographic Intelligence</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_page_header(title: str, description: str, include_topbar: bool = True) -> None:
    inject_global_styles()
    if include_topbar:
        render_console_topbar()
    st.markdown(
        f"""
        <div class="pq-page-header">
          <h1 class="pq-page-title">{title}</h1>
          <p class="pq-page-desc">{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, meta: str = "") -> None:
    meta_html = f'<span class="pq-section-meta">{meta}</span>' if meta else ""
    st.markdown(
        f'<div class="pq-section-hdr"><span class="pq-section-title">{title}</span>{meta_html}</div>',
        unsafe_allow_html=True,
    )
