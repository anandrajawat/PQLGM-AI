"""PQLGM-AI — Enterprise Streamlit Console Entry Point.

Uses native grouped `st.navigation()` with Material vector icons (zero emojis)
and delegates directly to pre-trained inference modules (`models/`).

Launch:
    streamlit run app.py
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import streamlit as st

from ui.components import inject_global_styles, render_sidebar_brand

st.set_page_config(
    page_title="PQLGM-AI — Post-Quantum Cryptographic Intelligence",
    page_icon=":material/shield:",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_global_styles()
render_sidebar_brand()

PAGES = {
    "OVERVIEW": [
        st.Page("pages/01_Executive_Dashboard.py", title="Executive Dashboard", icon=":material/dashboard:", default=True),
    ],
    "CRYPTOGRAPHIC INTELLIGENCE": [
        st.Page("pages/02_Cryptographic_Analyzer.py", title="Cryptographic Analyzer", icon=":material/key:"),
        st.Page("pages/03_Quantum_Threat_Intelligence.py", title="Quantum Threat Intelligence", icon=":material/radar:"),
        st.Page("pages/06_PQC_Benchmark_Laboratory.py", title="PQC Benchmark Laboratory", icon=":material/speed:"),
        st.Page("pages/08_Migration_Planner.py", title="Migration Planner", icon=":material/alt_route:"),
    ],
    "ARTIFICIAL INTELLIGENCE": [
        st.Page("pages/04_AI_Threat_Prediction.py", title="AI Threat Prediction", icon=":material/psychology:"),
        st.Page("pages/05_QACIN_Model_Laboratory.py", title="QACIN Model Laboratory", icon=":material/layers:"),
        st.Page("pages/09_Explainable_AI.py", title="Explainable AI (SHAP)", icon=":material/analytics:"),
    ],
    "BLOCKCHAIN SECURITY": [
        st.Page("pages/07_Blockchain_Security.py", title="Blockchain Security", icon=":material/link:"),
    ],
    "LEGAL GOVERNANCE": [
        st.Page("pages/10_Legal_Compliance.py", title="Legal Compliance Intel", icon=":material/gavel:"),
        st.Page("pages/11_Governance_Assessment.py", title="Governance Assessment", icon=":material/verified_user:"),
    ],
    "RESEARCH MANAGEMENT": [
        st.Page("pages/12_Dataset_Explorer.py", title="Dataset Explorer", icon=":material/database:"),
        st.Page("pages/13_Experiment_Manager.py", title="Experiment Manager", icon=":material/science:"),
        st.Page("pages/14_Research_Reports.py", title="Research Reports", icon=":material/description:"),
    ],
}

nav = st.navigation(PAGES, position="sidebar", expanded=True)

with st.sidebar:
    st.divider()
    st.caption("Runtime: Inference-Only (`models/`)")
    st.caption("Crypto Engine: OpenSSL 4.1.0 · PQClean")
    st.caption("No observed real-world quantum attacks recorded.")

nav.run()
