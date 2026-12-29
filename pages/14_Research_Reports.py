"""Page 14: Research Reports & Publication Figures."""
from __future__ import annotations

import json

import streamlit as st

from core.config import BENCH_DIR, EVAL_DIR, ROOT_DIR, VIZ_DIR
from core.theme import integrity_note, setup_page
from reports.pdf_generator import build_executive_pdf

setup_page("Research Reports", "Download executive PDF reports, CSV benchmarks, JSON metrics, and inspect all 12 publication-grade graphs.")

c1, c2, c3, c4 = st.columns(4)
with c1:
    pdf_bytes = build_executive_pdf()
    st.download_button("Download Executive PDF", pdf_bytes, "PQLGM-AI_Executive_Research_Report.pdf", "application/pdf", type="primary")
with c2:
    bench_csv = BENCH_DIR / "openssl_benchmarks_summary.csv"
    if bench_csv.exists():
        st.download_button("OpenSSL Benchmarks (CSV)", bench_csv.read_bytes(), "PQLGM-AI_OpenSSL_Benchmarks.csv", "text/csv")
with c3:
    q_json = EVAL_DIR / "qacin_evaluation.json"
    if q_json.exists():
        st.download_button("QACIN Metrics (JSON)", q_json.read_bytes(), "qacin_evaluation.json", "application/json")
with c4:
    b_json = EVAL_DIR / "baseline_evaluation.json"
    if b_json.exists():
        st.download_button("Baseline Metrics (JSON)", b_json.read_bytes(), "baseline_evaluation.json", "application/json")

rep_md = ROOT_DIR / "reports" / "FINAL_EXPERIMENT_REPORT.md"
if rep_md.exists():
    with st.expander("Read Full Experiment Report (EXP-01..EXP-10)"):
        st.markdown(rep_md.read_text(encoding="utf-8"))

st.markdown("### Publication-Grade Data Visualizations (`visualizations/`)")
pngs = sorted(VIZ_DIR.glob("*.png")) if VIZ_DIR.exists() else []
if pngs:
    for i in range(0, len(pngs), 2):
        cols = st.columns(2)
        for col, p in zip(cols, pngs[i : i + 2]):
            col.image(str(p), caption=p.stem.replace("_", " "), width="stretch")
else:
    st.info("No PNG graphs found in `visualizations/`. Run `python3 visualizations/generate_visualizations.py`.")

integrity_note("All downloadable reports and visualizations are generated strictly from verified project artifacts.")
