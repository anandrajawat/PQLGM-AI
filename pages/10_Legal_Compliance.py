"""Page 10: Legal Compliance Intelligence (Source-Grounded RAG)."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from core.data_loader import load_core_artifacts
from core.model_loader import get_legal_rag
from core.theme import integrity_note, kpi_card, setup_page

setup_page("Legal Compliance Intelligence", "Source-grounded RAG over NIST FIPS 203/204/205, NIST CSF 2.0, EU AI Act, GDPR, FATF, and India DPDP/IT Act/CERT-In.")

rag = get_legal_rag()
rag_eval = load_core_artifacts()["rag_eval"]

c1, c2, c3 = st.columns(3)
with c1:
    kpi_card("Indexed Provisions", str(len(rag.provisions)), f"Backend: {rag.vector_backend}")
with c2:
    kpi_card("EXP-09 Recall@3", f"{rag_eval.get('recall_at_3', 0):.2f}", f"MRR: {rag_eval.get('mrr', 0):.2f}", "#34d399")
with c3:
    kpi_card("Documented Conflicts", str(len(rag.conflicts)), "Cross-jurisdictional tensions", "#fbbf24")

tab1, tab2 = st.tabs(["Semantic Provision Search", "Browse All Authoritative Provisions"])

with tab1:
    q = st.text_input("Query (e.g., technical finding, algorithm, or regulation)", "Replace RSA-2048 blockchain signatures under GDPR and India DPDP Act")
    f1, f2, f3 = st.columns(3)
    jur = f1.selectbox("Jurisdiction Filter", ["all", "European Union", "India", "United States", "Global"])
    risk = f2.selectbox("Risk Level Filter", ["all", "Critical", "High", "Medium"])
    topk = f3.slider("Top-K Provisions", 1, 10, 5)

    res = rag.retrieve(q, top_k=topk, jurisdiction=jur, risk_level=risk)
    for h in res["results"]:
        with st.container(border=True):
            st.markdown(f"**{h['framework']}** — `{h['applicable_provision']}` *(similarity: {h['similarity_score']:.3f})*")
            st.caption(f"Jurisdiction: {h['jurisdiction']} | Effective: {h['effective_date']} | Status: {h['review_status']}")
            st.write(h["requirement"])
            st.markdown(f"**Cryptographic Control:** `{h['cryptographic_control']}`")
            st.markdown(f"Official source: [{h['source_url']}]({h['source_url']})")

    if res.get("regulatory_conflicts_and_uncertainties"):
        st.warning("**Identified Regulatory Conflicts & Uncertainties:**")
        for cf in res["regulatory_conflicts_and_uncertainties"]:
            st.markdown(f"- **{' vs '.join(cf['frameworks'])}:** {cf['description']} *Mitigation:* {cf['mitigation']}")

    st.download_button(
        "Export Citation-Grounded Compliance Mapping (JSON)",
        data=json.dumps(res, indent=2).encode("utf-8"),
        file_name="pqlgm_ai_legal_mapping.json",
        mime="application/json",
    )

with tab2:
    st.dataframe(pd.DataFrame(rag.provisions)[["provision_id", "framework", "jurisdiction", "effective_date", "review_status", "source_url"]], width="stretch")

integrity_note("Source-grounded research retrieval only — never invents citations, does NOT constitute legal advice, and does NOT claim automatic regulatory compliance.")
