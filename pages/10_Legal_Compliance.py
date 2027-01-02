"""Page 10: Legal Compliance Intelligence (Source-Grounded RAG v2.0)."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from core.data_loader import load_core_artifacts
from core.model_loader import get_legal_rag
from core.theme import integrity_note, kpi_card, setup_page

setup_page("Legal Compliance Intelligence", "Source-grounded RAG over 17 provisions mapped from 11 official instruments (binding law, voluntary standards, and guidance explicitly separated).")

rag = get_legal_rag()
rag_eval = load_core_artifacts()["rag_eval"]

c1, c2, c3, c4 = st.columns(4)
with c1:
    kpi_card("Indexed Provisions", str(len(rag.provisions)), f"{rag.metadata.get('instrument_count', 11)} official instruments")
with c2:
    kpi_card("Recall@3 (EXP-19)", f"{rag_eval.get('recall_at_3', 0):.2f}", f"n={rag_eval.get('num_queries', 0)} curated queries", "#34d399")
with c3:
    kpi_card("MRR", f"{rag_eval.get('mrr', 0):.2f}", f"OOS Flag: {rag_eval.get('out_of_scope_flagged_rate', 0):.2f}", "#818cf8")
with c4:
    kpi_card("Encoded Tensions", str(len(rag.conflicts)), "Manually encoded & filtered", "#fbbf24")

tab1, tab2 = st.tabs(["Semantic Provision Search", "Browse All 17 Mapped Provisions"])

with tab1:
    q = st.text_input("Query (e.g., technical finding, algorithm, or regulation)", "Replace RSA-2048 blockchain signatures under GDPR and India DPDP Act")
    f1, f2, f3 = st.columns(3)
    jur = f1.selectbox("Jurisdiction Filter", ["all", "European Union", "India", "United States", "Global"])
    risk = f2.selectbox("Risk Level Filter", ["all", "Critical", "High", "Medium"])
    topk = f3.slider("Top-K Provisions", 1, 10, 5)

    res = rag.retrieve(q, top_k=topk, jurisdiction=jur, risk_level=risk)
    if res.get("unsupported_query_flag"):
        st.warning("Low retrieval similarity: this query may fall outside the 17 indexed provisions.")
    for h in res["results"]:
        with st.container(border=True):
            st.markdown(f"**{h['framework']}** — `{h['applicable_provision']}` *(similarity: {h['similarity_score']:.3f} · `{h['binding_status']}`)*")
            st.caption(f"Jurisdiction: {h['jurisdiction']} | Effective/Dates: {h['effective_date']} | Status: {h['review_status']}")
            st.write(h["requirement"])
            st.markdown(f"**Cryptographic Control:** `{h['cryptographic_control']}`")
            st.markdown(f"Official source: [{h['source_url']}]({h['source_url']})")

    if res.get("regulatory_conflicts_and_uncertainties"):
        st.warning("**Manually Encoded Regulatory & Standards Tensions (Jurisdiction-Filtered):**")
        for cf in res["regulatory_conflicts_and_uncertainties"]:
            st.markdown(f"- **`{cf['conflict_id']}` ({cf.get('tension_type', 'tension')}) — {' vs '.join(cf['frameworks'])}:** {cf['description']} *Mitigation:* {cf['mitigation']}")

    st.download_button(
        "Export Citation-Grounded Mapping (JSON)",
        data=json.dumps(res, indent=2).encode("utf-8"),
        file_name="pqlgm_ai_legal_mapping.json",
        mime="application/json",
    )

with tab2:
    st.dataframe(pd.DataFrame(rag.provisions)[["provision_id", "framework", "jurisdiction", "binding_status", "effective_date", "review_status", "source_url"]], width="stretch")

integrity_note(
    "17 provisions mapped from 11 official sources (NOT legally verified assurance levels). "
    "Verify India DPDP May 2027 commencement date (13 vs 14 May 2027) directly in the Gazette of India. "
    "Does NOT constitute legal advice or automated proof of compliance."
)
