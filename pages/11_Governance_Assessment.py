"""Page 11: Four-Dimension Post-Quantum Legal Governance Assessment."""
from __future__ import annotations

import json

import plotly.graph_objects as go
import streamlit as st

from core.model_loader import get_governance_engine
from core.theme import apply_plotly_theme, integrity_note, kpi_card, setup_page

setup_page("Governance Assessment", "Formal 4-dimension framework: Cryptographic, AI, Blockchain, and Legal governance with SHA3-256 commitment.")

gov = get_governance_engine()

with st.form("gov_form"):
    sys_name = st.text_input("System Name", "AI-Driven Blockchain Settlement Platform")
    c1, c2, c3, c4 = st.columns(4)
    alg = c1.selectbox("Key Establishment Alg", ["RSA-2048", "ECDH-P256", "X25519", "X25519MLKEM768", "ML-KEM-768", "ML-KEM-1024"], index=3)
    sig_alg = c2.selectbox("Signature Alg", ["ECDSA-secp256k1", "Ed25519", "RSA-2048", "ML-DSA-44", "ML-DSA-65", "ML-DSA-87"], index=4)
    mig_status = c3.selectbox("Migration Status", ["not_started", "planning", "hybrid", "completed"], index=2)
    jur = c4.selectbox("Jurisdiction Scope", ["all", "European Union", "India", "United States"])

    st.markdown("##### Governance Controls Checklist")
    b1, b2, b3, b4 = st.columns(4)
    with b1:
        has_inv = st.checkbox("Crypto inventory", True)
        has_hsm = st.checkbox("HSM-backed keys", True)
        has_agil = st.checkbox("Crypto agility", True)
    with b2:
        has_shap = st.checkbox("SHAP explainability", True)
        has_human = st.checkbox("Human oversight", True)
        has_ver = st.checkbox("Model version tracking", True)
        has_mon = st.checkbox("Anomaly monitoring", True)
        has_msig = st.checkbox("PQC-signed AI model", False)
    with b3:
        has_sc = st.checkbox("Smart contract audited", True)
        has_aud = st.checkbox("Tx auditability", True)
        has_ir = st.checkbox("Key compromise IR plan", False)
    with b4:
        has_dpia = st.checkbox("DPIA completed", False)
        has_off = st.checkbox("Personal data off-chain", True)
        has_180 = st.checkbox("180-day log retention", True)
        has_6h = st.checkbox("6-hour incident SLA", True)

    run = st.form_submit_button("Generate Governance Assessment Report", type="primary")

cfg = {
    "system_name": sys_name, "algorithm": alg, "signature_algorithm": sig_alg,
    "migration_status": mig_status, "jurisdiction": jur,
    "has_crypto_inventory": has_inv, "hsm_backed": has_hsm, "crypto_agility_supported": has_agil,
    "explainability_enabled": has_shap, "human_oversight": has_human, "model_version_tracking": has_ver,
    "anomaly_monitoring": has_mon, "model_integrity_signed": has_msig,
    "smart_contract_audited": has_sc, "tx_auditability": has_aud, "key_compromise_response_plan": has_ir,
    "dpia_completed": has_dpia, "personal_data_offchain": has_off, "log_retention_180d": has_180, "incident_sla_6h": has_6h,
}
rep = gov.assess_system(cfg)
dims = rep["dimensions"]

m1, m2, m3, m4, m5 = st.columns(5)
with m1:
    kpi_card("Overall Score", f"{rep['overall_governance_score']}/100", rep["maturity_level"])
with m2:
    kpi_card("A. Cryptographic", str(dims["cryptographic_governance"]["score"]), accent="#34d399")
with m3:
    kpi_card("B. AI Governance", str(dims["ai_governance"]["score"]), accent="#818cf8")
with m4:
    kpi_card("C. Blockchain", str(dims["blockchain_governance"]["score"]), accent="#fbbf24")
with m5:
    kpi_card("D. Legal", str(dims["legal_governance"]["score"]), accent="#fb7185")

radar_labels = ["Cryptographic", "AI Governance", "Blockchain", "Legal", "Cryptographic"]
radar_vals = [
    dims["cryptographic_governance"]["score"],
    dims["ai_governance"]["score"],
    dims["blockchain_governance"]["score"],
    dims["legal_governance"]["score"],
    dims["cryptographic_governance"]["score"],
]
fig = go.Figure(go.Scatterpolar(r=radar_vals, theta=radar_labels, fill="toself", line=dict(color="#22d3ee"), fillcolor="rgba(34,211,238,0.22)"))
fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100], gridcolor="#334155"), bgcolor="rgba(12,19,34,0.65)"))
st.plotly_chart(apply_plotly_theme(fig, 360, "Governance Maturity Radar"), width="stretch")

st.code(f"Report ID: {rep['report_id']}\nSHA3-256 Commitment: {rep['integrity_commitment_sha3_256']}", language="text")
st.download_button("Download Governance Report (JSON)", json.dumps(rep, indent=2).encode("utf-8"), f"{rep['report_id']}.json", "application/json")

integrity_note(rep["disclaimer"])
