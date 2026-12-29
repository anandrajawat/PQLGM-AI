"""Page 08: PQC Migration Planner."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.data_loader import load_benchmarks_df
from core.model_loader import get_crypto_analyzer, get_quantum_model
from core.theme import apply_plotly_theme, integrity_note, kpi_card, setup_page
from quantum_threat_engine.threat_model import QuantumThreatInput

setup_page("PQC Migration Planner", "Prioritized classical-to-PQC transition sequence, compatibility notes, and payload overhead.")

qm = get_quantum_model()
analyzer = get_crypto_analyzer()
bdf = load_benchmarks_df()

z_horizon = st.sidebar.slider("Planning CRQC Horizon Z (years)", 6, 25, 12)

default_assets = [
    ("Root PKI / CA Signatures", "RSA-4096", 20, 4, "not_started"),
    ("Blockchain Settlement Wallets", "ECDSA-secp256k1", 15, 5, "not_started"),
    ("TLS 1.3 API Gateway", "ECDH-P256", 10, 3, "planning"),
    ("AI Model Signing Pipeline", "Ed25519", 10, 2, "planning"),
    ("Legacy Internal KMS", "RSA-2048", 12, 4, "not_started"),
    ("Encrypted Data Lake", "AES-128-GCM", 15, 2, "planning"),
    ("Hybrid Pilot Gateway", "X25519MLKEM768", 15, 1, "hybrid"),
    ("Next-Gen PQC Vault", "ML-KEM-768", 20, 1, "completed"),
]

rows = []
for asset, alg, x_life, y_mig, status in default_assets:
    ev = qm.evaluate(QuantumThreatInput(alg, x_life, y_mig, z_horizon, True, True, status))
    spec = analyzer.catalog.get(alg, {})
    rep = spec.get("recommended_replacement", "Review")
    rows.append({
        "Asset / System": asset,
        "Current Alg": alg,
        "Status": status,
        "Exposure": ev["theoretical_exposure_class"],
        "Priority Score": ev["migration_priority_score"],
        "Recommended Target": rep,
        "Action": ev["recommended_action"],
    })

df_plan = pd.DataFrame(rows).sort_values("Priority Score", ascending=False).reset_index(drop=True)
ready_pct = 100.0 * sum(1 for _, r in df_plan.iterrows() if r["Status"] in ("hybrid", "completed")) / len(df_plan)

c1, c2, c3 = st.columns(3)
with c1:
    kpi_card("Assets Inventoried", str(len(df_plan)), "Representative portfolio")
with c2:
    kpi_card("Critical / High Priority", str(int(df_plan["Exposure"].isin(["Critical", "High"]).sum())), f"At Z = {z_horizon} yrs", "#fb7185")
with c3:
    kpi_card("Hybrid / PQC Readiness", f"{ready_pct:.1f}%", "Assets in transition or migrated", "#34d399")

fig = go.Figure(go.Bar(
    orientation="h",
    y=df_plan["Asset / System"][::-1],
    x=df_plan["Priority Score"][::-1],
    marker_color=["#e11d48" if e == "Critical" else ("#d97706" if e == "High" else ("#6366f1" if e == "Medium" else "#16a34a")) for e in df_plan["Exposure"][::-1]],
    text=df_plan["Current Alg"][::-1],
    textposition="inside",
))
fig.update_layout(xaxis_range=[0, 105], xaxis_title="Migration Priority Score (0–100)", margin=dict(l=210))
st.plotly_chart(apply_plotly_theme(fig, 360, "Recommended Migration Sequence"), width="stretch")
st.dataframe(df_plan, width="stretch")

st.download_button(
    "Download Migration Plan (CSV)",
    data=df_plan.to_csv(index=False).encode("utf-8"),
    file_name="pqlgm_ai_migration_plan.csv",
    mime="text/csv",
)

integrity_note("Migration priority combines deterministic Mosca/Shor/Grover rules; protocol compatibility (e.g., hybrid combiners, MTU/TLS fragmentation) must be validated per target system.")
