"""Page 03: Quantum Threat Intelligence."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.model_loader import get_quantum_model
from core.theme import apply_plotly_theme, integrity_note, setup_page
from quantum_threat_engine.threat_model import QuantumThreatInput

setup_page("Quantum Threat Intelligence", "Shor, Grover & Mosca Inequality (X + Y > Z) Harvest-Now-Decrypt-Later exposure modelling.")

qm = get_quantum_model()

st.sidebar.markdown("#### Threat Scenario Parameters")
z_horizon = st.sidebar.slider("Assumed CRQC Horizon Z (years)", 5, 25, 12)
st.sidebar.caption("Planning assumption only — NOT a prediction of when CRQCs will exist.")

tab1, tab2 = st.tabs(["Portfolio Mosca Analysis", "Single-Algorithm Scenario"])

with tab1:
    items = [
        QuantumThreatInput("RSA-2048", 15, 4, z_horizon, True, True, "not_started"),
        QuantumThreatInput("RSA-3072", 12, 4, z_horizon, True, True, "planning"),
        QuantumThreatInput("ECDSA-secp256k1", 12, 5, z_horizon, True, True, "not_started"),
        QuantumThreatInput("ECDH-P256", 12, 3, z_horizon, True, True, "planning"),
        QuantumThreatInput("Ed25519", 10, 3, z_horizon, True, True, "planning"),
        QuantumThreatInput("AES-128-GCM", 10, 2, z_horizon, False, True, "planning"),
        QuantumThreatInput("SHA-256", 15, 2, z_horizon, False, True, "planning"),
        QuantumThreatInput("X25519MLKEM768", 15, 2, z_horizon, True, True, "hybrid"),
        QuantumThreatInput("ML-KEM-768", 20, 1, z_horizon, True, True, "completed"),
        QuantumThreatInput("ML-DSA-65", 20, 1, z_horizon, True, True, "completed"),
        QuantumThreatInput("AES-256-GCM", 20, 1, z_horizon, False, True, "completed"),
    ]
    port = qm.evaluate_portfolio(items)
    rows = []
    for r in port["ranked_migrations"]:
        rows.append({
            "Algorithm": r["algorithm"],
            "Threat Model": r["threat_model"],
            "Q-Bits (Theory)": r["quantum_security_bits_theory"],
            "X+Y (yrs)": r["mosca_theorem"]["X_plus_Y"],
            "Margin Z-(X+Y)": r["mosca_theorem"]["margin_years_Z_minus_XY"],
            "Exposure": r["theoretical_exposure_class"],
            "HNDL Index": r["hndl_exposure_index"],
            "Priority Score": r["migration_priority_score"],
            "Observed Attack?": r["observed_quantum_attack"],
        })
    df_p = pd.DataFrame(rows)

    cmap = {"Critical": "#e11d48", "High": "#d97706", "Medium": "#6366f1", "Low": "#0284c7", "Minimal": "#16a34a"}
    fig = go.Figure(go.Bar(
        x=df_p["Algorithm"],
        y=df_p["Priority Score"],
        marker_color=[cmap.get(e, "#64748b") for e in df_p["Exposure"]],
        text=df_p["Exposure"],
        textposition="outside",
    ))
    fig.update_layout(yaxis_range=[0, 112], xaxis_tickangle=-25, yaxis_title="Migration Priority Score (0–100)")
    st.plotly_chart(apply_plotly_theme(fig, 360, f"Ranked Quantum Exposure Portfolio (Assumed Z = {z_horizon} years)"), width="stretch")

    # Sensitivity curve
    z_grid = np.linspace(5, 25, 41)
    fig_s = go.Figure()
    for lbl, xv, yv, col in [
        ("RSA-2048 (X=15, Y=4)", 15, 4, "#fb7185"),
        ("ECDSA-secp256k1 (X=12, Y=5)", 12, 5, "#fbbf24"),
        ("ECDH-P256 (X=12, Y=3)", 12, 3, "#818cf8"),
        ("Ed25519 (X=10, Y=3)", 10, 3, "#22d3ee"),
    ]:
        fig_s.add_trace(go.Scatter(x=z_grid, y=z_grid - (xv + yv), name=lbl, mode="lines", line=dict(color=col, width=2.5)))
    fig_s.add_hline(y=0, line_dash="dash", line_color="#f8fafc")
    fig_s.update_layout(xaxis_title="Assumed CRQC Horizon Z (years)", yaxis_title="Safety Margin: Z - (X + Y)")
    st.plotly_chart(apply_plotly_theme(fig_s, 330, "Mosca Inequality Sensitivity Curve"), width="stretch")
    st.dataframe(df_p, width="stretch")

with tab2:
    c1, c2, c3 = st.columns(3)
    alg_s = c1.selectbox("Algorithm", sorted(qm.catalog.keys()), index=0)
    x_life = c2.number_input("Data Confidentiality Lifetime X (yrs)", 0.5, 40.0, 12.0, 0.5)
    y_mig = c3.number_input("Migration Time Y (yrs)", 0.5, 15.0, 4.0, 0.5)
    c4, c5, c6 = st.columns(3)
    pub = c4.checkbox("Public-facing endpoint", True)
    lt = c5.checkbox("Stores long-term secrets", True)
    mstat = c6.selectbox("Migration Status", ["not_started", "planning", "hybrid", "completed"])
    res = qm.evaluate(QuantumThreatInput(alg_s, x_life, y_mig, z_horizon, pub, lt, mstat))
    st.json(res)

integrity_note("All Shor, Grover, and HNDL outputs represent theoretical asymptotic exposure under explicit assumptions — NOT observed real-world quantum attacks.")
