"""Page 07: Blockchain Security & PQC Migration Testbed."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.config import CONTRACT_PATH
from core.data_loader import load_core_artifacts
from core.theme import apply_plotly_theme, integrity_note, kpi_card, setup_page

setup_page("Blockchain Security", "Classical vs PQC vs Hybrid transaction verification, tamper detection, and policy epoch simulation.")

art = load_core_artifacts()
bc = art["blockchain"]
if not bc:
    st.warning("Blockchain experiment results not found.")
    st.stop()

rows = bc.get("algorithm_benchmarks", [])
df_bc = pd.DataFrame(rows)

c1, c2, c3, c4 = st.columns(4)
with c1:
    kpi_card("Tamper Test", "PASSED" if bc.get("tamper_detection_test_passed") else "FAILED", "InvalidSignatureError caught", "#34d399")
with c2:
    m44 = next((r for r in rows if r["algorithm"] == "ML-DSA-44"), {})
    kpi_card("ML-DSA-44 Verify", f"{m44.get('mean_verify_us', 0):.1f} µs", f"{m44.get('verify_only_tps_single_core', 0):,.0f} TPS (1-core)")
with c3:
    hyb = next((r for r in rows if r["is_hybrid"]), {})
    kpi_card("Hybrid Dual-Sig", f"{hyb.get('signature_bytes', 0):,} B", f"{hyb.get('sig_size_ratio_vs_ecdsa', 0)}× vs ECDSA", "#fbbf24")
with c4:
    kpi_card("Schemes Tested", str(len(rows)), "Real PQClean & OpenSSL sigs", "#818cf8")

l1, l2 = st.columns(2)
with l1:
    fig_tps = go.Figure(go.Bar(
        x=df_bc["algorithm"], y=df_bc["verify_only_tps_single_core"],
        marker_color=["#f59e0b" if r["is_hybrid"] else ("#34d399" if r["is_pqc"] else "#22d3ee") for r in rows],
    ))
    fig_tps.update_layout(xaxis_tickangle=-28, yaxis_title="Verify-Only TPS (Single-Core)")
    st.plotly_chart(apply_plotly_theme(fig_tps, 340, "Verification Throughput (Real Measurements)"), width="stretch")

with l2:
    fig_gas = go.Figure(go.Bar(
        x=df_bc["algorithm"], y=df_bc["estimated_evm_calldata_gas"],
        marker_color="#fb7185",
    ))
    fig_gas.update_layout(xaxis_tickangle=-28, yaxis_title="Analytical EVM Calldata Gas*")
    st.plotly_chart(apply_plotly_theme(fig_gas, 340, "Estimated Calldata Gas Overhead*"), width="stretch")

st.dataframe(df_bc[["algorithm", "is_pqc", "pub_key_bytes", "signature_bytes", "sig_size_ratio_vs_ecdsa", "mean_sign_us", "mean_verify_us", "verify_only_tps_single_core", "estimated_evm_calldata_gas"]], width="stretch")

st.markdown("### Smart-Contract Policy Epoch Simulation")
cols = st.columns(3)
for col, (mode, info) in zip(cols, bc.get("migration_policy_epochs", {}).items()):
    with col:
        st.markdown(f"#### `{mode}`")
        st.caption(f"Accepted: **{info['accepted']}** · Rejected: **{info['rejected']}**")
        st.dataframe(pd.DataFrame(info["outcomes"])[["algorithm", "decision"]], width="stretch", hide_index=True)

with st.expander("Reference Smart Contract: PQCGovernanceRegistry.sol"):
    if CONTRACT_PATH.exists():
        st.code(CONTRACT_PATH.read_text(encoding="utf-8"), language="solidity")

integrity_note("*EVM gas figures are analytical calldata estimates (21,000 + 16×bytes), separate from real wall-clock verification latency. PQC signatures alone do not make a production blockchain quantum-safe.")
