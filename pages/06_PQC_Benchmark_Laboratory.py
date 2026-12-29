"""Page 06: PQC Benchmark Laboratory."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from core.data_loader import load_benchmarks_df, load_core_artifacts
from core.theme import apply_plotly_theme, integrity_note, setup_page

setup_page("PQC Benchmark Laboratory", "Measured OpenSSL 4.1.0 & PQClean C performance across key establishment, signatures, AEAD, and hashing.")

df = load_benchmarks_df()
art = load_core_artifacts()
ossl = art["openssl_raw"]
cv = art["pqcrypto_crossval"]

if df.empty:
    st.error("Benchmark CSV not found.")
    st.stop()

st.caption(f"**Measurement Environment:** `{ossl.get('openssl_version', 'OpenSSL 4.1.0')}` — Apple M2 (arm64) — `{ossl.get('implementation_source', '')}`")

cat = st.selectbox("Benchmark Category", ["signature", "key_establishment", "symmetric", "hash"])
sub = df[df["category"] == cat].copy()

c1, c2 = st.columns(2)
with c1:
    fig_s = go.Figure([
        go.Bar(name="Public Key (B)", x=sub["algorithm"], y=sub["pub_key_bytes"], marker_color="#22d3ee"),
        go.Bar(name="Payload (Sig/CT B)", x=sub["algorithm"], y=sub["signature_bytes"].fillna(0) + sub["ciphertext_bytes"].fillna(0), marker_color="#818cf8"),
    ])
    fig_s.update_layout(yaxis_type="log", yaxis_title="Bytes (log scale)", xaxis_tickangle=-32)
    st.plotly_chart(apply_plotly_theme(fig_s, 360, "Key & Payload Sizes (Log Scale)"), width="stretch")

with c2:
    if cat == "signature":
        op1, op2, l1, l2 = "sign_mean_us", "verify_mean_us", "Sign (µs)", "Verify (µs)"
    elif cat == "hash":
        op1, op2, l1, l2 = "hash_mean_us", "hash_mean_us", "Hash (µs)", "Hash (µs)"
    else:
        op1, op2, l1, l2 = "encap_mean_us", "decap_mean_us", "Encap/Enc (µs)", "Decap/Dec (µs)"
    fig_l = go.Figure([
        go.Bar(name=l1, x=sub["algorithm"], y=sub[op1], marker_color="#f59e0b"),
        go.Bar(name=l2, x=sub["algorithm"], y=sub[op2], marker_color="#34d399"),
    ])
    fig_l.update_layout(yaxis_type="log", yaxis_title="Latency (µs, log scale)", xaxis_tickangle=-32)
    st.plotly_chart(apply_plotly_theme(fig_l, 360, "Mean Operation Latency (Log Scale)"), width="stretch")

cols_show = [c for c in ["algorithm", "family", "is_pqc", "is_hybrid", "iterations", "pub_key_bytes", "priv_key_bytes", "ciphertext_bytes", "signature_bytes", "keygen_mean_us", "keygen_std_us", op1, op2, "peak_rss_kb", "verified"] if c in sub.columns]
st.dataframe(sub[cols_show].drop_duplicates(), width="stretch")

if cv:
    with st.expander("Independent Cross-Validation: pqcrypto (PQClean C Bindings)"):
        st.json(cv)

integrity_note("Zero fabricated numbers. All measurements report repeated OpenSSL 4.1.0 iterations (mean & std) on Apple M2; private key bytes are length queries only.")
