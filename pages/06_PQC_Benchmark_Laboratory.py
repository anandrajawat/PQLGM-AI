"""Page 06: PQC Benchmark Laboratory (v2.0)."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.data_loader import load_benchmarks_df, load_core_artifacts
from core.theme import apply_plotly_theme, integrity_note, setup_page

setup_page("PQC Benchmark Laboratory", "Measured OpenSSL 4.1.0 & PQClean C performance (37 suites / 34 distinct algorithms) plus SP 800-227 Hybrid KEM & composite Hybrid Signature benchmarks.")

df = load_benchmarks_df()
art = load_core_artifacts()
ossl = art["openssl_raw"]
cv = art["pqcrypto_crossval"]

if df.empty:
    st.error("Benchmark CSV not found.")
    st.stop()

st.caption(f"**Measurement Environment:** `{ossl.get('openssl_version', 'OpenSSL 4.1.0')}` — Apple M2 (arm64) — `{ossl.get('implementation_source', '')}` · **37 suites (34 distinct algorithms; RSA-2048/3072/4096 benchmarked in both KEM & signature)**")

cat = st.selectbox("Benchmark Category", ["key_establishment", "signature", "symmetric", "hash"])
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

if cat == "key_establishment":
    st.info("**Measurement fairness:** ECDH-P256 and X25519 `encap_mean_us` explicitly include sender ephemeral key generation + key derivation (`ephemeral_keygen_mean_us` reported separately), and `eq4_total_mean_us` reports Keygen + Encap + Decap totals.")

pref_cols = [
    "algorithm", "family", "is_pqc", "is_hybrid", "iterations",
    "pub_key_bytes", "priv_key_bytes", "ciphertext_bytes", "signature_bytes",
    "keygen_mean_us", "keygen_std_us", "ephemeral_keygen_mean_us",
    op1, op2, "eq4_total_mean_us", "peak_rss_kb", "verified",
]
cols_show = [c for c in pref_cols if c in sub.columns]
st.dataframe(sub[cols_show].drop_duplicates(), width="stretch")

if cv:
    st.markdown("### Independent PQClean C Cross-Validation & Hybrid Constructions")
    h1, h2 = st.columns(2)
    with h1:
        st.markdown("#### SP 800-227 Pattern Hybrid KEM (HKDF-SHA3-256 Combiner)")
        hk = cv.get("hybrid_kem_benchmarks", [])
        if hk:
            hk_rows = [{
                "Scheme": r["scheme"], "n": r["iterations"],
                "PK (B)": r["pub_key_bytes"], "CT (B)": r["ciphertext_bytes"],
                "Keygen (µs)": r["keygen_stats"]["mean_us"],
                "Encap (µs)": r["encap_stats"]["mean_us"],
                "Decap (µs)": r["decap_stats"]["mean_us"],
                "Total (µs)": r["total_stats"]["mean_us"],
                "Verified": r["verified"],
            } for r in hk]
            st.dataframe(pd.DataFrame(hk_rows), width="stretch", hide_index=True)
    with h2:
        st.markdown("#### Canonical Hybrid Composite Signature (`PQLGM-HYB-SIG-V1`)")
        hs = cv.get("hybrid_signature_benchmark", {})
        if hs:
            st.dataframe(pd.DataFrame([{
                "Scheme": hs["scheme"], "n": hs["iterations"],
                "PK (B)": hs["pub_key_bytes"],
                "Encoded Sig (B)": hs["encoded_signature_bytes"],
                "Overhead (B)": hs["encoding_overhead_bytes"],
                "Keygen (µs)": hs["keygen_stats"]["mean_us"],
                "Sign (µs)": hs["sign_stats"]["mean_us"],
                "Verify (µs)": hs["verify_stats"]["mean_us"],
                "Verified": hs["verified"],
            }]), width="stretch", hide_index=True)

integrity_note("Zero fabricated numbers. All measurements report repeated OpenSSL 4.1.0 & PQClean iterations (mean, SD, p95, p99) on Apple M2; slow RSA-3072/4096 and SLH-DSA-s variants report smaller sample sizes explicitly.")
