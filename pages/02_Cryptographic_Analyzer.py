"""Page 02: Cryptographic Algorithm Analyzer."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core.model_loader import get_crypto_analyzer, get_pqc_manager
from core.theme import integrity_note, kpi_card, setup_page

setup_page("Cryptographic Algorithm Analyzer", "Deterministic security assessment and live ephemeral PQC/classical sign-and-verify testing.")

analyzer = get_crypto_analyzer()
pqc_mgr = get_pqc_manager()

algs = analyzer.list_algorithms()
families = ["All"] + sorted({a["family"] for a in algs})

c1, c2, c3 = st.columns([1.2, 1.8, 1.2])
fam = c1.selectbox("Algorithm Family", families)
filtered = [a for a in algs if fam == "All" or a["family"] == fam]
selected = c2.selectbox("Algorithm", [a["name"] for a in filtered])
lifetime = c3.slider("Data Confidentiality Lifetime (years)", 1, 35, 12)

res = analyzer.analyze_algorithm(selected, float(lifetime))
if res.get("found"):
    spec = res["specification"]
    asm = res["assessment"]
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        kpi_card("Classical Security", f"{spec['classical_security_bits']} bits", spec["standard"])
    with m2:
        qb = spec["quantum_security_bits_theory"]
        kpi_card("Quantum Bits (Theory)", f"{qb} bits", spec["threat_model"][:28], "#fb7185" if qb == 0 else "#34d399")
    with m3:
        kpi_card("HNDL Exposure", asm["hndl_exposure_at_lifetime"], f"At {lifetime} yr lifetime", "#fbbf24")
    with m4:
        kpi_card("Migration Urgency", asm["migration_urgency"], f"NIST PQC Lvl {spec['nist_pqc_level']}", "#818CF8")

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    st.success(f"**Recommended Alternative:** {asm['recommended_replacement']}")
    st.info(f"**NIST IR 8547 Guidance:** {asm['nist_ir8547_note']}")
    st.caption(f"Decision type: `{res['decision_type']}` (deterministic cryptographic rule, distinct from ML predictions)")

    if res.get("measured_benchmarks"):
        st.markdown("#### Measured OpenSSL 4.1.0 Benchmarks")
        keep_cols = [
            "algorithm", "category", "is_pqc", "iterations", "verified",
            "pub_key_bytes", "priv_key_bytes", "ciphertext_bytes", "signature_bytes",
            "keygen_mean_us", "encap_mean_us", "decap_mean_us", "sign_mean_us", "verify_mean_us",
            "hash_mean_us", "peak_rss_kb",
        ]
        clean_rows = [{k: v for k, v in r.items() if not k.endswith("_samples_us")} for r in res["measured_benchmarks"]]
        df_b = pd.DataFrame(clean_rows)
        cols = [c for c in keep_cols if c in df_b.columns]
        st.dataframe(df_b[cols], width="stretch", hide_index=True)

st.divider()
st.markdown("### Live Ephemeral Signature & Verification Test (In-Memory)")
st.caption("Executes real keygen, sign, and verify via `pqcrypto` (PQClean C) or OpenSSL `cryptography`. Private keys are immediately discarded.")

live_options = ["Ed25519", "ECDSA-secp256k1", "ECDSA-P256", "RSA-2048", "ML-DSA-44", "ML-DSA-65", "ML-DSA-87", "Hybrid-Ed25519-MLDSA65", "SLH-DSA-SHA2-128f"]
lc1, lc2 = st.columns([1.2, 2.8])
live_alg = lc1.selectbox("Signing Scheme", live_options, index=5)
msg = lc2.text_input("Payload Message", "PQLGM-AI verified ephemeral signature demo")
if st.button("Execute Live Keygen → Sign → Verify", type="primary"):
    with st.spinner(f"Running real {live_alg} operation..."):
        try:
            if live_alg == "Hybrid-Ed25519-MLDSA65":
                out = pqc_mgr.hybrid_sign_and_verify("Ed25519", "ML-DSA-65", msg.encode("utf-8"))
            else:
                out = pqc_mgr.sign_and_verify_ephemeral(live_alg, msg.encode("utf-8"))
            st.json(out)
        except Exception as exc:
            st.error(f"Live cryptographic demo failed: {exc}")

integrity_note("Theoretical quantum resistance relies on published hardness assumptions (e.g., Module-LWE/SIS, hash functions) and does not prove absence of future cryptanalytic breakthroughs.")
