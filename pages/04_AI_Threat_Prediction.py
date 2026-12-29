"""Page 04: AI Threat Prediction (Strictly Pre-Trained Model Inference from `models/`)."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from core.model_loader import get_live_shap, get_model_hub
from core.theme import apply_plotly_theme, integrity_note, kpi_card, setup_page

setup_page(
    "AI Threat Prediction",
    "Run instant inference using saved pre-trained models in `models/` (QACIN, XGBoost, LightGBM, Random Forest, Logistic Regression) with TreeSHAP explanations.",
)

hub = get_model_hub()
explainer = get_live_shap()
avail = hub.available_models()

if not avail:
    st.error("No pre-trained model files found in `models/`.")
    st.stop()

with st.form("ai_predict_form"):
    model_choice = st.selectbox("Select Saved Pre-Trained Model (`models/`)", avail, index=0)
    c1, c2, c3, c4 = st.columns(4)
    alg_fam = c1.selectbox("Algorithm Family", ["RSA", "ECC", "AES", "SHA-2", "SHA-3", "ML-KEM", "ML-DSA", "SLH-DSA"])
    domain = c2.selectbox("Domain", ["classical_crypto", "pqc_benchmarks", "quantum_threats", "blockchain_events", "ai_security_events", "legal_compliance"])
    mig_status = c3.selectbox("Migration Status", ["not_started", "planning", "hybrid", "completed"])
    hsm = c4.selectbox("HSM Backed", [0, 1], format_func=lambda x: "Yes (1)" if x else "No (0)")

    d1, d2, d3, d4 = st.columns(4)
    data_life = d1.number_input("Data Lifetime (yrs)", 0.5, 40.0, 14.0)
    mig_time = d2.number_input("Migration Time (yrs)", 0.5, 15.0, 4.0)
    crqc = d3.number_input("CRQC Horizon (yrs)", 3.0, 30.0, 12.0)
    key_age = d4.slider("Key Age Ratio", 0.0, 1.8, 0.9, 0.05)

    e1, e2, e3, e4 = st.columns(4)
    sig_fail = e1.slider("Signature Failure Rate", 0.0, 1.0, 0.08, 0.02)
    auth_fail = e2.number_input("Auth Failure Count", 0, 30, 1)
    adv_score = e3.slider("Adversarial Indicator Score", 0.0, 1.0, 0.15, 0.02)
    drift = e4.slider("Integrity Drift Score", 0.0, 1.0, 0.08, 0.02)

    submitted = st.form_submit_button("Run Pre-Trained Inference", type="primary")

is_pqc = 1 if alg_fam in ("ML-KEM", "ML-DSA", "SLH-DSA") else 0
q_bits = 192 if is_pqc else (128 if alg_fam == "AES" else (85 if alg_fam in ("SHA-2", "SHA-3") else 0))
payload = {
    "algorithm_family": alg_fam,
    "domain": domain,
    "migration_status": mig_status,
    "classical_security_bits": 128 if alg_fam != "RSA" else 112,
    "quantum_security_bits_theory": q_bits,
    "is_pqc": is_pqc,
    "nist_pqc_level": 3 if is_pqc else 0,
    "pub_key_bytes": 1184 if alg_fam == "ML-KEM" else (1952 if alg_fam == "ML-DSA" else (294 if alg_fam == "RSA" else 65)),
    "signature_or_ct_bytes": 1088 if alg_fam == "ML-KEM" else (3309 if alg_fam == "ML-DSA" else 256),
    "op_latency_us": 250.0,
    "data_lifetime_years": data_life,
    "migration_time_years": mig_time,
    "crqc_horizon_years": crqc,
    "key_age_ratio": key_age,
    "hsm_backed": hsm,
    "is_public_facing": 1,
    "sig_failure_rate": sig_fail,
    "auth_failure_count": auth_fail,
    "event_frequency_per_min": 55.0,
    "adversarial_score": adv_score,
    "integrity_drift": drift,
}

if submitted or "last_ai_pred" not in st.session_state:
    try:
        model_out = hub.predict(model_choice, payload)
        shap_out = explainer.explain_instance(payload)
        st.session_state["last_ai_pred"] = {"model": model_out, "shap": shap_out}
    except Exception as exc:
        st.error(f"Pre-trained inference failed: {exc}")

bundle = st.session_state.get("last_ai_pred")
if bundle:
    mres = bundle["model"]
    sres = bundle["shap"]
    col1, col2 = st.columns([1.0, 1.4])
    with col1:
        color = {"Critical": "#fb7185", "High": "#fbbf24", "Medium": "#818cf8", "Low": "#34d399"}.get(mres["predicted_class"], "#22d3ee")
        kpi_card(
            f"Predicted ({mres['model_used']})",
            mres["predicted_class"],
            f"Confidence: {mres['confidence']*100:.2f}% · Loaded from `{mres['artifact_path']}`",
            color,
        )
        if "multi_task_outputs" in mres:
            mt = mres["multi_task_outputs"]
            st.markdown("##### QACIN Multi-Task Heads")
            mc1, mc2 = st.columns(2)
            mc1.metric("Anomaly Prob (Head B)", f"{mt['anomaly_probability']:.3f}")
            mc2.metric("Quantum Exp (Head C)", mt["predicted_quantum_exposure"])
            mc3, mc4 = st.columns(2)
            mc3.metric("Priority (Head D)", f"{mt['migration_priority_score']:.1f}/100")
            mc4.metric("Risk Score (Head E)", f"{mt['risk_score']:.3f}")

        st.info(f"**Recommended Next Action:** {sres['recommended_next_action']}")
        prob_fig = go.Figure(go.Bar(
            x=list(mres["class_probabilities"].keys()),
            y=list(mres["class_probabilities"].values()),
            marker_color=["#16a34a", "#6366f1", "#d97706", "#e11d48"],
        ))
        prob_fig.update_layout(yaxis_range=[0, 1], yaxis_title="Probability")
        st.plotly_chart(apply_plotly_theme(prob_fig, 240, "Class Probability Distribution"), width="stretch")

    with col2:
        contribs = sres["important_contributing_features"][::-1]
        shap_fig = go.Figure(go.Bar(
            orientation="h",
            y=[c["feature"] for c in contribs],
            x=[c["shap_value"] for c in contribs],
            marker_color=["#fb7185" if c["shap_value"] > 0 else "#34d399" for c in contribs],
        ))
        shap_fig.update_layout(xaxis_title="SHAP Value (+ increases predicted class probability)", margin=dict(l=175))
        st.plotly_chart(apply_plotly_theme(shap_fig, 370, "XGBoost TreeSHAP Feature Contributions (Reference)"), width="stretch")
        st.caption(sres["explanation"])

integrity_note("Strictly inference-only using saved models inside `models/` — zero live training occurs in the dashboard. Model confidence is NOT proof of cryptographic security.")
