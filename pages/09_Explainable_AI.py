"""Page 09: Explainable AI (TreeSHAP + QACIN v2.0 Integrated Gradients)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.data_loader import load_core_artifacts
from core.theme import apply_plotly_theme, integrity_note, kpi_card, setup_page

setup_page("Explainable AI (SHAP & IG)", "Global TreeSHAP (XGBoost), per-class heatmaps, QACIN v2.0 Integrated Gradients, and noise-stability Spearman ρ.")

sh = load_core_artifacts()["shap"]
if not sh:
    st.warning("SHAP artifact not found. Run `python3 explainable_ai/shap_explainer.py`.")
    st.stop()

ig = sh.get("qacin_integrated_gradients", {})
c_k1, c_k2, c_k3 = st.columns(3)
with c_k1:
    kpi_card("TreeSHAP Sample Size", str(sh.get("sample_size", 0)), "XGBoost held-out test rows")
with c_k2:
    kpi_card("TreeSHAP Stability ρ", f"{sh.get('treeshap_noise_stability_spearman_rho', 0):.4f}", "σ=0.05 Gaussian noise", "#34d399")
with c_k3:
    kpi_card("QACIN IG Stability ρ", f"{ig.get('noise_stability_spearman_rho', 0):.4f}" if ig.get("available") else "N/A", "24-step Integrated Gradients", "#818cf8")

st.caption(f"**TreeSHAP Model:** `{sh.get('explainer')}` (attributions are strictly model-specific — not conflated between XGBoost and QACIN).")

c1, c2 = st.columns([1.2, 1.0])
with c1:
    top15 = sh["global_feature_importance"][:15][::-1]
    fig = go.Figure(go.Bar(
        orientation="h",
        y=[x["feature"] for x in top15],
        x=[x["mean_abs_shap"] for x in top15],
        marker_color="#22d3ee",
    ))
    fig.update_layout(xaxis_title="Mean |SHAP Value|", margin=dict(l=205))
    st.plotly_chart(apply_plotly_theme(fig, 440, "XGBoost Global Feature Importance (Top 15)"), width="stretch")

with c2:
    feats = [x["feature"] for x in sh["global_feature_importance"][:10]]
    classes = ["Low", "Medium", "High", "Critical"]
    per_cls = sh["per_class_importance"]
    mat = np.array([[dict((e["feature"], e["mean_abs_shap"]) for e in per_cls.get(c, [])).get(f, 0.0) for c in classes] for f in feats])
    fig_hm = go.Figure(go.Heatmap(
        z=mat, x=classes, y=feats, colorscale="Magma", reversescale=True,
        text=np.round(mat, 2).astype(str), texttemplate="%{text}",
    ))
    fig_hm.update_layout(yaxis_autorange="reversed", margin=dict(l=175))
    st.plotly_chart(apply_plotly_theme(fig_hm, 440, "Per-Class Mean |SHAP| Heatmap"), width="stretch")

if ig.get("available"):
    st.markdown("### QACIN v2.0 Neural Attribution (Integrated Gradients)")
    g1, g2 = st.columns([1.3, 0.7])
    with g1:
        top_ig = ig["top_attributions"][:12][::-1]
        fig_ig = go.Figure(go.Bar(
            orientation="h",
            y=[x["branch_feature"] for x in top_ig],
            x=[x["mean_abs_ig"] for x in top_ig],
            marker_color="#818cf8",
        ))
        fig_ig.update_layout(xaxis_title="Mean |Integrated Gradient|", margin=dict(l=230))
        st.plotly_chart(apply_plotly_theme(fig_ig, 360, "QACIN-Concat Top Branch Feature Attributions"), width="stretch")
    with g2:
        bs = ig.get("branch_total_share", {})
        fig_pie = go.Figure(go.Pie(
            labels=list(bs.keys()), values=list(bs.values()), hole=0.5,
            marker=dict(colors=["#22d3ee", "#fbbf24", "#34d399"]),
        ))
        st.plotly_chart(apply_plotly_theme(fig_pie, 360, "Total Attribution Share by Branch"), width="stretch")

st.markdown("### Sample Local Explanations (XGBoost TreeSHAP)")
for ex in sh.get("local_examples", []):
    with st.expander(f"Predicted: {ex['predicted_class']} (confidence: {ex['confidence']*100:.1f}%)"):
        st.json(ex["class_probabilities"])
        st.dataframe(pd.DataFrame(ex["top_contributions"]), width="stretch", hide_index=True)

integrity_note(sh.get("integrity_note", "SHAP and IG values explain statistical model influence, NOT causation or mathematical proof of cryptographic security."))
