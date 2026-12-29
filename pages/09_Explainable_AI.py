"""Page 09: Explainable AI (SHAP)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.data_loader import load_core_artifacts
from core.theme import apply_plotly_theme, integrity_note, setup_page

setup_page("Explainable AI (SHAP)", "Global importance, per-class SHAP heatmaps, and local instance attributions (EXP-06).")

sh = load_core_artifacts()["shap"]
if not sh:
    st.warning("SHAP artifact not found. Run `python3 explainable_ai/shap_explainer.py`.")
    st.stop()

st.caption(f"**Explainer:** `{sh.get('explainer')}` · **Sample Size:** `{sh.get('sample_size')}` held-out test rows")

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
    st.plotly_chart(apply_plotly_theme(fig, 440, "Global Feature Importance (Top 15)"), width="stretch")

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

st.markdown("### Sample Local Explanations (One per Predicted Class)")
for ex in sh.get("local_examples", []):
    with st.expander(f"Predicted: {ex['predicted_class']} (confidence: {ex['confidence']*100:.1f}%)"):
        st.json(ex["class_probabilities"])
        st.dataframe(pd.DataFrame(ex["top_contributions"]), width="stretch", hide_index=True)

integrity_note(sh.get("integrity_note", "SHAP values explain statistical model influence, NOT mathematical proof of cryptographic security."))
