"""Page 05: QACIN Model Laboratory (Evaluation, Diagnostics, Ablations & Saved Model Registry — No Live Training)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.config import MODEL_MANIFEST_DIR, MODELS_DIR
from core.data_loader import load_core_artifacts, load_json_artifact
from core.theme import apply_plotly_theme, integrity_note, kpi_card, setup_page

setup_page("QACIN Model Laboratory", "Pre-trained model evaluation, diagnostic curves, ablations, paired statistical tests, and saved `models/` registry (inference-only).")

art = load_core_artifacts()
qacin = art["qacin"]
base = art["baselines"]

if not qacin:
    st.warning("QACIN evaluation artifact not found. Run explicit training below or via `python3 qacin_architecture/train_qacin.py`.")
    st.stop()

full = qacin["full_qacin_seed42"]
ms = qacin["multi_seed_summary"]
ha = full["head_a_vulnerability"]

c1, c2, c3, c4 = st.columns(4)
with c1:
    kpi_card("Vuln Accuracy (3-seed)", f"{ms['vuln_accuracy_mean']*100:.2f}%", f"±{ms['vuln_accuracy_std']*100:.2f}%")
with c2:
    kpi_card("Macro F1 (3-seed)", f"{ms['vuln_macro_f1_mean']:.4f}", f"ECE: {ha['ece']:.5f}", "#34d399")
with c3:
    kpi_card("Anomaly F1 (Head B)", f"{ms['anomaly_f1_mean']:.4f}", f"FAR: {full['head_b_anomaly']['false_alarm_rate']*100:.3f}%", "#818cf8")
with c4:
    kpi_card("NDCG@100 (Head D)", f"{full['head_d_migration_priority']['ndcg_at_100']:.4f}", f"Spearman ρ: {full['head_d_migration_priority']['spearman_rho']:.4f}", "#fbbf24")

t1, t2, t3, t4 = st.tabs(["Diagnostic Curves", "Baseline Comparison", "Ablation & McNemar", "Saved Models Registry"])

with t1:
    l1, l2 = st.columns(2)
    with l1:
        fig_roc = go.Figure()
        for lbl, col in [("Low", "#34d399"), ("Medium", "#818cf8"), ("High", "#fbbf24"), ("Critical", "#fb7185")]:
            rc = ha["roc_curves"][lbl]
            fig_roc.add_trace(go.Scatter(x=rc["fpr"], y=rc["tpr"], name=lbl, mode="lines", line=dict(color=col, width=2)))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Random", mode="lines", line=dict(dash="dash", color="#64748b")))
        fig_roc.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        st.plotly_chart(apply_plotly_theme(fig_roc, 340, f"ROC Curves (Macro AUC = {ha['roc_auc_ovr_macro']:.4f})"), width="stretch")
    with l2:
        cm = np.array(ha["confusion_matrix"])
        fig_cm = go.Figure(go.Heatmap(
            z=cm, x=["Low", "Medium", "High", "Critical"], y=["Low", "Medium", "High", "Critical"],
            colorscale="Teal", text=cm.astype(str), texttemplate="%{text}",
        ))
        fig_cm.update_layout(xaxis_title="Predicted", yaxis_title="Actual", yaxis_autorange="reversed")
        st.plotly_chart(apply_plotly_theme(fig_cm, 340, "Confusion Matrix (Held-Out Test Set)"), width="stretch")

    l3, l4 = st.columns(2)
    with l3:
        fig_pr = go.Figure()
        for lbl, col in [("Low", "#34d399"), ("Medium", "#818cf8"), ("High", "#fbbf24"), ("Critical", "#fb7185")]:
            pc = ha["pr_curves"][lbl]
            fig_pr.add_trace(go.Scatter(x=pc["recall"], y=pc["precision"], name=lbl, mode="lines", line=dict(color=col, width=2)))
        fig_pr.update_layout(xaxis_title="Recall", yaxis_title="Precision")
        st.plotly_chart(apply_plotly_theme(fig_pr, 320, f"Precision–Recall Curves (Macro AP = {ha['pr_auc_macro']:.4f})"), width="stretch")
    with l4:
        hist = full.get("training_history", [])
        if hist:
            fig_h = go.Figure([
                go.Scatter(x=[h["epoch"] for h in hist], y=[h["train_loss"] for h in hist], name="Multi-Task Train Loss", mode="lines+markers", line=dict(color="#22d3ee")),
                go.Scatter(x=[h["epoch"] for h in hist], y=[h["val_vuln_loss"] for h in hist], name="Val Vuln CE Loss", mode="lines+markers", line=dict(color="#fb7185")),
            ])
            fig_h.update_layout(xaxis_title="Epoch", yaxis_title="Loss")
            st.plotly_chart(apply_plotly_theme(fig_h, 320, "Training & Validation Convergence"), width="stretch")

with t2:
    rows = []
    for m in base.get("tabular_baselines", {}).get("models", []):
        rows.append({
            "Model": m["model"], "Accuracy": m["accuracy"], "Macro F1": m["macro_f1"],
            "Weighted F1": m["weighted_f1"], "ROC-AUC": m["roc_auc_ovr_macro"],
            "PR-AUC": m["pr_auc_macro"], "ECE": m["ece"], "Latency (ms/1k)": m["inference_latency_ms_per_1k"],
        })
    rows.append({
        "Model": "QACIN (Proposed, seed=42)", "Accuracy": ha["accuracy"], "Macro F1": ha["macro_f1"],
        "Weighted F1": ha["weighted_f1"], "ROC-AUC": ha["roc_auc_ovr_macro"],
        "PR-AUC": ha["pr_auc_macro"], "ECE": ha["ece"], "Latency (ms/1k)": full["inference_latency_ms_per_1k"],
    })
    st.dataframe(pd.DataFrame(rows), width="stretch")

    st.markdown("#### Temporal Anomaly Baselines vs QACIN Head B")
    arows = list(base.get("temporal_anomaly_baselines", {}).get("models", []))
    arows.append({"model": "QACIN Head B (Multi-Task)", **full["head_b_anomaly"]})
    st.dataframe(pd.DataFrame(arows)[["model", "precision", "recall", "f1", "roc_auc", "pr_auc", "false_alarm_rate"]], width="stretch")

with t3:
    abls = qacin.get("ablation_study", [])
    ar = [{
        "Variant": a["variant"], "Params": a["num_params"],
        "Vuln Acc": a["head_a_vulnerability"]["accuracy"],
        "Macro F1": a["head_a_vulnerability"]["macro_f1"],
        "Anom F1": a["head_b_anomaly"]["f1"],
        "Q-Exp F1": a["head_c_quantum_exposure"]["macro_f1"],
        "Risk R²": a["head_e_risk_regression"]["r2"],
        "NDCG@100": a["head_d_migration_priority"]["ndcg_at_100"],
    } for a in abls]
    st.dataframe(pd.DataFrame(ar), width="stretch")
    st.info("**Honest Ablation Finding:** All 3 domain branches are essential (`Anom F1` collapses to `0.1200` without Temporal; `Q-Exp F1` collapses to `0.2539` without Quantum). On static 3-token fusion, concatenation (`0.7258`) slightly beats self-attention (`0.7243`).")

    st.markdown("#### Paired McNemar Tests vs Baselines (Raw Accuracy)")
    mcn = [{"Comparison": k, **v} for k, v in qacin.get("paired_mcnemar_tests", {}).items()]
    st.dataframe(pd.DataFrame(mcn), width="stretch")

with t4:
    st.success("Dashboard runs strictly in **inference-only mode** using pre-trained artifacts saved in `models/`. No live training runs inside Streamlit.")
    mf_files = sorted(MODEL_MANIFEST_DIR.glob("*.json")) if MODEL_MANIFEST_DIR.exists() else []
    reg_rows = []
    for mf in mf_files:
        m = load_json_artifact(str(mf))
        fpath = MODELS_DIR / mf.name.replace(".json", "")
        reg_rows.append({
            "Model Name": m.get("model_name"),
            "Version": m.get("model_version"),
            "Artifact Path": m.get("artifact_path"),
            "Size (KB)": round(m.get("size_bytes", 0) / 1024, 1),
            "Training Date": m.get("training_date"),
            "SHA-256 (prefix)": str(m.get("sha256", ""))[:16] + "...",
        })
    if reg_rows:
        st.dataframe(pd.DataFrame(reg_rows), width="stretch", hide_index=True)
    else:
        st.warning("No model manifests found in `models/manifests/`.")

    st.caption("To retrain models offline outside the dashboard, run `python3 ai_models/train_baselines.py` or `python3 qacin_architecture/train_qacin.py` from CLI.")

integrity_note("All metrics are computed strictly from independent held-out test predictions grouped by `system_id` (zero entity overlap).")
