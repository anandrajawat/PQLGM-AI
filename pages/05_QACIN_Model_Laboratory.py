"""Page 05: QACIN Model Laboratory (v2.0 — 5-Seed, Fair Baselines, MTL vs STL, Ranking, Calibration, Robustness)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.config import EVAL_DIR, MODEL_MANIFEST_DIR, MODELS_DIR
from core.data_loader import load_core_artifacts, load_json_artifact
from core.theme import apply_plotly_theme, integrity_note, kpi_card, setup_page

setup_page(
    "QACIN Model Laboratory",
    "QACIN v2.0 (zero dead LSTM params) — 5-seed validation, fair full-fold baselines, STL vs MTL, Critical-class optimization, calibration, ranking, robustness, and Holm-corrected McNemar tests.",
)

art = load_core_artifacts()
qacin = art["qacin"]
base = art["baselines"]
rnk = load_json_artifact(str(EVAL_DIR / "migration_ranking_evaluation.json"))
cal = load_json_artifact(str(EVAL_DIR / "calibration_evaluation.json"))

if not qacin:
    st.warning("QACIN evaluation artifact not found. Run `python3 qacin_architecture/train_qacin.py`.")
    st.stop()

full = qacin["full_qacin_seed42"]
ms_c = qacin.get("multi_seed_summary_concat", {})
ms_a = qacin.get("multi_seed_summary_attention", {})
ha = full["head_a_vulnerability"]

c1, c2, c3, c4 = st.columns(4)
with c1:
    kpi_card("Concat Accuracy (5-seed)", f"{ms_c.get('vuln_accuracy', {}).get('mean', ha['accuracy'])*100:.2f}%", f"±{ms_c.get('vuln_accuracy', {}).get('std', 0)*100:.2f}% · {full['num_params']:,} params")
with c2:
    kpi_card("Macro F1 (5-seed)", f"{ms_c.get('vuln_macro_f1', {}).get('mean', ha['macro_f1']):.4f}", f"Temp ECE: {ms_c.get('vuln_ece_temp', {}).get('mean', ha['ece']):.5f}", "#34d399")
with c3:
    kpi_card("Critical F1 (5-seed)", f"{ms_c.get('critical_f1', {}).get('mean', ha.get('critical_f1', 0)):.4f}", f"R={ms_c.get('critical_recall', {}).get('mean', 0)*100:.1f}% · P={ms_c.get('critical_precision', {}).get('mean', 0)*100:.1f}%", "#818cf8")
with c4:
    kpi_card("NDCG@100 (5-seed)", f"{ms_c.get('ndcg_at_100', {}).get('mean', 0):.4f}", f"±{ms_c.get('ndcg_at_100', {}).get('std', 0):.4f} · Huber Loss", "#fbbf24")

t1, t2, t3, t4, t5, t6 = st.tabs([
    "Diagnostic Curves", "Fair Baselines & Critical", "Ablations & MTL vs STL",
    "Ranking & Calibration", "Robustness & McNemar", "Saved Models Registry",
])

with t1:
    l1, l2 = st.columns(2)
    with l1:
        fig_roc = go.Figure()
        for lbl, col in [("Low", "#34d399"), ("Medium", "#818cf8"), ("High", "#fbbf24"), ("Critical", "#fb7185")]:
            rc = ha["roc_curves"][lbl]
            fig_roc.add_trace(go.Scatter(x=rc["fpr"], y=rc["tpr"], name=lbl, mode="lines", line=dict(color=col, width=2)))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Random", mode="lines", line=dict(dash="dash", color="#64748b")))
        fig_roc.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", xaxis_range=[0, 1.01], yaxis_range=[0, 1.01])
        st.plotly_chart(apply_plotly_theme(fig_roc, 340, f"ROC Curves (Macro AUC = {ha['roc_auc_ovr_macro']:.4f})"), width="stretch")
    with l2:
        cm = np.array(ha["confusion_matrix"])
        fig_cm = go.Figure(go.Heatmap(
            z=cm, x=["Low", "Medium", "High", "Critical"], y=["Low", "Medium", "High", "Critical"],
            colorscale="Teal", text=cm.astype(str), texttemplate="%{text}",
        ))
        fig_cm.update_layout(xaxis_title="Predicted", yaxis_title="Actual", yaxis_autorange="reversed")
        st.plotly_chart(apply_plotly_theme(fig_cm, 340, "Confusion Matrix (Held-Out Test Set, n=37,644)"), width="stretch")

    l3, l4 = st.columns(2)
    with l3:
        fig_pr = go.Figure()
        for lbl, col in [("Low", "#34d399"), ("Medium", "#818cf8"), ("High", "#fbbf24"), ("Critical", "#fb7185")]:
            pc = ha["pr_curves"][lbl]
            fig_pr.add_trace(go.Scatter(x=pc["recall"], y=pc["precision"], name=lbl, mode="lines", line=dict(color=col, width=2)))
        fig_pr.update_layout(xaxis_title="Recall", yaxis_title="Precision")
        st.plotly_chart(apply_plotly_theme(fig_pr, 320, f"Precision-Recall Curves (Macro AP = {ha['pr_auc_macro']:.4f})"), width="stretch")
    with l4:
        hist = full.get("training_history", [])
        if hist:
            fig_h = go.Figure([
                go.Scatter(x=[h["epoch"] for h in hist], y=[h["train_loss"] for h in hist], name="Multi-Task Train Loss", mode="lines+markers", line=dict(color="#22d3ee")),
                go.Scatter(x=[h["epoch"] for h in hist], y=[h["val_vuln_loss"] for h in hist], name="Val Vulnerability Loss", mode="lines+markers", line=dict(color="#fb7185")),
            ])
            fig_h.update_layout(xaxis_title="Epoch", yaxis_title="Loss")
            st.plotly_chart(apply_plotly_theme(fig_h, 320, "Training & Validation Convergence (12 epochs)"), width="stretch")

with t2:
    ceil = base.get("tabular_baselines", {}).get("formula_ceiling", {})
    if ceil:
        st.info(f"**Synthetic Formula Reference Ceiling (noiseless):** Accuracy = `{ceil['accuracy']}` · Macro F1 = `{ceil['macro_f1']}` · Critical F1 = `{ceil['critical_f1']}` — {ceil['note']}")
    rows = []
    for m in base.get("tabular_baselines", {}).get("models", []):
        rows.append({
            "Model": m["model"], "Weighting": m.get("weighting", "-"), "Train Rows": m.get("train_rows_used", 0),
            "Accuracy": m["accuracy"], "Macro F1": m["macro_f1"], "Weighted F1": m["weighted_f1"],
            "ROC-AUC": m["roc_auc_ovr_macro"], "ECE": m["ece"],
            "Crit Recall": m.get("critical_recall", 0), "Crit Prec": m.get("critical_precision", 0), "Crit F1": m.get("critical_f1", 0),
        })
    if ms_c:
        rows.append({
            "Model": "QACIN-Concat v2.0 (5-seed mean)", "Weighting": "dampened_p0.4", "Train Rows": 174924,
            "Accuracy": ms_c["vuln_accuracy"]["mean"], "Macro F1": ms_c["vuln_macro_f1"]["mean"], "Weighted F1": ms_c["vuln_weighted_f1"]["mean"],
            "ROC-AUC": ms_c["vuln_roc_auc"]["mean"], "ECE": ms_c["vuln_ece_raw"]["mean"],
            "Crit Recall": ms_c["critical_recall"]["mean"], "Crit Prec": ms_c["critical_precision"]["mean"], "Crit F1": ms_c["critical_f1"]["mean"],
        })
    if ms_a:
        rows.append({
            "Model": "QACIN-Attention v2.0 (5-seed mean)", "Weighting": "dampened_p0.4", "Train Rows": 174924,
            "Accuracy": ms_a["vuln_accuracy"]["mean"], "Macro F1": ms_a["vuln_macro_f1"]["mean"], "Weighted F1": ms_a["vuln_weighted_f1"]["mean"],
            "ROC-AUC": ms_a["vuln_roc_auc"]["mean"], "ECE": ms_a["vuln_ece_raw"]["mean"],
            "Crit Recall": ms_a["critical_recall"]["mean"], "Crit Prec": ms_a["critical_precision"]["mean"], "Crit F1": ms_a["critical_f1"]["mean"],
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.markdown("#### Critical-Class Loss & Threshold Optimization (EXP-04, QACIN-Concat)")
    st.dataframe(pd.DataFrame(qacin.get("critical_class_optimization", [])), width="stretch", hide_index=True)

    st.markdown("#### Temporal Anomaly Sequence Baselines (Test Unit: 1,196 10-Step Sequences)")
    st.caption("NOT directly comparable row-for-row with the 37,644 tabular rows scored by QACIN Head B.")
    arows = base.get("temporal_anomaly_baselines", {}).get("models", [])
    st.dataframe(pd.DataFrame(arows)[[c for c in ["model", "precision", "recall", "f1", "roc_auc", "false_alarm_rate", "test_unit"] if c in (arows[0] if arows else {})]], width="stretch", hide_index=True)

with t3:
    abls = qacin.get("ablation_study", [])
    ar = [{
        "Variant": a["variant"], "Params": a["num_params"],
        "Vuln Acc": a["head_a_vulnerability"]["accuracy"],
        "Macro F1": a["head_a_vulnerability"]["macro_f1"],
        "ECE": a["head_a_vulnerability"]["ece"],
        "Crit F1": a["head_a_vulnerability"].get("critical_f1", 0),
        "Anom F1": a["head_b_anomaly"]["f1"],
        "Risk R²": a["head_e_risk_regression"]["r2"],
        "NDCG@100": a["head_d_migration_priority"]["ndcg_at_100"],
        "Lat (ms/1k)": a["inference_latency_ms_per_1k"],
    } for a in abls]
    st.dataframe(pd.DataFrame(ar), width="stretch", hide_index=True)

    stl = qacin.get("single_task_vs_multitask", {})
    if stl:
        st.markdown("#### EXP-07: Independent Single-Task Networks (6 Models, Total Params: " + f"{stl.get('total_params_all_6', 0):,})")
        st.json({k: v for k, v in stl.items() if k != "total_params_all_6"})
        st.info("**Honest MTL vs STL Finding:** On this synthetic formula dataset, `SharedEncoderMTL` (111,195 params) and independent `SingleTaskNet` models (83,547 total params) match or slightly exceed branched `QACIN-Concat` (146,043 params) and `QACIN-Attention` (183,483 params).")

with t4:
    if rnk:
        st.markdown("#### EXP-06: Migration Priority Ranking Benchmark (10 Methods)")
        st.caption(rnk.get("circularity_disclosure", ""))
        rr = pd.DataFrame(rnk.get("rankings", []))
        show_r = [c for c in ["model", "type", "ndcg_at_10", "ndcg_at_50", "ndcg_at_100", "ndcg_at_500", "precision_at_100", "spearman_rho", "kendall_tau", "r2"] if c in rr.columns]
        st.dataframe(rr[show_r], width="stretch", hide_index=True)
    if cal:
        st.markdown("#### EXP-05: Validation-Only Calibration Evaluation")
        cm_df = pd.DataFrame([{k: v for k, v in m.items() if k not in ("reliability_bins", "per_class_ece")} for m in cal.get("methods", [])])
        st.dataframe(cm_df, width="stretch", hide_index=True)

with t5:
    st.markdown("#### EXP-11: QACIN-Concat Robustness Under Noise, Missingness & Shift")
    st.dataframe(pd.DataFrame(qacin.get("robustness_evaluation", [])), width="stretch", hide_index=True)
    st.markdown("#### Paired McNemar Tests (Edwards-Corrected + Holm-Bonferroni Adjusted)")
    mcn = [{"Comparison": k, **v} for k, v in qacin.get("paired_mcnemar_tests", {}).items()]
    st.dataframe(pd.DataFrame(mcn), width="stretch", hide_index=True)

with t6:
    st.success("Dashboard runs strictly in **inference-only mode** using pre-trained artifacts saved in `models/`.")
    mf_files = sorted(MODEL_MANIFEST_DIR.glob("*.json")) if MODEL_MANIFEST_DIR.exists() else []
    reg_rows = []
    for mf in mf_files:
        m = load_json_artifact(str(mf))
        fpath = MODELS_DIR / mf.name.replace(".json", "")
        reg_rows.append({"Artifact": fpath.name, "Exists": fpath.exists(), "Metadata": m.get("model_type", mf.stem)})
    if reg_rows:
        st.dataframe(pd.DataFrame(reg_rows), width="stretch", hide_index=True)

integrity_note(
    "PQCTID labels come from a disclosed synthetic formula + N(0, 0.08) noise. "
    "Head C copies an exact deterministic rule (100% ceiling); Head F includes randomly sampled labels in non-legal domains and is excluded from predictive claims. "
    "ML performance never proves cryptographic security."
)
