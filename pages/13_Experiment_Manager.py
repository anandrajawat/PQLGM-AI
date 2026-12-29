"""Page 13: Experiment Manager (EXP-01 through EXP-10)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core.config import BENCH_DIR, EVAL_DIR, MODEL_MANIFEST_DIR, SHAP_DIR
from core.data_loader import load_json_artifact
from core.theme import integrity_note, setup_page

setup_page("Experiment Manager", "Reproducible registry of EXP-01 through EXP-10, configurations, artifacts, and model manifests.")

experiments = [
    {"ID": "EXP-01", "Title": "Classical vs Post-Quantum Cryptographic Performance", "Seed": "deterministic", "Artifact": str((BENCH_DIR / "openssl_benchmarks_summary.csv").relative_to(BENCH_DIR.parent.parent)), "Status": "Completed" if (BENCH_DIR / "openssl_benchmarks_summary.csv").exists() else "Missing"},
    {"ID": "EXP-02", "Title": "Quantum Vulnerability Classification (7 Tabular Baselines)", "Seed": "42 / split=1337", "Artifact": "evaluation/results/baseline_evaluation.json", "Status": "Completed" if (EVAL_DIR / "baseline_evaluation.json").exists() else "Missing"},
    {"ID": "EXP-03", "Title": "QACIN Multi-Task vs Conventional ML Architectures", "Seed": "42, 1337, 2025", "Artifact": "evaluation/results/qacin_evaluation.json", "Status": "Completed" if (EVAL_DIR / "qacin_evaluation.json").exists() else "Missing"},
    {"ID": "EXP-04", "Title": "Anomaly Detection (LSTM, Autoencoder, QACIN Head B)", "Seed": "42 / split=1337", "Artifact": "evaluation/results/baseline_evaluation.json", "Status": "Completed" if (EVAL_DIR / "baseline_evaluation.json").exists() else "Missing"},
    {"ID": "EXP-05", "Title": "Quantum Exposure Prediction & Migration Prioritization", "Seed": "42 / split=1337", "Artifact": "evaluation/results/qacin_evaluation.json", "Status": "Completed" if (EVAL_DIR / "qacin_evaluation.json").exists() else "Missing"},
    {"ID": "EXP-06", "Title": "SHAP Explainability & Feature Contribution Analysis", "Seed": "42", "Artifact": "explainable_ai/artifacts/global_shap_summary.json", "Status": "Completed" if (SHAP_DIR / "global_shap_summary.json").exists() else "Missing"},
    {"ID": "EXP-07", "Title": "Classical vs PQC Blockchain Signature Verification", "Seed": "ephemeral", "Artifact": "benchmarking/results/blockchain_experiment_results.json", "Status": "Completed" if (BENCH_DIR / "blockchain_experiment_results.json").exists() else "Missing"},
    {"ID": "EXP-08", "Title": "Hybrid Cryptographic Migration Overhead", "Seed": "ephemeral", "Artifact": "benchmarking/results/blockchain_experiment_results.json", "Status": "Completed" if (BENCH_DIR / "blockchain_experiment_results.json").exists() else "Missing"},
    {"ID": "EXP-09", "Title": "Legal RAG Compliance Provision Mapping Accuracy", "Seed": "deterministic", "Artifact": "evaluation/results/legal_rag_evaluation.json", "Status": "Completed" if (EVAL_DIR / "legal_rag_evaluation.json").exists() else "Missing"},
    {"ID": "EXP-10", "Title": "QACIN Branch & Attention Ablation Study + McNemar Tests", "Seed": "42 / split=1337", "Artifact": "evaluation/results/qacin_evaluation.json", "Status": "Completed" if (EVAL_DIR / "qacin_evaluation.json").exists() else "Missing"},
]
st.dataframe(pd.DataFrame(experiments), width="stretch", hide_index=True)

st.markdown("### Registered Model Manifests (`models/manifests/`)")
manifest_files = sorted(MODEL_MANIFEST_DIR.glob("*.json")) if MODEL_MANIFEST_DIR.exists() else []
if manifest_files:
    for mf in manifest_files:
        with st.expander(mf.name):
            st.json(load_json_artifact(str(mf)))
else:
    st.info("No manifests registered yet.")

st.markdown("### Reproducibility Command")
st.code("python3 experiments/run_all_experiments.py", language="bash")

integrity_note("MLflow tracking is supported via the optional `MLFLOW_TRACKING_URI` environment variable in docker-compose.yml.")
