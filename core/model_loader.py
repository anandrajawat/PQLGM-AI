"""Cached resource loaders for engines & pre-trained models stored in `models/`.

Strictly inference-only: ZERO live training occurs anywhere in the dashboard.
"""
from __future__ import annotations

from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch

from ai_models.data_splits import ALL_NUMERIC_FEATURES, CATEGORICAL_FEATURES
from blockchain_engine.pqc_chain import PQCBlockchainTestbed
from core.config import CLASS_LABELS, MODELS_DIR, QACIN_MODEL_PATH
from cryptographic_engine.analyzer import CryptoAlgorithmAnalyzer
from explainable_ai.shap_explainer import LiveSHAPExplainer
from governance_engine.framework import GovernanceAssessmentEngine
from legal_intelligence.rag_engine import LegalRAGEngine
from pqc_engine.pqc_manager import PQCManager
from qacin_architecture.model import QACIN
from qacin_architecture.train_qacin import slice_branch_features
from quantum_threat_engine.threat_model import QuantumThreatModel


class PretrainedModelHub:
    """Loads pre-trained models strictly from `models/` and runs CPU inference only."""

    MODEL_FILES = {
        "QACIN (Multi-Task, PyTorch)": "qacin_full.pt",
        "XGBoost": "xgboost_vuln.joblib",
        "LightGBM": "lightgbm_vuln.joblib",
        "Random Forest": "random_forest_vuln.joblib",
        "Logistic Regression": "logistic_regression_vuln.joblib",
    }

    def __init__(self) -> None:
        self._pre: Dict[str, Any] | None = None
        self._sklearn_models: Dict[str, Any] = {}
        self._qacin: QACIN | None = None
        self._qacin_fnames: List[str] = []

    def available_models(self) -> List[str]:
        return [label for label, fname in self.MODEL_FILES.items() if (MODELS_DIR / fname).exists()]

    def _ensure_preprocessors(self) -> Dict[str, Any]:
        if self._pre is None:
            self._pre = joblib.load(MODELS_DIR / "tabular_preprocessors.joblib")
        return self._pre

    def _vectorize(self, payload: Dict[str, Any]) -> tuple[np.ndarray, List[str]]:
        pre = self._ensure_preprocessors()
        df_num = np.array([[float(payload.get(f, 0.0)) for f in ALL_NUMERIC_FEATURES]], dtype=np.float32)
        df_cat = pd.DataFrame([{c: str(payload.get(c, "unknown")) for c in CATEGORICAL_FEATURES}])
        Xn = pre["scaler"].transform(df_num)
        Xc = pre["ohe"].transform(df_cat)
        return np.hstack([Xn, Xc]).astype(np.float32), pre["feature_names"]

    def _ensure_qacin(self) -> tuple[QACIN, List[str]]:
        if self._qacin is None:
            ckpt = torch.load(QACIN_MODEL_PATH, map_location="cpu", weights_only=False)
            cfg = ckpt["config"]
            model = QACIN(
                crypto_dim=cfg["crypto_dim"],
                temporal_dim=cfg["temporal_dim"],
                quantum_dim=cfg["quantum_dim"],
                num_compliance_classes=cfg["num_compliance_classes"],
                embed_dim=cfg["embed_dim"],
                num_heads=cfg["num_heads"],
                dropout=cfg.get("dropout", 0.15),
                use_crypto=cfg["use_crypto"],
                use_temporal=cfg["use_temporal"],
                use_quantum=cfg["use_quantum"],
                use_attention=cfg.get("use_attention", False),
                fusion_mode=cfg.get("fusion_mode", "attention" if cfg.get("use_attention", True) else "concat"),
            )
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            self._qacin = model
            self._qacin_fnames = ckpt["feature_names"]
        return self._qacin, self._qacin_fnames

    def predict(self, model_label: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        X, fnames = self._vectorize(payload)
        fname = self.MODEL_FILES[model_label]

        if fname == "qacin_full.pt":
            model, q_fnames = self._ensure_qacin()
            Xc, Xt, Xq = slice_branch_features(X, q_fnames or fnames)
            with torch.no_grad():
                out = model(torch.from_numpy(Xc), torch.from_numpy(Xt), torch.from_numpy(Xq))
                v_prob = torch.softmax(out["vuln_logits"], dim=1)[0].numpy()
                anom_prob = float(torch.softmax(out["anomaly_logits"], dim=1)[0, 1].item())
                qexp_prob = torch.softmax(out["qexp_logits"], dim=1)[0].numpy()
                risk_score = float(np.clip(out["risk"][0].item(), 0.0, 1.0))
                priority = float(np.clip(out["priority"][0].item(), 0.0, 100.0))
            pred_c = int(np.argmax(v_prob))
            qexp_c = int(np.argmax(qexp_prob))
            return {
                "model_used": model_label,
                "artifact_path": f"models/{fname}",
                "predicted_class": CLASS_LABELS[pred_c],
                "confidence": round(float(v_prob[pred_c]), 4),
                "class_probabilities": {CLASS_LABELS[i]: round(float(v_prob[i]), 4) for i in range(4)},
                "multi_task_outputs": {
                    "anomaly_probability": round(anom_prob, 4),
                    "predicted_quantum_exposure": ["Minimal", "Low", "High", "Critical"][qexp_c],
                    "migration_priority_score": round(priority, 2),
                    "risk_score": round(risk_score, 4),
                },
            }

        if model_label not in self._sklearn_models:
            clf = joblib.load(MODELS_DIR / fname)
            if hasattr(clf, "set_params") and "n_jobs" in clf.get_params():
                clf.set_params(n_jobs=1)
            self._sklearn_models[model_label] = clf

        probs = self._sklearn_models[model_label].predict_proba(X)[0]
        pred_c = int(np.argmax(probs))
        return {
            "model_used": model_label,
            "artifact_path": f"models/{fname}",
            "predicted_class": CLASS_LABELS[pred_c],
            "confidence": round(float(probs[pred_c]), 4),
            "class_probabilities": {CLASS_LABELS[i]: round(float(probs[i]), 4) for i in range(4)},
        }


@st.cache_resource(show_spinner=False)
def get_model_hub() -> PretrainedModelHub:
    return PretrainedModelHub()


@st.cache_resource(show_spinner=False)
def get_crypto_analyzer() -> CryptoAlgorithmAnalyzer:
    return CryptoAlgorithmAnalyzer()


@st.cache_resource(show_spinner=False)
def get_pqc_manager() -> PQCManager:
    return PQCManager()


@st.cache_resource(show_spinner=False)
def get_quantum_model() -> QuantumThreatModel:
    return QuantumThreatModel()


@st.cache_resource(show_spinner=False)
def get_legal_rag() -> LegalRAGEngine:
    return LegalRAGEngine()


@st.cache_resource(show_spinner=False)
def get_governance_engine() -> GovernanceAssessmentEngine:
    return GovernanceAssessmentEngine()


@st.cache_resource(show_spinner=False)
def get_live_shap() -> LiveSHAPExplainer:
    return LiveSHAPExplainer()


@st.cache_resource(show_spinner=False)
def get_blockchain_testbed() -> PQCBlockchainTestbed:
    return PQCBlockchainTestbed()
