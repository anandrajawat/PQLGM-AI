"""SHAP Explainable AI Engine for PQLGM-AI.

Uses SHAP TreeExplainer on the trained XGBoost vulnerability model (plus local
real-time explanations for any user-submitted configuration) to produce:
  - Global feature importance (mean |SHAP| per class and overall)
  - Local prediction explanations (top contributing features with sign)
  - Feature interaction summary
  - Human-readable rationale & recommended next action

SCIENTIFIC INTEGRITY NOTE:
Model probabilities and SHAP values explain statistical correlations learned from
the PQCTID dataset. They do NOT constitute mathematical proof of cryptographic security.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ai_models.data_splits import ALL_NUMERIC_FEATURES, CATEGORICAL_FEATURES, prepare_tabular_data

ART_DIR = ROOT / "ai_models" / "artifacts"
SHAP_OUT = ROOT / "explainable_ai" / "artifacts" / "global_shap_summary.json"
CLASS_LABELS = ["Low", "Medium", "High", "Critical"]


def compute_global_shap(sample_size: int = 1200) -> Dict[str, Any]:
    SHAP_OUT.parent.mkdir(parents=True, exist_ok=True)
    model = joblib.load(ART_DIR / "xgboost_vuln.joblib")
    data = prepare_tabular_data(seed=1337)
    X_te = data["X_test"]
    fnames = data["feature_names"]

    rng = np.random.default_rng(42)
    idx = rng.choice(len(X_te), size=min(sample_size, len(X_te)), replace=False)
    X_s = X_te[idx]

    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_s)

    # Handle both shap 0.4x list-of-arrays and shap 0.5x 3D ndarray (N, F, C)
    if isinstance(sv, list):
        arr = np.stack(sv, axis=-1)  # (N, F, C)
    else:
        arr = np.asarray(sv)

    mean_abs_overall = np.mean(np.abs(arr), axis=(0, 2))
    order = np.argsort(-mean_abs_overall)
    global_importance = [
        {"feature": fnames[i], "mean_abs_shap": round(float(mean_abs_overall[i]), 5)}
        for i in order[:20]
    ]

    per_class = {}
    for c, lbl in enumerate(CLASS_LABELS):
        mac = np.mean(np.abs(arr[:, :, c]), axis=0)
        top_c = np.argsort(-mac)[:10]
        per_class[lbl] = [
            {"feature": fnames[i], "mean_abs_shap": round(float(mac[i]), 5)}
            for i in top_c
        ]

    # Sample local explanation examples (one per predicted class)
    preds = np.argmax(model.predict_proba(X_s), axis=1)
    probs = model.predict_proba(X_s)
    local_examples = []
    for c, lbl in enumerate(CLASS_LABELS):
        matches = np.flatnonzero(preds == c)
        if len(matches) == 0:
            continue
        m_idx = int(matches[0])
        c_sv = arr[m_idx, :, c]
        top_f = np.argsort(-np.abs(c_sv))[:8]
        local_examples.append({
            "predicted_class": lbl,
            "confidence": round(float(probs[m_idx, c]), 4),
            "class_probabilities": {CLASS_LABELS[k]: round(float(probs[m_idx, k]), 4) for k in range(4)},
            "top_contributions": [
                {"feature": fnames[j], "shap_value": round(float(c_sv[j]), 5), "direction": "increases_risk" if c_sv[j] > 0 else "reduces_risk"}
                for j in top_f
            ],
        })

    out = {
        "explainer": "SHAP TreeExplainer (XGBoost Vulnerability Model)",
        "sample_size": int(len(X_s)),
        "global_feature_importance": global_importance,
        "per_class_importance": per_class,
        "local_examples": local_examples,
        "integrity_note": (
            "SHAP attributions reflect statistical feature influence on the trained ML model "
            "and do NOT constitute mathematical proof of cryptographic security."
        ),
    }
    SHAP_OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


class LiveSHAPExplainer:
    """Provides real-time local SHAP explanations for submitted configurations."""

    def __init__(self) -> None:
        self._model = None
        self._pre = None
        self._explainer = None

    def _ensure_loaded(self) -> None:
        if self._model is None:
            models_dir = ROOT / "models"
            xgb_path = models_dir / "xgboost_vuln.joblib"
            pre_path = models_dir / "tabular_preprocessors.joblib"
            if not xgb_path.exists():
                xgb_path = ART_DIR / "xgboost_vuln.joblib"
            if not pre_path.exists():
                pre_path = ART_DIR / "tabular_preprocessors.joblib"
            self._model = joblib.load(xgb_path)
            if hasattr(self._model, "set_params"):
                self._model.set_params(n_jobs=1)
            self._pre = joblib.load(pre_path)
            self._explainer = shap.TreeExplainer(self._model)

    def explain_instance(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._ensure_loaded()
        row = {f: float(payload.get(f, 0.0)) for f in ALL_NUMERIC_FEATURES}
        cat_row = {c: str(payload.get(c, "unknown")) for c in CATEGORICAL_FEATURES}
        df_num = np.array([[row[f] for f in ALL_NUMERIC_FEATURES]], dtype=np.float32)
        df_cat = pd.DataFrame([cat_row])

        Xn = self._pre["scaler"].transform(df_num)
        Xc = self._pre["ohe"].transform(df_cat)
        X = np.hstack([Xn, Xc]).astype(np.float32)
        fnames = self._pre["feature_names"]

        probs = self._model.predict_proba(X)[0]
        pred_c = int(np.argmax(probs))
        pred_lbl = CLASS_LABELS[pred_c]

        sv = self._explainer.shap_values(X)
        if isinstance(sv, list):
            c_sv = sv[pred_c][0]
        else:
            c_sv = np.asarray(sv)[0, :, pred_c]

        top_idx = np.argsort(-np.abs(c_sv))[:8]
        contribs = [
            {
                "feature": fnames[i],
                "shap_value": round(float(c_sv[i]), 5),
                "direction": "increases_predicted_class_prob" if c_sv[i] > 0 else "decreases_predicted_class_prob",
            }
            for i in top_idx
        ]

        actions = {
            "Critical": "Initiate immediate PQC migration planning (ML-KEM-768 / ML-DSA-65), enforce hybrid transition for HNDL flows, and trigger key rotation review.",
            "High": "Schedule near-term cryptographic upgrade pilot and evaluate regulatory obligations (NIST FIPS 203/204, GDPR Art. 32, DPDP Act s.8(5)).",
            "Medium": "Monitor key lifecycle metrics, enable anomaly telemetry, and plan phased migration prior to 2030/2035 milestones.",
            "Low": "Maintain current configuration with periodic cryptographic agility reviews and automated log auditing.",
        }

        return {
            "decision_type": "ML_PREDICTION_WITH_SHAP_EXPLANATION",
            "predicted_class": pred_lbl,
            "confidence": round(float(probs[pred_c]), 4),
            "class_probabilities": {CLASS_LABELS[i]: round(float(probs[i]), 4) for i in range(4)},
            "important_contributing_features": contribs,
            "explanation": (
                f"Predicted '{pred_lbl}' (confidence {probs[pred_c]*100:.1f}%), primarily driven by "
                + ", ".join(f"{c['feature']} ({c['shap_value']:+.3f})" for c in contribs[:3])
                + "."
            ),
            "recommended_next_action": actions[pred_lbl],
            "security_disclaimer": (
                "Model confidence reflects statistical calibration on PQCTID and is NOT "
                "proof of cryptographic security."
            ),
        }


if __name__ == "__main__":
    res = compute_global_shap()
    print("Top 8 SHAP features:", [(x["feature"], x["mean_abs_shap"]) for x in res["global_feature_importance"][:8]])
