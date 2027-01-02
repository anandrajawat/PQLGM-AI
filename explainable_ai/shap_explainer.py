"""Explainable AI Engine for PQLGM-AI (v2.0).

Combines:
  1. TreeSHAP on the fair/tuned XGBoost vulnerability model (global, per-class, local)
  2. Integrated Gradients on QACIN-Concat (v2.0 neural attribution across all 3 branches)
  3. Explanation stability evaluation under input Gaussian noise (Spearman rank correlation)

SCIENTIFIC INTEGRITY NOTE:
Feature attributions reflect statistical correlations learned from the synthetic PQCTID
dataset. They do NOT establish causation or mathematical proof of cryptographic security.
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
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ai_models.data_splits import ALL_NUMERIC_FEATURES, CATEGORICAL_FEATURES, prepare_tabular_data
from qacin_architecture.model import QACIN
from qacin_architecture.train_qacin import slice_branch_features

ART_DIR = ROOT / "ai_models" / "artifacts"
MODELS_DIR = ROOT / "models"
SHAP_OUT = ROOT / "explainable_ai" / "artifacts" / "global_shap_summary.json"
CLASS_LABELS = ["Low", "Medium", "High", "Critical"]


def compute_qacin_integrated_gradients(
    X_sample: np.ndarray,
    feature_names: List[str],
    steps: int = 24,
) -> Dict[str, Any]:
    """Computes mean |Integrated Gradients| and stability for QACIN v2.0."""
    ckpt_path = MODELS_DIR / "qacin_full.pt"
    if not ckpt_path.exists():
        ckpt_path = ROOT / "qacin_architecture" / "artifacts" / "qacin_full.pt"
    if not ckpt_path.exists():
        return {"available": False}

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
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
        fusion_mode=cfg.get("fusion_mode", "attention" if cfg.get("use_attention", True) else "concat"),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    def _ig_attr(X_in: np.ndarray) -> np.ndarray:
        xc, xt, xq = slice_branch_features(X_in, feature_names)
        xc_t = torch.from_numpy(xc)
        xt_t = torch.from_numpy(xt)
        xq_t = torch.from_numpy(xq)
        with torch.no_grad():
            target_cls = torch.argmax(model(xc_t, xt_t, xq_t)["vuln_logits"], dim=1)
        g_c = torch.zeros_like(xc_t)
        g_t = torch.zeros_like(xt_t)
        g_q = torch.zeros_like(xq_t)
        for alpha in np.linspace(1.0 / steps, 1.0, steps):
            sc = (xc_t * alpha).detach().requires_grad_(True)
            st = (xt_t * alpha).detach().requires_grad_(True)
            sq = (xq_t * alpha).detach().requires_grad_(True)
            logits = model(sc, st, sq)["vuln_logits"]
            chosen = logits.gather(1, target_cls.unsqueeze(1)).sum()
            chosen.backward()
            g_c += sc.grad.detach()
            g_t += st.grad.detach()
            g_q += sq.grad.detach()
        ig_c = (xc_t * (g_c / steps)).abs().mean(dim=0).numpy()
        ig_t = (xt_t * (g_t / steps)).abs().mean(dim=0).numpy()
        ig_q = (xq_t * (g_q / steps)).abs().mean(dim=0).numpy()
        return np.concatenate([ig_c, ig_t, ig_q])

    from ai_models.data_splits import CRYPTO_NUMERIC_FEATURES, QUANTUM_EXPOSURE_FEATURES, TEMPORAL_BEHAVIOR_FEATURES
    c_names = [f for f in feature_names if f in CRYPTO_NUMERIC_FEATURES or f.startswith("algorithm_family_") or f.startswith("domain_")]
    t_names = [f for f in feature_names if f in TEMPORAL_BEHAVIOR_FEATURES]
    q_names = [f for f in feature_names if f in QUANTUM_EXPOSURE_FEATURES or f.startswith("migration_status_")]
    branch_names = (
        [f"crypto::{n}" for n in c_names]
        + [f"telemetry::{n}" for n in t_names]
        + [f"quantum::{n}" for n in q_names]
    )

    sub = X_sample[:256]
    attr_clean = _ig_attr(sub)
    rng = np.random.default_rng(42)
    attr_noisy = _ig_attr((sub + rng.normal(0, 0.05, sub.shape)).astype(np.float32))
    rho, _ = stats.spearmanr(attr_clean, attr_noisy)

    order = np.argsort(-attr_clean)
    top = [{"branch_feature": branch_names[i], "mean_abs_ig": round(float(attr_clean[i]), 5)} for i in order[:20]]
    return {
        "available": True,
        "method": "Integrated Gradients (QACIN v2.0, 24 steps, zero baseline)",
        "sample_size": int(len(sub)),
        "noise_stability_spearman_rho": round(float(rho), 5),
        "branch_total_share": {
            "crypto": round(float(attr_clean[:len(c_names)].sum() / attr_clean.sum()), 4),
            "telemetry": round(float(attr_clean[len(c_names):len(c_names)+len(t_names)].sum() / attr_clean.sum()), 4),
            "quantum": round(float(attr_clean[len(c_names)+len(t_names):].sum() / attr_clean.sum()), 4),
        },
        "top_attributions": top,
    }


def compute_global_shap(sample_size: int = 1200) -> Dict[str, Any]:
    SHAP_OUT.parent.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "xgboost_vuln.joblib"
    if not model_path.exists():
        model_path = ART_DIR / "xgboost_vuln.joblib"
    model = joblib.load(model_path)
    data = prepare_tabular_data(seed=1337)
    X_te = data["X_test"]
    fnames = data["feature_names"]

    rng = np.random.default_rng(42)
    idx = rng.choice(len(X_te), size=min(sample_size, len(X_te)), replace=False)
    X_s = X_te[idx]

    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_s)
    arr = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)

    mean_abs_overall = np.mean(np.abs(arr), axis=(0, 2))
    order = np.argsort(-mean_abs_overall)
    global_importance = [
        {"feature": fnames[i], "mean_abs_shap": round(float(mean_abs_overall[i]), 5)}
        for i in order[:20]
    ]

    # Stability test under small Gaussian perturbation (sigma=0.05)
    X_noisy = (X_s[:400] + rng.normal(0, 0.05, X_s[:400].shape)).astype(np.float32)
    sv_n = explainer.shap_values(X_noisy)
    arr_n = np.stack(sv_n, axis=-1) if isinstance(sv_n, list) else np.asarray(sv_n)
    imp_c = np.mean(np.abs(arr[:400]), axis=(0, 2))
    imp_n = np.mean(np.abs(arr_n), axis=(0, 2))
    stab_rho, _ = stats.spearmanr(imp_c, imp_n)

    per_class = {}
    for c, lbl in enumerate(CLASS_LABELS):
        mac = np.mean(np.abs(arr[:, :, c]), axis=0)
        top_c = np.argsort(-mac)[:10]
        per_class[lbl] = [{"feature": fnames[i], "mean_abs_shap": round(float(mac[i]), 5)} for i in top_c]

    probs = model.predict_proba(X_s)
    preds = np.argmax(probs, axis=1)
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

    qacin_ig = compute_qacin_integrated_gradients(X_s, fnames)

    out = {
        "explainer": "SHAP TreeExplainer (Tuned XGBoost Vulnerability Model)",
        "sample_size": int(len(X_s)),
        "treeshap_noise_stability_spearman_rho": round(float(stab_rho), 5),
        "global_feature_importance": global_importance,
        "per_class_importance": per_class,
        "local_examples": local_examples,
        "qacin_integrated_gradients": qacin_ig,
        "integrity_note": (
            "SHAP and Integrated Gradients attributions reflect statistical feature influence "
            "on the trained models (XGBoost and QACIN v2.0 separately) and do NOT constitute "
            "causal findings or mathematical proof of cryptographic security."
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
            xgb_path = MODELS_DIR / "xgboost_vuln.joblib"
            pre_path = MODELS_DIR / "tabular_preprocessors.joblib"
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
        c_sv = sv[pred_c][0] if isinstance(sv, list) else np.asarray(sv)[0, :, pred_c]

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
            "Medium": "Monitor key lifecycle metrics, enable anomaly telemetry, and plan phased migration prior to NIST IR 8547 (Oct 2026) 2030/2035 milestones.",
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
                "Model confidence reflects statistical calibration on synthetic PQCTID and is NOT "
                "proof of cryptographic security."
            ),
        }


if __name__ == "__main__":
    res = compute_global_shap()
    print("TreeSHAP stability rho:", res["treeshap_noise_stability_spearman_rho"])
    print("Top 8 SHAP features:", [(x["feature"], x["mean_abs_shap"]) for x in res["global_feature_importance"][:8]])
    if res["qacin_integrated_gradients"].get("available"):
        print("QACIN IG stability rho:", res["qacin_integrated_gradients"]["noise_stability_spearman_rho"])
        print("QACIN IG branch share:", res["qacin_integrated_gradients"]["branch_total_share"])
