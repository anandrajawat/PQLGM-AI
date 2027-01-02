"""EXP-05 (Calibration & Reliability) & EXP-06 (Migration Priority Ranking Suite).

Resolves QACIN A8 (missing ranking baselines) & Calibration/Statistical requirements:
  - Migration Priority Ranking Suite (10 methods, identical grouped split):
      1. Ridge Linear Regression
      2. Random Forest Regressor
      3. XGBoost Regressor
      4. LightGBM Regressor
      5. CatBoost Regressor
      6. XGBoost LambdaMART (rank:ndcg grouped by system_id)
      7. LightGBM LambdaMART (lambdarank grouped by system_id)
      8. QACIN-Concat ranking head
      9. QACIN-Attention ranking head (from qacin_evaluation.json)
     10. Deterministic Formula Reference Ceiling
  - Calibration Suite (validation-only fitting, zero test leakage):
      * Raw probabilities
      * Temperature Scaling (val NLL)
      * Vector / Platt Scaling (val logistic regression on logits)
      * Isotonic Regression (one-vs-rest, val-only)
      * Reliability diagrams + per-class ECE + Adaptive ECE + Brier + NLL
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List

warnings.filterwarnings("ignore")

import numpy as np
from catboost import CatBoostRegressor
from lightgbm import LGBMRanker, LGBMRegressor
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error, mean_squared_error, ndcg_score, r2_score
from sklearn.preprocessing import label_binarize
from xgboost import XGBRanker, XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ai_models.data_splits import compute_ece, prepare_tabular_data
from qacin_architecture.train_qacin import apply_temperature, compute_adaptive_ece, fit_temperature, ranking_metrics

RES_DIR = ROOT / "evaluation" / "results"
Q_OUT = ROOT / "qacin_architecture" / "artifacts" / "qacin_v2_outputs.npz"
B_OUT = ROOT / "ai_models" / "artifacts" / "baseline_test_probs.npz"


def _reliability_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> List[Dict[str, float]]:
    conf = np.max(y_prob, axis=1)
    preds = np.argmax(y_prob, axis=1)
    acc = (preds == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if np.any(m):
            rows.append({
                "bin_low": round(float(edges[i]), 2),
                "bin_high": round(float(edges[i + 1]), 2),
                "count": int(m.sum()),
                "mean_conf": round(float(conf[m].mean()), 4),
                "empirical_acc": round(float(acc[m].mean()), 4),
                "gap": round(float(abs(acc[m].mean() - conf[m].mean())), 4),
            })
    return rows


def _per_class_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> Dict[str, float]:
    labels = ["Low", "Medium", "High", "Critical"]
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = {}
    for c, lbl in enumerate(labels):
        p = y_prob[:, c]
        y = (y_true == c).astype(np.float64)
        e = 0.0
        for i in range(n_bins):
            m = (p > edges[i]) & (p <= edges[i + 1])
            if np.any(m):
                e += (m.sum() / len(y)) * abs(float(y[m].mean()) - float(p[m].mean()))
        out[lbl] = round(float(e), 5)
    return out


def _cal_summary(label: str, y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    y_bin = label_binarize(y_true, classes=[0, 1, 2, 3])
    p = np.clip(y_prob, 1e-7, 1.0 - 1e-7)
    p /= p.sum(axis=1, keepdims=True)
    return {
        "method": label,
        "ece": round(compute_ece(y_true, p, 10), 5),
        "adaptive_ece": round(compute_adaptive_ece(y_true, p, 10), 5),
        "brier_ovr_mean": round(float(np.mean([brier_score_loss(y_bin[:, c], p[:, c]) for c in range(4)])), 5),
        "nll": round(float(log_loss(y_true, p, labels=[0, 1, 2, 3])), 5),
        "per_class_ece": _per_class_ece(y_true, p, 10),
        "reliability_bins": _reliability_bins(y_true, p, 10),
    }


def run_ranking_suite(data: Dict[str, Any]) -> Dict[str, Any]:
    print("[Ranking EXP-06] Running Migration Priority Ranking Benchmark (10 methods)...")
    X_tr, X_va, X_te = data["X_train"], data["X_val"], data["X_test"]
    yp_tr, yp_va, yp_te = data["targets"]["target_migration_priority"]

    # Relevance grades (0..4 quintiles) for LambdaMART objectives
    q_edges = np.percentile(yp_tr, [20, 40, 60, 80])
    rel_tr = np.digitize(yp_tr, q_edges).astype(np.int32)

    # Sort train by system_id for LambdaMART group structure
    sys_tr = data["df"].iloc[data["train_idx"]]["system_id"].values
    order_tr = np.argsort(sys_tr)
    X_tr_g, rel_tr_g, sys_tr_g = X_tr[order_tr], rel_tr[order_tr], sys_tr[order_tr]
    _, grp_sizes = np.unique(sys_tr_g, return_counts=True)

    rows = []
    # 1. Deterministic formula reference ceiling
    te_df = data["df"].iloc[data["test_idx"]]
    mosca = te_df["crqc_horizon_years"].values - (te_df["data_lifetime_years"].values + te_df["migration_time_years"].values)
    det_risk = np.clip(
        0.38 * (te_df["quantum_security_bits_theory"].values == 0).astype(float)
        + 0.14 * ((te_df["quantum_security_bits_theory"].values > 0) & (te_df["quantum_security_bits_theory"].values < 112)).astype(float)
        + 0.18 * np.clip(-mosca / 12.0, 0.0, 1.0)
        + 0.16 * te_df["is_anomaly"].values
        + 0.12 * np.clip(te_df["key_age_ratio"].values - 0.5, 0.0, 1.0)
        + 0.08 * te_df["sig_failure_rate"].values
        + 0.07 * te_df["adversarial_score"].values
        - 0.07 * te_df["hsm_backed"].values
        - 0.08 * (te_df["migration_status"].values == "completed").astype(float),
        0.0, 1.0,
    )
    det_prio = np.clip(det_risk * 80.0 + 20.0 * (te_df["is_pqc"].values == 0).astype(float), 0.0, 100.0)
    rm_f = ranking_metrics(yp_te, det_prio, [10, 50, 100, 500])
    rows.append({"model": "Deterministic Formula Ceiling", "type": "reference", "train_time_s": 0.0, "mae": round(float(mean_absolute_error(yp_te, det_prio)), 4), "rmse": round(float(np.sqrt(mean_squared_error(yp_te, det_prio))), 4), "r2": round(float(r2_score(yp_te, det_prio)), 5), **rm_f})

    regressors = [
        ("Ridge Regression", Ridge(alpha=1.0), "regression"),
        ("Random Forest Regressor", RandomForestRegressor(n_estimators=100, max_depth=14, min_samples_leaf=5, n_jobs=2, random_state=42), "regression"),
        ("XGBoost Regressor", XGBRegressor(n_estimators=220, max_depth=6, learning_rate=0.07, subsample=0.85, colsample_bytree=0.85, tree_method="hist", random_state=42, n_jobs=1), "regression"),
        ("LightGBM Regressor", LGBMRegressor(n_estimators=220, max_depth=7, num_leaves=45, learning_rate=0.07, random_state=42, verbose=-1, n_jobs=1), "regression"),
        ("CatBoost Regressor", CatBoostRegressor(iterations=350, depth=6, learning_rate=0.08, random_seed=42, verbose=0, thread_count=2), "regression"),
    ]
    for name, reg, mtype in regressors:
        t0 = time.perf_counter()
        reg.fit(X_tr, yp_tr)
        tr_s = time.perf_counter() - t0
        pred = np.clip(reg.predict(X_te), 0.0, 100.0)
        rm = ranking_metrics(yp_te, pred, [10, 50, 100, 500])
        r = {
            "model": name, "type": mtype, "train_time_s": round(tr_s, 2),
            "mae": round(float(mean_absolute_error(yp_te, pred)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(yp_te, pred))), 4),
            "r2": round(float(r2_score(yp_te, pred)), 5),
            **rm,
        }
        rows.append(r)
        print(f"  {name:26s}: NDCG@10={r['ndcg_at_10']:.5f} NDCG@100={r['ndcg_at_100']:.5f} NDCG@500={r['ndcg_at_500']:.5f} rho={r['spearman_rho']:.5f} R2={r['r2']:.5f}")

    # LambdaMART rankers (grouped by system_id)
    for name, rnk in [
        ("XGBoost LambdaMART", XGBRanker(objective="rank:ndcg", n_estimators=200, max_depth=6, learning_rate=0.07, tree_method="hist", random_state=42, n_jobs=1)),
        ("LightGBM LambdaMART", LGBMRanker(objective="lambdarank", n_estimators=200, max_depth=7, num_leaves=45, learning_rate=0.07, random_state=42, verbose=-1, n_jobs=1)),
    ]:
        t0 = time.perf_counter()
        if isinstance(rnk, XGBRanker):
            qid_tr = np.repeat(np.arange(len(grp_sizes)), grp_sizes)
            rnk.fit(X_tr_g, rel_tr_g, qid=qid_tr)
        else:
            rnk.fit(X_tr_g, rel_tr_g, group=grp_sizes)
        tr_s = time.perf_counter() - t0
        scores = rnk.predict(X_te)
        rm = ranking_metrics(yp_te, scores, [10, 50, 100, 500])
        r = {"model": name, "type": "learning_to_rank", "train_time_s": round(tr_s, 2), "mae": None, "rmse": None, "r2": None, **rm}
        rows.append(r)
        print(f"  {name:26s}: NDCG@10={r['ndcg_at_10']:.5f} NDCG@100={r['ndcg_at_100']:.5f} NDCG@500={r['ndcg_at_500']:.5f} rho={r['spearman_rho']:.5f}")

    # QACIN-Concat ranking head (from saved outputs)
    if Q_OUT.exists():
        qo = np.load(Q_OUT)
        p_c = qo["p_pred_concat"]
        rm_c = ranking_metrics(yp_te, p_c, [10, 50, 100, 500])
        rows.append({"model": "QACIN-Concat (Head D)", "type": "multitask_neural", "train_time_s": None, "mae": round(float(mean_absolute_error(yp_te, p_c)), 4), "rmse": round(float(np.sqrt(mean_squared_error(yp_te, p_c))), 4), "r2": round(float(r2_score(yp_te, p_c)), 5), **rm_c})
        print(f"  {'QACIN-Concat (Head D)':26s}: NDCG@10={rm_c['ndcg_at_10']:.5f} NDCG@100={rm_c['ndcg_at_100']:.5f} NDCG@500={rm_c['ndcg_at_500']:.5f} rho={rm_c['spearman_rho']:.5f}")

    # QACIN-Attention ranking head (from qacin_evaluation.json)
    qe_p = RES_DIR / "qacin_evaluation.json"
    if qe_p.exists():
        qe = json.loads(qe_p.read_text(encoding="utf-8"))
        att = qe.get("multi_seed_runs_attention", [{}])[0].get("head_d_migration_priority", {})
        if att:
            rows.append({"model": "QACIN-Attention (Head D)", "type": "multitask_neural", "train_time_s": None, "mae": None, "rmse": None, "r2": None, **att})

    rows.sort(key=lambda r: r.get("ndcg_at_100", 0.0), reverse=True)
    return {
        "experiment": "EXP-06: Migration Priority Ranking Benchmark",
        "test_rows": int(len(yp_te)),
        "circularity_disclosure": "Target priority is derived from the synthetic risk_score + 20*(1 - is_pqc) + N(0,3); results measure recovery of that synthetic priority order, not independently observed remediation priority.",
        "rankings": rows,
    }


def run_calibration_suite(data: Dict[str, Any]) -> Dict[str, Any]:
    print("[Calibration EXP-05] Fitting post-hoc calibrators STRICTLY on validation fold...")
    y_va = data["targets"]["target_vulnerability_class"][1]
    y_te = data["targets"]["target_vulnerability_class"][2]
    out: Dict[str, Any] = {"experiment": "EXP-05: Calibration & Reliability Evaluation", "validation_only_fit": True, "methods": []}

    if Q_OUT.exists():
        qo = np.load(Q_OUT)
        val_l, te_l = qo["val_logits"], qo["te_logits"]
        val_p, te_p = qo["val_probs"], qo["te_probs"]

        # 1. Raw QACIN-Concat
        out["methods"].append(_cal_summary("QACIN-Concat (Raw)", y_te, te_p))

        # 2. Temperature Scaling (val-only)
        T = fit_temperature(val_l, y_va)
        p_temp = apply_temperature(te_l, T)
        s_t = _cal_summary(f"QACIN-Concat (Temperature T={T:.3f})", y_te, p_temp)
        s_t["temperature_T"] = round(T, 4)
        out["methods"].append(s_t)

        # 3. Vector / Platt Scaling (Multiclass LogReg on validation logits)
        platt = LogisticRegression(C=10.0, max_iter=500)
        platt.fit(val_l, y_va)
        p_platt = platt.predict_proba(te_l)
        out["methods"].append(_cal_summary("QACIN-Concat (Vector/Platt Scaling)", y_te, p_platt))

        # 4. Isotonic Regression (OvR on val probs)
        iso_te = np.zeros_like(te_p)
        for c in range(4):
            ir = IsotonicRegression(out_of_bounds="clip")
            ir.fit(val_p[:, c], (y_va == c).astype(np.float64))
            iso_te[:, c] = ir.predict(te_p[:, c])
        iso_te /= np.clip(iso_te.sum(axis=1, keepdims=True), 1e-8, None)
        out["methods"].append(_cal_summary("QACIN-Concat (Isotonic OvR)", y_te, iso_te))

    # Also evaluate saved baseline test probs (raw)
    if B_OUT.exists():
        bo = np.load(B_OUT)
        for k in bo.files:
            if k == "y_true":
                continue
            out["methods"].append(_cal_summary(f"Baseline: {k}", y_te, bo[k]))

    for m in out["methods"]:
        print(f"  {m['method']:42s}: ECE={m['ece']:.5f} AECE={m['adaptive_ece']:.5f} Brier={m['brier_ovr_mean']:.5f} NLL={m['nll']:.5f}")
    return out


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    data = prepare_tabular_data(seed=1337)
    rank_res = run_ranking_suite(data)
    cal_res = run_calibration_suite(data)
    (RES_DIR / "migration_ranking_evaluation.json").write_text(json.dumps(rank_res, indent=2), encoding="utf-8")
    (RES_DIR / "calibration_evaluation.json").write_text(json.dumps(cal_res, indent=2), encoding="utf-8")
    print("[EXP-05/06] Saved migration_ranking_evaluation.json and calibration_evaluation.json")


if __name__ == "__main__":
    main()
