"""QACIN v2.0 Comprehensive Training, Architecture Comparison, MTL vs STL,
Critical-Class Optimization, Calibration, Robustness & Statistical Validation Suite.

Resolves QACIN A1-A5, A8-A15, B3-B5, B8, B10, C1, C4, C5, C10, C12:
  - Uses QACIN v2.0 (ZERO dead LSTM parameters!).
  - 5 independent seeds [42, 1337, 2025, 7, 99] for QACIN-Concat AND QACIN-Attention.
  - Equal 12-epoch budget for EVERY ablation and architecture variant:
      * QACIN-Attention (3-branch + cross-branch attention)
      * QACIN-Concat (3-branch + direct concatenation)
      * QACIN-Gated (3-branch + learnable branch gates)
      * QACIN-Residual (3-branch + skip-projected residual fusion)
      * QACIN-Lightweight (embed_dim=48, concat)
      * SharedEncoderMTL (single shared encoder over all features)
      * w/o Crypto Encoder / w/o Temporal Encoder / w/o Quantum Encoder
      * Uncertainty-Weighted MTL (Kendall 2018)
  - 6 independent Single-Task Networks (`SingleTaskNet`) comparing MTL vs STL.
  - Critical-Class Optimization study: Unweighted CE, Dampened CE (0.4), Balanced CE (1.0),
    Focal Loss (gamma=2.0), Logit Adjustment, and Validation-tuned Critical threshold.
  - Robustness evaluation (Gaussian telemetry noise, random missingness, CRQC shift,
    adversarial perturbation, algorithm metadata flip).
  - Paired McNemar (Edwards continuity-corrected) + Holm-Bonferroni correction +
    odds-ratio effect sizes + exact p-value formatting (never prints p=0.0!).
  - Validation-only Temperature Scaling calibration reported alongside raw probabilities.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from scipy import optimize, stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    ndcg_score,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ai_models.data_splits import (
    CRYPTO_NUMERIC_FEATURES,
    QUANTUM_EXPOSURE_FEATURES,
    TEMPORAL_BEHAVIOR_FEATURES,
    compute_ece,
    prepare_tabular_data,
)
from qacin_architecture.model import (
    FocalLoss,
    QACIN,
    SharedEncoderMTL,
    SingleTaskNet,
    UncertaintyWeightedMTLLoss,
)

ART_DIR = ROOT / "qacin_architecture" / "artifacts"
MODELS_DIR = ROOT / "models"
RES_DIR = ROOT / "evaluation" / "results"
CLASS_LABELS = ["Low", "Medium", "High", "Critical"]
SEEDS_5 = [42, 1337, 2025, 7, 99]


def slice_branch_features(X: np.ndarray, feature_names: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    c_idx = [i for i, f in enumerate(feature_names) if f in CRYPTO_NUMERIC_FEATURES or f.startswith("algorithm_family_") or f.startswith("domain_")]
    t_idx = [i for i, f in enumerate(feature_names) if f in TEMPORAL_BEHAVIOR_FEATURES]
    q_idx = [i for i, f in enumerate(feature_names) if f in QUANTUM_EXPOSURE_FEATURES or f.startswith("migration_status_")]
    return X[:, c_idx].astype(np.float32), X[:, t_idx].astype(np.float32), X[:, q_idx].astype(np.float32)


def _downsample_keep_ends(x: np.ndarray, y: np.ndarray, max_pts: int = 80) -> Tuple[List[float], List[float]]:
    if len(x) <= max_pts:
        return np.round(x, 4).tolist(), np.round(y, 4).tolist()
    idxs = np.unique(np.linspace(0, len(x) - 1, max_pts, dtype=int))
    return np.round(x[idxs], 4).tolist(), np.round(y[idxs], 4).tolist()


def compute_adaptive_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Equal-mass (adaptive) Expected Calibration Error."""
    conf = np.max(y_prob, axis=1)
    preds = np.argmax(y_prob, axis=1)
    acc = (preds == y_true).astype(np.float64)
    order = np.argsort(conf)
    bins = np.array_split(order, n_bins)
    aece = 0.0
    n = len(y_true)
    for b in bins:
        if len(b) > 0:
            aece += (len(b) / n) * abs(float(acc[b].mean()) - float(conf[b].mean()))
    return float(aece)


def fit_temperature(val_logits: np.ndarray, y_val: np.ndarray) -> float:
    """Fits scalar temperature T > 0 strictly on validation logits by minimizing NLL."""
    def nll_fn(log_t: float) -> float:
        t = np.exp(log_t)
        z = val_logits / t
        z -= z.max(axis=1, keepdims=True)
        ez = np.exp(z)
        probs = ez / ez.sum(axis=1, keepdims=True)
        return float(-np.mean(np.log(np.clip(probs[np.arange(len(y_val)), y_val], 1e-12, 1.0))))
    res = optimize.minimize_scalar(nll_fn, bounds=(-2.0, 2.0), method="bounded")
    return float(np.exp(res.x))


def apply_temperature(logits: np.ndarray, T: float) -> np.ndarray:
    z = logits / T
    z -= z.max(axis=1, keepdims=True)
    ez = np.exp(z)
    return ez / ez.sum(axis=1, keepdims=True)


def ranking_metrics(y_true_score: np.ndarray, y_pred_score: np.ndarray, ks: List[int] = [10, 50, 100, 500]) -> Dict[str, Any]:
    rel_mask = (y_true_score >= np.percentile(y_true_score, 85)).astype(int)
    total_rel = max(1, int(rel_mask.sum()))
    order_pred = np.argsort(-y_pred_score)
    order_true = np.argsort(-y_true_score)
    out: Dict[str, Any] = {"relevant_definition": "top_15_pct_by_true_priority"}
    for k in ks:
        k_eff = min(k, len(y_true_score))
        hits = int(rel_mask[order_pred[:k_eff]].sum())
        overlap = len(set(order_pred[:k_eff]) & set(order_true[:k_eff])) / k_eff
        out[f"precision_at_{k}"] = round(hits / k_eff, 5)
        out[f"recall_at_{k}"] = round(hits / total_rel, 5)
        out[f"ndcg_at_{k}"] = round(float(ndcg_score([y_true_score], [y_pred_score], k=k_eff)), 5)
        out[f"top_{k}_overlap"] = round(overlap, 5)
    rho, p_rho = stats.spearmanr(y_true_score, y_pred_score)
    tau, p_tau = stats.kendalltau(y_true_score, y_pred_score)
    out["spearman_rho"] = round(float(rho), 5)
    out["spearman_p_fmt"] = "< 0.001" if p_rho < 0.001 else f"{p_rho:.4f}"
    out["kendall_tau"] = round(float(tau), 5)
    out["kendall_p_fmt"] = "< 0.001" if p_tau < 0.001 else f"{p_tau:.4f}"
    return out


def _macro_fpr_fnr(cm: np.ndarray) -> Tuple[float, float]:
    n_cls = cm.shape[0]
    total = cm.sum()
    fprs, fnrs = [], []
    for c in range(n_cls):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        tn = total - tp - fp - fn
        fprs.append(fp / (fp + tn) if (fp + tn) > 0 else 0.0)
        fnrs.append(fn / (fn + tp) if (fn + tp) > 0 else 0.0)
    return float(np.mean(fprs)), float(np.mean(fnrs))


def _crit_metrics(cm: np.ndarray) -> Tuple[float, float, float]:
    tp = int(cm[3, 3]); fn = int(cm[3, :].sum() - tp); fp = int(cm[:, 3].sum() - tp)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return round(rec, 5), round(prec, 5), round(f1, 5)


def _mean_std_ci(vals: List[float]) -> Dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    m = float(a.mean())
    sd = float(a.std(ddof=1)) if len(a) > 1 else 0.0
    half = 1.96 * sd / np.sqrt(max(1, len(a)))
    return {
        "mean": round(m, 5),
        "std": round(sd, 5),
        "ci95_low": round(m - half, 5),
        "ci95_high": round(m + half, 5),
    }


def _get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _eval_preds_dict(
    variant_name: str,
    seed: int,
    device: str,
    train_s: float,
    inf_ms_1k: float,
    num_params: int,
    yv_te: np.ndarray,
    v_prob: np.ndarray,
    v_prob_temp: np.ndarray,
    temp_val: float,
    ya_te: np.ndarray,
    a_prob: np.ndarray,
    yq_te: np.ndarray,
    q_prob: np.ndarray,
    yp_te: np.ndarray,
    p_pred: np.ndarray,
    yr_te: np.ndarray,
    r_pred: np.ndarray,
    yc_te: np.ndarray,
    c_prob: Optional[np.ndarray],
    history: Optional[List[Dict[str, Any]]] = None,
    mean_attn: Optional[Any] = None,
) -> Tuple[Dict[str, Any], np.ndarray]:
    v_pred = np.argmax(v_prob, axis=1)
    a_pred = (a_prob >= 0.5).astype(int)
    q_pred = np.argmax(q_prob, axis=1)

    classes = np.arange(4)
    y_bin = label_binarize(yv_te, classes=classes)
    v_prob_c = np.clip(v_prob, 1e-7, 1.0 - 1e-7)
    v_prob_c /= v_prob_c.sum(axis=1, keepdims=True)
    v_temp_c = np.clip(v_prob_temp, 1e-7, 1.0 - 1e-7)
    v_temp_c /= v_temp_c.sum(axis=1, keepdims=True)

    cm_v = confusion_matrix(yv_te, v_pred, labels=classes)
    fpr_m, fnr_m = _macro_fpr_fnr(cm_v)
    crit_r, crit_p, crit_f1 = _crit_metrics(cm_v)

    cm_a = confusion_matrix(ya_te, a_pred, labels=[0, 1])
    tn_a, fp_a, fn_a, tp_a = cm_a.ravel()

    roc_curves, pr_curves = {}, {}
    for c, lbl in enumerate(CLASS_LABELS):
        fpr_a, tpr_a, _ = roc_curve(y_bin[:, c], v_prob_c[:, c])
        fx, fy = _downsample_keep_ends(fpr_a, tpr_a, 80)
        roc_curves[lbl] = {"fpr": fx, "tpr": fy}
        pr_a, rc_a, _ = precision_recall_curve(y_bin[:, c], v_prob_c[:, c])
        pp, pr = _downsample_keep_ends(pr_a, rc_a, 80)
        pr_curves[lbl] = {"precision": pp, "recall": pr}

    head_f_res = {"status": "omitted_synthetic_random_labels"}
    if c_prob is not None:
        c_pred = np.argmax(c_prob, axis=1)
        head_f_res = {
            "accuracy": round(float(accuracy_score(yc_te, c_pred)), 5),
            "macro_f1": round(float(f1_score(yc_te, c_pred, average="macro", zero_division=0)), 5),
            "integrity_note": "Diagnostic only: non-legal-domain compliance labels were randomly drawn from subsets of provisions in generate_pqctid.py.",
        }

    out = {
        "variant": variant_name,
        "seed": seed,
        "device": device,
        "train_time_s": round(train_s, 2),
        "inference_latency_ms_per_1k": round(inf_ms_1k, 3),
        "num_params": int(num_params),
        "head_a_vulnerability": {
            "accuracy": round(float(accuracy_score(yv_te, v_pred)), 5),
            "balanced_accuracy": round(float(balanced_accuracy_score(yv_te, v_pred)), 5),
            "macro_precision": round(float(precision_score(yv_te, v_pred, average="macro", zero_division=0)), 5),
            "macro_recall": round(float(recall_score(yv_te, v_pred, average="macro", zero_division=0)), 5),
            "macro_f1": round(float(f1_score(yv_te, v_pred, average="macro", zero_division=0)), 5),
            "weighted_f1": round(float(f1_score(yv_te, v_pred, average="weighted", zero_division=0)), 5),
            "roc_auc_ovr_macro": round(float(roc_auc_score(y_bin, v_prob_c, average="macro", multi_class="ovr")), 5),
            "pr_auc_macro": round(float(average_precision_score(y_bin, v_prob_c, average="macro")), 5),
            "macro_fpr": round(fpr_m, 5),
            "macro_fnr": round(fnr_m, 5),
            "brier_score": round(float(np.mean([brier_score_loss(y_bin[:, c], v_prob_c[:, c]) for c in classes])), 5),
            "nll": round(float(log_loss(yv_te, v_prob_c, labels=classes)), 5),
            "ece": round(compute_ece(yv_te, v_prob_c, 10), 5),
            "adaptive_ece": round(compute_adaptive_ece(yv_te, v_prob_c, 10), 5),
            "temp_scaled_T": round(temp_val, 4),
            "temp_scaled_ece": round(compute_ece(yv_te, v_temp_c, 10), 5),
            "temp_scaled_nll": round(float(log_loss(yv_te, v_temp_c, labels=classes)), 5),
            "temp_scaled_brier": round(float(np.mean([brier_score_loss(y_bin[:, c], v_temp_c[:, c]) for c in classes])), 5),
            "critical_recall": crit_r,
            "critical_precision": crit_p,
            "critical_f1": crit_f1,
            "confusion_matrix": cm_v.tolist(),
            "roc_curves": roc_curves,
            "pr_curves": pr_curves,
        },
        "head_b_anomaly": {
            "precision": round(float(precision_score(ya_te, a_pred, zero_division=0)), 5),
            "recall": round(float(recall_score(ya_te, a_pred, zero_division=0)), 5),
            "f1": round(float(f1_score(ya_te, a_pred, zero_division=0)), 5),
            "roc_auc": round(float(roc_auc_score(ya_te, a_prob)), 5),
            "pr_auc": round(float(average_precision_score(ya_te, a_prob)), 5),
            "false_alarm_rate": round(float(fp_a / (fp_a + tn_a)) if (fp_a + tn_a) > 0 else 0.0, 5),
            "confusion_matrix": cm_a.tolist(),
        },
        "head_c_quantum_exposure": {
            "accuracy": round(float(accuracy_score(yq_te, q_pred)), 5),
            "macro_f1": round(float(f1_score(yq_te, q_pred, average="macro", zero_division=0)), 5),
            "integrity_note": "Exact deterministic rule copy (rule ceiling = 1.00000); not independent predictive skill.",
        },
        "head_d_migration_priority": ranking_metrics(yp_te, p_pred, [10, 50, 100, 500]),
        "head_e_risk_regression": {
            "mae": round(float(mean_absolute_error(yr_te, r_pred)), 5),
            "rmse": round(float(np.sqrt(mean_squared_error(yr_te, r_pred))), 5),
            "r2": round(float(r2_score(yr_te, r_pred)), 5),
        },
        "head_f_compliance_mapping": head_f_res,
        "mean_branch_attention_matrix": mean_attn,
    }
    if history is not None:
        out["training_history"] = history
    return out, v_pred


def train_one_qacin(
    variant_name: str,
    data: Dict[str, Any],
    seed: int = 42,
    epochs: int = 12,
    batch_size: int = 512,
    embed_dim: int = 96,
    fusion_mode: str = "concat",
    use_crypto: bool = True,
    use_temporal: bool = True,
    use_quantum: bool = True,
    vuln_loss_mode: str = "dampened_0.4",  # none | dampened_0.4 | balanced | focal_g2 | logit_adj
    use_uncertainty_mtl: bool = False,
    lr: float = 1.5e-3,
    dropout: float = 0.15,
    save_path: Optional[Path] = None,
    return_raw_outputs: bool = False,
) -> Any:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = _get_device()

    fnames = data["feature_names"]
    Xc_tr, Xt_tr, Xq_tr = slice_branch_features(data["X_train"], fnames)
    Xc_va, Xt_va, Xq_va = slice_branch_features(data["X_val"], fnames)
    Xc_te, Xt_te, Xq_te = slice_branch_features(data["X_test"], fnames)

    yv_tr, yv_va, yv_te = data["targets"]["target_vulnerability_class"]
    ya_tr, ya_va, ya_te = data["targets"]["is_anomaly"]
    yq_tr, yq_va, yq_te = data["targets"]["target_quantum_exposure"]
    yp_tr, yp_va, yp_te = data["targets"]["target_migration_priority"]
    yr_tr, yr_va, yr_te = data["targets"]["risk_score"]
    yc_tr, yc_va, yc_te = data["targets"]["target_compliance_control"]
    num_comp = int(max(yc_tr.max(), yc_va.max(), yc_te.max()) + 1)

    ds_tr = TensorDataset(
        torch.from_numpy(Xc_tr), torch.from_numpy(Xt_tr), torch.from_numpy(Xq_tr),
        torch.from_numpy(yv_tr.astype(np.int64)),
        torch.from_numpy(ya_tr.astype(np.int64)),
        torch.from_numpy(yq_tr.astype(np.int64)),
        torch.from_numpy(yp_tr.astype(np.float32)),
        torch.from_numpy(yr_tr.astype(np.float32)),
        torch.from_numpy(yc_tr.astype(np.int64)),
    )
    gen = torch.Generator().manual_seed(seed)
    loader_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, generator=gen)

    v_counts = np.bincount(yv_tr, minlength=4).astype(np.float32)
    priors = torch.tensor(v_counts / v_counts.sum(), device=device)
    log_priors = torch.log(torch.clamp(priors, min=1e-8))

    if vuln_loss_mode == "none":
        loss_v_fn: nn.Module = nn.CrossEntropyLoss()
    elif vuln_loss_mode == "balanced":
        w = torch.tensor(v_counts.sum() / (4.0 * np.maximum(v_counts, 1.0)), device=device)
        loss_v_fn = nn.CrossEntropyLoss(weight=w)
    elif vuln_loss_mode == "focal_g2":
        w = torch.tensor((v_counts.sum() / (4.0 * np.maximum(v_counts, 1.0))) ** 0.35, device=device)
        loss_v_fn = FocalLoss(gamma=2.0, weight=w)
    elif vuln_loss_mode == "logit_adj":
        loss_v_fn = nn.CrossEntropyLoss()
    else:  # dampened_0.4
        w = torch.tensor((v_counts.sum() / (4.0 * np.maximum(v_counts, 1.0))) ** 0.4, device=device)
        loss_v_fn = nn.CrossEntropyLoss(weight=w)

    a_counts = np.bincount(ya_tr, minlength=2).astype(np.float32)
    a_weights = torch.tensor([1.0, min(6.0, float(a_counts[0] / max(a_counts[1], 1.0)) * 0.65)], device=device)

    model = QACIN(
        crypto_dim=Xc_tr.shape[1],
        temporal_dim=Xt_tr.shape[1],
        quantum_dim=Xq_tr.shape[1],
        num_compliance_classes=num_comp,
        embed_dim=embed_dim,
        num_heads=4,
        dropout=dropout,
        use_crypto=use_crypto,
        use_temporal=use_temporal,
        use_quantum=use_quantum,
        fusion_mode=fusion_mode,
        use_head_f=True,
    ).to(device)

    uw_loss = UncertaintyWeightedMTLLoss(num_tasks=6).to(device) if use_uncertainty_mtl else None
    params = list(model.parameters()) + (list(uw_loss.parameters()) if uw_loss is not None else [])
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ce_anom = nn.CrossEntropyLoss(weight=a_weights)
    ce_std = nn.CrossEntropyLoss()
    huber = nn.SmoothL1Loss(beta=0.05)

    Xc_va_t = torch.from_numpy(Xc_va).to(device)
    Xt_va_t = torch.from_numpy(Xt_va).to(device)
    Xq_va_t = torch.from_numpy(Xq_va).to(device)
    yv_va_t = torch.from_numpy(yv_va.astype(np.int64)).to(device)

    t0 = time.perf_counter()
    best_val_loss = float("inf")
    best_state = None
    history = []

    for ep in range(epochs):
        model.train()
        ep_loss = 0.0
        for xc, xt, xq, yv, ya, yq, yp, yr, yc in loader_tr:
            xc, xt, xq = xc.to(device), xt.to(device), xq.to(device)
            yv, ya, yq, yc = yv.to(device), ya.to(device), yq.to(device), yc.to(device)
            yp, yr = yp.to(device), yr.to(device)
            opt.zero_grad()
            out = model(xc, xt, xq)
            v_logits = out["vuln_logits"] + (0.6 * log_priors if vuln_loss_mode == "logit_adj" else 0.0)
            lv = loss_v_fn(v_logits, yv)
            la = ce_anom(out["anomaly_logits"], ya)
            lq = ce_std(out["qexp_logits"], yq)
            lp = huber(out["priority"] / 100.0, yp / 100.0)
            lr_ = nn.functional.mse_loss(out["risk"], yr)
            lc = ce_std(out["compliance_logits"], yc)
            if uw_loss is not None:
                loss = uw_loss([lv, la, lq, lp, lr_, lc])
            else:
                loss = 1.2 * lv + 0.9 * la + 0.8 * lq + 1.0 * lp + 0.9 * lr_ + 0.25 * lc
            loss.backward()
            nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            ep_loss += float(loss.item())
        sched.step()

        model.eval()
        with torch.no_grad():
            vo = model(Xc_va_t, Xt_va_t, Xq_va_t)
            val_vl = vo["vuln_logits"] + (0.6 * log_priors if vuln_loss_mode == "logit_adj" else 0.0)
            vloss = float(loss_v_fn(val_vl, yv_va_t).item())
        history.append({"epoch": ep + 1, "train_loss": round(ep_loss / len(loader_tr), 4), "val_vuln_loss": round(vloss, 4)})
        if vloss < best_val_loss:
            best_val_loss = vloss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_s = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Validation logits for calibration & threshold tuning (zero test leakage!)
    model.eval()
    with torch.no_grad():
        vo = model(Xc_va_t, Xt_va_t, Xq_va_t)
        val_logits = vo["vuln_logits"].cpu().numpy()
        val_probs = torch.softmax(vo["vuln_logits"], dim=1).cpu().numpy()
    T_val = fit_temperature(val_logits, yv_va)

    # Warm-up inference pass on test set before timing
    Xc_te_t = torch.from_numpy(Xc_te).to(device)
    Xt_te_t = torch.from_numpy(Xt_te).to(device)
    Xq_te_t = torch.from_numpy(Xq_te).to(device)
    with torch.no_grad():
        _ = model(Xc_te_t[:256], Xt_te_t[:256], Xq_te_t[:256])
        if device.type == "mps":
            torch.mps.synchronize()
    ti0 = time.perf_counter()
    with torch.no_grad():
        to = model(Xc_te_t, Xt_te_t, Xq_te_t, return_attention=(fusion_mode in ("attention", "gated")))
        if device.type == "mps":
            torch.mps.synchronize()
        te_logits = to["vuln_logits"].cpu().numpy()
        v_prob = torch.softmax(to["vuln_logits"], dim=1).cpu().numpy()
        a_prob = torch.softmax(to["anomaly_logits"], dim=1)[:, 1].cpu().numpy()
        q_prob = torch.softmax(to["qexp_logits"], dim=1).cpu().numpy()
        p_pred = np.clip(to["priority"].cpu().numpy(), 0.0, 100.0)
        r_pred = np.clip(to["risk"].cpu().numpy(), 0.0, 1.0)
        c_prob = torch.softmax(to["compliance_logits"], dim=1).cpu().numpy()
        mean_attn = to["attention_weights"].mean(dim=0).cpu().numpy().tolist() if "attention_weights" in to else None
    inf_ms_1k = ((time.perf_counter() - ti0) * 1000.0) / (len(Xc_te) / 1000.0)
    v_prob_temp = apply_temperature(te_logits, T_val)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "version": "2.0.0",
            "state_dict": best_state,
            "temperature_T": T_val,
            "config": {
                "crypto_dim": Xc_tr.shape[1],
                "temporal_dim": Xt_tr.shape[1],
                "quantum_dim": Xq_tr.shape[1],
                "num_compliance_classes": num_comp,
                "embed_dim": embed_dim,
                "num_heads": 4,
                "dropout": dropout,
                "use_crypto": use_crypto,
                "use_temporal": use_temporal,
                "use_quantum": use_quantum,
                "use_attention": (fusion_mode == "attention"),
                "fusion_mode": fusion_mode,
            },
            "feature_names": fnames,
        }, save_path)

    metrics, v_pred = _eval_preds_dict(
        variant_name, seed, str(device), train_s, inf_ms_1k,
        sum(p.numel() for p in model.parameters()),
        yv_te, v_prob, v_prob_temp, T_val, ya_te, a_prob, yq_te, q_prob, yp_te, p_pred, yr_te, r_pred, yc_te, c_prob,
        history=history, mean_attn=mean_attn,
    )
    if return_raw_outputs:
        return metrics, v_pred, {
            "model": model,
            "val_logits": val_logits, "val_probs": val_probs,
            "te_logits": te_logits, "te_probs": v_prob, "te_probs_temp": v_prob_temp,
            "p_pred": p_pred, "r_pred": r_pred,
        }
    return metrics, v_pred


def train_shared_encoder_mtl(data: Dict[str, Any], seed: int = 42, epochs: int = 12, batch_size: int = 512) -> Dict[str, Any]:
    torch.manual_seed(seed); np.random.seed(seed)
    device = _get_device()
    X_tr, X_va, X_te = data["X_train"], data["X_val"], data["X_test"]
    yv_tr, yv_va, yv_te = data["targets"]["target_vulnerability_class"]
    ya_tr, ya_va, ya_te = data["targets"]["is_anomaly"]
    yq_tr, yq_va, yq_te = data["targets"]["target_quantum_exposure"]
    yp_tr, yp_va, yp_te = data["targets"]["target_migration_priority"]
    yr_tr, yr_va, yr_te = data["targets"]["risk_score"]
    yc_tr, yc_va, yc_te = data["targets"]["target_compliance_control"]
    num_comp = int(max(yc_tr.max(), yc_va.max(), yc_te.max()) + 1)

    ds = TensorDataset(
        torch.from_numpy(X_tr), torch.from_numpy(yv_tr.astype(np.int64)), torch.from_numpy(ya_tr.astype(np.int64)),
        torch.from_numpy(yq_tr.astype(np.int64)), torch.from_numpy(yp_tr.astype(np.float32)),
        torch.from_numpy(yr_tr.astype(np.float32)), torch.from_numpy(yc_tr.astype(np.int64)),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    vc = np.bincount(yv_tr, minlength=4).astype(np.float32)
    vw = torch.tensor((vc.sum() / (4.0 * np.maximum(vc, 1.0))) ** 0.4, device=device)
    ac = np.bincount(ya_tr, minlength=2).astype(np.float32)
    aw = torch.tensor([1.0, min(6.0, float(ac[0] / max(ac[1], 1.0)) * 0.65)], device=device)

    model = SharedEncoderMTL(X_tr.shape[1], num_compliance_classes=num_comp).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    cev, cea, ces, hub = nn.CrossEntropyLoss(weight=vw), nn.CrossEntropyLoss(weight=aw), nn.CrossEntropyLoss(), nn.SmoothL1Loss(beta=0.05)

    X_va_t = torch.from_numpy(X_va).to(device); yv_va_t = torch.from_numpy(yv_va.astype(np.int64)).to(device)
    best_vl, best_st = float("inf"), None
    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for xb, yv, ya, yq, yp, yr, yc in loader:
            xb = xb.to(device); yv, ya, yq, yc = yv.to(device), ya.to(device), yq.to(device), yc.to(device)
            yp, yr = yp.to(device), yr.to(device)
            opt.zero_grad()
            o = model(xb)
            loss = 1.2 * cev(o["vuln_logits"], yv) + 0.9 * cea(o["anomaly_logits"], ya) + 0.8 * ces(o["qexp_logits"], yq) + 1.0 * hub(o["priority"] / 100.0, yp / 100.0) + 0.9 * nn.functional.mse_loss(o["risk"], yr) + 0.25 * ces(o["compliance_logits"], yc)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = float(cev(model(X_va_t)["vuln_logits"], yv_va_t).item())
        if vl < best_vl:
            best_vl = vl; best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    tr_s = time.perf_counter() - t0
    model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    model.eval()
    with torch.no_grad():
        val_l = model(X_va_t)["vuln_logits"].cpu().numpy()
        T_v = fit_temperature(val_l, yv_va)
        ti0 = time.perf_counter()
        to = model(torch.from_numpy(X_te).to(device))
        if device.type == "mps": torch.mps.synchronize()
        inf_ms = ((time.perf_counter() - ti0) * 1000.0) / (len(X_te) / 1000.0)
        te_l = to["vuln_logits"].cpu().numpy()
        vp = torch.softmax(to["vuln_logits"], dim=1).cpu().numpy()
        ap = torch.softmax(to["anomaly_logits"], dim=1)[:, 1].cpu().numpy()
        qp = torch.softmax(to["qexp_logits"], dim=1).cpu().numpy()
        pp = np.clip(to["priority"].cpu().numpy(), 0.0, 100.0)
        rp = np.clip(to["risk"].cpu().numpy(), 0.0, 1.0)
        cp = torch.softmax(to["compliance_logits"], dim=1).cpu().numpy()
    m, _ = _eval_preds_dict("SharedEncoderMTL", seed, str(device), tr_s, inf_ms, sum(p.numel() for p in model.parameters()),
                            yv_te, vp, apply_temperature(te_l, T_v), T_v, ya_te, ap, yq_te, qp, yp_te, pp, yr_te, rp, yc_te, cp)
    return m


def train_single_task_suite(data: Dict[str, Any], seed: int = 42, epochs: int = 12, batch_size: int = 512) -> Dict[str, Any]:
    """EXP-07: Trains 6 independent SingleTaskNet models under identical data/budget."""
    torch.manual_seed(seed); np.random.seed(seed)
    device = _get_device()
    X_tr, X_va, X_te = data["X_train"], data["X_val"], data["X_test"]
    in_dim = X_tr.shape[1]

    vc = np.bincount(data["targets"]["target_vulnerability_class"][0], minlength=4).astype(np.float32)
    vw = torch.tensor((vc.sum() / (4.0 * np.maximum(vc, 1.0))) ** 0.4, device=device)
    ac = np.bincount(data["targets"]["is_anomaly"][0], minlength=2).astype(np.float32)
    aw = torch.tensor([1.0, min(6.0, float(ac[0] / max(ac[1], 1.0)) * 0.65)], device=device)

    task_specs = [
        ("vuln_4class", "target_vulnerability_class", 4, "cls", nn.CrossEntropyLoss(weight=vw)),
        ("anomaly_bin", "is_anomaly", 2, "cls", nn.CrossEntropyLoss(weight=aw)),
        ("quantum_exposure_4class", "target_quantum_exposure", 4, "cls", nn.CrossEntropyLoss()),
        ("migration_priority_reg", "target_migration_priority", 1, "reg", nn.SmoothL1Loss(beta=0.05)),
        ("risk_score_reg", "risk_score", 1, "sigmoid_reg", nn.MSELoss()),
        ("compliance_diagnostic", "target_compliance_control", 15, "cls", nn.CrossEntropyLoss()),
    ]
    results = {}
    for tname, ykey, out_dim, ttype, crit in task_specs:
        y_tr, y_va, y_te = data["targets"][ykey]
        if tname == "migration_priority_reg":
            y_tr_t = (y_tr / 100.0).astype(np.float32); y_va_t = (y_va / 100.0).astype(np.float32)
        elif ttype == "sigmoid_reg":
            y_tr_t = y_tr.astype(np.float32); y_va_t = y_va.astype(np.float32)
        else:
            y_tr_t = y_tr.astype(np.int64); y_va_t = y_va.astype(np.int64)

        ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr_t))
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
        m = SingleTaskNet(in_dim, out_dim, ttype).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        Xva_t = torch.from_numpy(X_va).to(device); yva_t = torch.from_numpy(y_va_t).to(device)

        best_vl, best_st = float("inf"), None
        t0 = time.perf_counter()
        for _ in range(epochs):
            m.train()
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad(); loss = crit(m(xb), yb); loss.backward(); opt.step()
            sched.step()
            m.eval()
            with torch.no_grad():
                vl = float(crit(m(Xva_t), yva_t).item())
            if vl < best_vl:
                best_vl = vl; best_st = {k: v.cpu().clone() for k, v in m.state_dict().items()}
        tr_s = time.perf_counter() - t0
        m.load_state_dict({k: v.to(device) for k, v in best_st.items()})
        m.eval()
        with torch.no_grad():
            raw = m(torch.from_numpy(X_te).to(device)).cpu().numpy()

        n_params = int(sum(p.numel() for p in m.parameters()))
        if tname == "vuln_4class":
            probs = np.exp(raw - raw.max(axis=1, keepdims=True)); probs /= probs.sum(axis=1, keepdims=True)
            preds = np.argmax(probs, axis=1)
            cm = confusion_matrix(y_te, preds, labels=[0, 1, 2, 3])
            cr, cp, cf1 = _crit_metrics(cm)
            results[tname] = {"params": n_params, "train_time_s": round(tr_s, 2), "accuracy": round(float(accuracy_score(y_te, preds)), 5), "macro_f1": round(float(f1_score(y_te, preds, average="macro")), 5), "ece": round(compute_ece(y_te, probs, 10), 5), "critical_recall": cr, "critical_precision": cp, "critical_f1": cf1}
        elif tname == "anomaly_bin":
            probs = np.exp(raw - raw.max(axis=1, keepdims=True)); probs /= probs.sum(axis=1, keepdims=True)
            preds = (probs[:, 1] >= 0.5).astype(int)
            results[tname] = {"params": n_params, "train_time_s": round(tr_s, 2), "f1": round(float(f1_score(y_te, preds)), 5), "roc_auc": round(float(roc_auc_score(y_te, probs[:, 1])), 5)}
        elif tname == "quantum_exposure_4class":
            preds = np.argmax(raw, axis=1)
            results[tname] = {"params": n_params, "train_time_s": round(tr_s, 2), "accuracy": round(float(accuracy_score(y_te, preds)), 5), "macro_f1": round(float(f1_score(y_te, preds, average="macro")), 5)}
        elif tname == "migration_priority_reg":
            pred_p = np.clip(raw * 100.0, 0.0, 100.0)
            rm = ranking_metrics(y_te, pred_p, [100, 500])
            results[tname] = {"params": n_params, "train_time_s": round(tr_s, 2), "ndcg_at_100": rm["ndcg_at_100"], "ndcg_at_500": rm["ndcg_at_500"], "spearman_rho": rm["spearman_rho"]}
        elif tname == "risk_score_reg":
            pred_r = np.clip(raw, 0.0, 1.0)
            results[tname] = {"params": n_params, "train_time_s": round(tr_s, 2), "r2": round(float(r2_score(y_te, pred_r)), 5), "mae": round(float(mean_absolute_error(y_te, pred_r)), 5), "rmse": round(float(np.sqrt(mean_squared_error(y_te, pred_r))), 5)}
        else:
            preds = np.argmax(raw, axis=1)
            results[tname] = {"params": n_params, "train_time_s": round(tr_s, 2), "accuracy": round(float(accuracy_score(y_te, preds)), 5), "macro_f1": round(float(f1_score(y_te, preds, average="macro")), 5)}
        print(f"  STL {tname:24s}: {results[tname]}")
    results["total_params_all_6"] = sum(v["params"] for k, v in results.items() if isinstance(v, dict) and "params" in v)
    return results


def mcnemar_holm_suite(y_true: np.ndarray, q_pred: np.ndarray, baselines: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Edwards-corrected McNemar test + odds ratio + Holm-Bonferroni correction."""
    raw_rows = []
    for name, b_pred in baselines.items():
        ok_a = (q_pred == y_true)
        ok_b = (b_pred == y_true)
        n10 = int(np.sum(ok_a & ~ok_b))
        n01 = int(np.sum(~ok_a & ok_b))
        denom = n10 + n01
        chi2 = ((abs(n10 - n01) - 1.0) ** 2) / denom if denom > 0 else 0.0
        pval = float(1.0 - stats.chi2.cdf(chi2, df=1)) if denom > 0 else 1.0
        or_val = (n10 + 0.5) / (n01 + 0.5)
        raw_rows.append((name, n10, n01, chi2, pval, or_val))

    # Holm-Bonferroni step-down adjustment
    m = len(raw_rows)
    order = np.argsort([r[4] for r in raw_rows])
    adj = [0.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * raw_rows[idx][4])
        prev = max(prev, val)
        adj[idx] = prev

    out = {}
    for idx, (name, n10, n01, chi2, pval, or_val) in enumerate(raw_rows):
        p_adj = adj[idx]
        out[f"QACIN vs {name}"] = {
            "n10_qacin_only_correct": n10,
            "n01_baseline_only_correct": n01,
            "chi2_edwards": round(float(chi2), 4),
            "p_value_raw": float(pval),
            "p_value_raw_fmt": "< 0.001" if pval < 0.001 else f"{pval:.4f}",
            "p_value_holm": float(p_adj),
            "p_value_holm_fmt": "< 0.001" if p_adj < 0.001 else f"{p_adj:.4f}",
            "significant_holm_0_05": bool(p_adj < 0.05),
            "odds_ratio_n10_over_n01": round(float(or_val), 3),
        }
    return out


def run_robustness_tests(model: QACIN, data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """EXP-11: Evaluates QACIN v2.0 under realistic corruption & shift scenarios."""
    device = _get_device()
    model.eval()
    fnames = data["feature_names"]
    Xc_te, Xt_te, Xq_te = slice_branch_features(data["X_test"], fnames)
    yv_te = data["targets"]["target_vulnerability_class"][2]
    rng = np.random.default_rng(42)

    def eval_arr(label: str, xc: np.ndarray, xt: np.ndarray, xq: np.ndarray) -> Dict[str, Any]:
        with torch.no_grad():
            o = model(torch.from_numpy(xc).to(device), torch.from_numpy(xt).to(device), torch.from_numpy(xq).to(device))
            vp = torch.softmax(o["vuln_logits"], dim=1).cpu().numpy()
        pr = np.argmax(vp, axis=1)
        cm = confusion_matrix(yv_te, pr, labels=[0, 1, 2, 3])
        cr, cp, cf1 = _crit_metrics(cm)
        return {
            "scenario": label,
            "accuracy": round(float(accuracy_score(yv_te, pr)), 5),
            "macro_f1": round(float(f1_score(yv_te, pr, average="macro")), 5),
            "ece": round(compute_ece(yv_te, vp, 10), 5),
            "critical_recall": cr,
            "critical_precision": cp,
            "critical_f1": cf1,
        }

    scenarios = [eval_arr("Clean Test Fold (baseline)", Xc_te, Xt_te, Xq_te)]

    # 1. Random feature missingness (zero-imputed after standardization = mean imputation)
    for rate in (0.10, 0.25):
        mc = (rng.random(Xc_te.shape) < rate)
        mt = (rng.random(Xt_te.shape) < rate)
        mq = (rng.random(Xq_te.shape) < rate)
        scenarios.append(eval_arr(f"Random Missingness ({int(rate*100)}% mean-imputed)",
                                  np.where(mc, 0.0, Xc_te).astype(np.float32),
                                  np.where(mt, 0.0, Xt_te).astype(np.float32),
                                  np.where(mq, 0.0, Xq_te).astype(np.float32)))

    # 2. Structured missingness (entire telemetry branch dropped)
    scenarios.append(eval_arr("Structured Missingness (telemetry branch zeroed)", Xc_te, np.zeros_like(Xt_te), Xq_te))

    # 3. Gaussian telemetry noise
    for sigma in (0.25, 0.75):
        xt_n = (Xt_te + rng.normal(0, sigma, Xt_te.shape)).astype(np.float32)
        scenarios.append(eval_arr(f"Noisy Telemetry (sigma={sigma})", Xc_te, xt_n, Xq_te))

    # 4. Distribution shift (CRQC horizon compressed by -1.0 SD)
    xq_s = Xq_te.copy()
    xq_s[:, 2] -= 1.0
    scenarios.append(eval_arr("Distribution Shift (CRQC horizon -1 SD)", Xc_te, Xt_te, xq_s))

    # 5. Adversarial input perturbation (bounded Linf noise across all features)
    eps = 0.20
    xc_a = (Xc_te + eps * np.sign(rng.normal(0, 1, Xc_te.shape))).astype(np.float32)
    xt_a = (Xt_te + eps * np.sign(rng.normal(0, 1, Xt_te.shape))).astype(np.float32)
    xq_a = (Xq_te + eps * np.sign(rng.normal(0, 1, Xq_te.shape))).astype(np.float32)
    scenarios.append(eval_arr(f"Uniform Sign Perturbation (eps={eps})", xc_a, xt_a, xq_a))

    # 6. Incorrect algorithm metadata (quantum_security_bits_theory flipped negative)
    xc_m = Xc_te.copy(); xc_m[:, 1] *= -1.0
    scenarios.append(eval_arr("Corrupted Metadata (Q-bits sign flipped)", xc_m, Xt_te, Xq_te))

    return scenarios


def main() -> None:
    ART_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    data = prepare_tabular_data(seed=1337)
    yv_te = data["targets"]["target_vulnerability_class"][2]

    # ---------------------------------------------------------------
    # EXP-03 & EXP-08: 5-seed validation for QACIN-Concat & QACIN-Attention
    # ---------------------------------------------------------------
    print("\n[QACIN v2.0] Running 5-seed validation: QACIN-Concat (no dead LSTM)...")
    concat_runs = []
    best_concat_pack = None
    for idx, s in enumerate(SEEDS_5):
        save_p = (ART_DIR / "qacin_full.pt") if idx == 0 else None
        out = train_one_qacin(
            "QACIN-Concat", data, seed=s, epochs=12, fusion_mode="concat",
            save_path=save_p, return_raw_outputs=(idx == 0),
        )
        if idx == 0:
            m, vpred_concat, best_concat_pack = out
        else:
            m, _ = out
        concat_runs.append(m)
        ha = m["head_a_vulnerability"]
        print(f"  Concat seed={s:4d} params={m['num_params']:,} | Acc={ha['accuracy']:.5f} MF1={ha['macro_f1']:.5f} AUC={ha['roc_auc_ovr_macro']:.5f} ECE={ha['ece']:.5f} (T={ha['temp_scaled_ece']:.5f}) CritR={ha['critical_recall']:.4f} CritP={ha['critical_precision']:.4f} CritF1={ha['critical_f1']:.4f} NDCG@100={m['head_d_migration_priority']['ndcg_at_100']:.5f} R2={m['head_e_risk_regression']['r2']:.5f}")

    # Copy best checkpoint to models/qacin_full.pt for Streamlit inference
    import shutil
    shutil.copy2(ART_DIR / "qacin_full.pt", MODELS_DIR / "qacin_full.pt")

    print("\n[QACIN v2.0] Running 5-seed validation: QACIN-Attention (no dead LSTM)...")
    attn_runs = []
    for s in SEEDS_5:
        m, _ = train_one_qacin("QACIN-Attention", data, seed=s, epochs=12, fusion_mode="attention")
        attn_runs.append(m)
        ha = m["head_a_vulnerability"]
        print(f"  Attn   seed={s:4d} params={m['num_params']:,} | Acc={ha['accuracy']:.5f} MF1={ha['macro_f1']:.5f} AUC={ha['roc_auc_ovr_macro']:.5f} ECE={ha['ece']:.5f} CritF1={ha['critical_f1']:.4f} NDCG@100={m['head_d_migration_priority']['ndcg_at_100']:.5f} R2={m['head_e_risk_regression']['r2']:.5f}")

    def summarize_5seed(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "seeds": SEEDS_5,
            "num_params": runs[0]["num_params"],
            "vuln_accuracy": _mean_std_ci([r["head_a_vulnerability"]["accuracy"] for r in runs]),
            "vuln_macro_f1": _mean_std_ci([r["head_a_vulnerability"]["macro_f1"] for r in runs]),
            "vuln_weighted_f1": _mean_std_ci([r["head_a_vulnerability"]["weighted_f1"] for r in runs]),
            "vuln_roc_auc": _mean_std_ci([r["head_a_vulnerability"]["roc_auc_ovr_macro"] for r in runs]),
            "vuln_ece_raw": _mean_std_ci([r["head_a_vulnerability"]["ece"] for r in runs]),
            "vuln_ece_temp": _mean_std_ci([r["head_a_vulnerability"]["temp_scaled_ece"] for r in runs]),
            "vuln_brier": _mean_std_ci([r["head_a_vulnerability"]["brier_score"] for r in runs]),
            "critical_recall": _mean_std_ci([r["head_a_vulnerability"]["critical_recall"] for r in runs]),
            "critical_precision": _mean_std_ci([r["head_a_vulnerability"]["critical_precision"] for r in runs]),
            "critical_f1": _mean_std_ci([r["head_a_vulnerability"]["critical_f1"] for r in runs]),
            "anomaly_f1": _mean_std_ci([r["head_b_anomaly"]["f1"] for r in runs]),
            "ndcg_at_100": _mean_std_ci([r["head_d_migration_priority"]["ndcg_at_100"] for r in runs]),
            "risk_r2": _mean_std_ci([r["head_e_risk_regression"]["r2"] for r in runs]),
            "latency_ms_per_1k": _mean_std_ci([r["inference_latency_ms_per_1k"] for r in runs]),
        }

    # ---------------------------------------------------------------
    # EXP-08: Architecture & Branch Ablations (EQUAL 12 epochs, seed=42)
    # ---------------------------------------------------------------
    print("\n[QACIN v2.0] Running equal-budget (12-epoch) architecture & branch ablations...")
    arch_variants = [
        {k: v for k, v in concat_runs[0].items() if k != "training_history"},
        {k: v for k, v in attn_runs[0].items() if k != "training_history"},
    ]
    for name, kw in [
        ("QACIN-Gated", dict(fusion_mode="gated")),
        ("QACIN-Residual", dict(fusion_mode="residual")),
        ("QACIN-Lightweight (d=48)", dict(fusion_mode="concat", embed_dim=48)),
        ("QACIN-Concat (Uncertainty MTL)", dict(fusion_mode="concat", use_uncertainty_mtl=True)),
        ("w/o Crypto Encoder", dict(fusion_mode="concat", use_crypto=False)),
        ("w/o Temporal Encoder", dict(fusion_mode="concat", use_temporal=False)),
        ("w/o Quantum Encoder", dict(fusion_mode="concat", use_quantum=False)),
    ]:
        m, _ = train_one_qacin(name, data, seed=42, epochs=12, **kw)
        arch_variants.append({k: v for k, v in m.items() if k != "training_history"})
        ha = m["head_a_vulnerability"]
        print(f"  {name:32s} params={m['num_params']:6d} | Acc={ha['accuracy']:.5f} MF1={ha['macro_f1']:.5f} ECE={ha['ece']:.5f} NDCG@100={m['head_d_migration_priority']['ndcg_at_100']:.5f} R2={m['head_e_risk_regression']['r2']:.5f} lat={m['inference_latency_ms_per_1k']:.3f}ms")

    # SharedEncoderMTL
    shared_m = train_shared_encoder_mtl(data, seed=42, epochs=12)
    arch_variants.append(shared_m)
    print(f"  {'SharedEncoderMTL':32s} params={shared_m['num_params']:6d} | Acc={shared_m['head_a_vulnerability']['accuracy']:.5f} MF1={shared_m['head_a_vulnerability']['macro_f1']:.5f} NDCG@100={shared_m['head_d_migration_priority']['ndcg_at_100']:.5f} R2={shared_m['head_e_risk_regression']['r2']:.5f}")

    # ---------------------------------------------------------------
    # EXP-07: Single-Task vs Multi-Task Ablation
    # ---------------------------------------------------------------
    print("\n[QACIN v2.0] Running 6 independent Single-Task Network baselines (EXP-07)...")
    stl_results = train_single_task_suite(data, seed=42, epochs=12)

    # ---------------------------------------------------------------
    # EXP-04: Critical-Class Optimization Study
    # ---------------------------------------------------------------
    print("\n[QACIN v2.0] Running Critical-class loss & threshold optimization (EXP-04)...")
    crit_study = []
    for lmode in ["none", "dampened_0.4", "balanced", "focal_g2", "logit_adj"]:
        m, _ = train_one_qacin(f"QACIN-Concat [{lmode}]", data, seed=42, epochs=12, fusion_mode="concat", vuln_loss_mode=lmode)
        ha = m["head_a_vulnerability"]
        crit_study.append({
            "loss_mode": lmode,
            "accuracy": ha["accuracy"],
            "macro_f1": ha["macro_f1"],
            "ece": ha["ece"],
            "temp_scaled_ece": ha["temp_scaled_ece"],
            "critical_recall": ha["critical_recall"],
            "critical_precision": ha["critical_precision"],
            "critical_f1": ha["critical_f1"],
        })
        print(f"  Loss={lmode:14s}: Acc={ha['accuracy']:.5f} MF1={ha['macro_f1']:.5f} CritR={ha['critical_recall']:.4f} CritP={ha['critical_precision']:.4f} CritF1={ha['critical_f1']:.4f}")

    # Validation-tuned Critical threshold on best QACIN-Concat probabilities
    val_probs = best_concat_pack["val_probs"]
    te_probs = best_concat_pack["te_probs"]
    yv_va = data["targets"]["target_vulnerability_class"][1]
    best_thr, best_cf1_val = 0.5, -1.0
    for thr in np.linspace(0.20, 0.70, 51):
        pred_va = np.argmax(val_probs, axis=1).copy()
        pred_va = np.where(val_probs[:, 3] >= thr, 3, np.argmax(val_probs[:, :3], axis=1))
        cf1_v = f1_score((yv_va == 3).astype(int), (pred_va == 3).astype(int), zero_division=0)
        if cf1_v > best_cf1_val:
            best_cf1_val = cf1_v; best_thr = float(thr)
    pred_te_thr = np.where(te_probs[:, 3] >= best_thr, 3, np.argmax(te_probs[:, :3], axis=1))
    cm_thr = confusion_matrix(yv_te, pred_te_thr, labels=[0, 1, 2, 3])
    cr_t, cp_t, cf1_t = _crit_metrics(cm_thr)
    crit_study.append({
        "loss_mode": f"dampened_0.4 + val_thr={best_thr:.2f}",
        "accuracy": round(float(accuracy_score(yv_te, pred_te_thr)), 5),
        "macro_f1": round(float(f1_score(yv_te, pred_te_thr, average="macro")), 5),
        "ece": concat_runs[0]["head_a_vulnerability"]["ece"],
        "temp_scaled_ece": concat_runs[0]["head_a_vulnerability"]["temp_scaled_ece"],
        "critical_recall": cr_t,
        "critical_precision": cp_t,
        "critical_f1": cf1_t,
    })
    print(f"  Val-tuned Critical thr={best_thr:.2f}: Acc={accuracy_score(yv_te, pred_te_thr):.5f} MF1={f1_score(yv_te, pred_te_thr, average='macro'):.5f} CritR={cr_t:.4f} CritP={cp_t:.4f} CritF1={cf1_t:.4f}")

    # ---------------------------------------------------------------
    # EXP-11: Robustness Suite on QACIN-Concat
    # ---------------------------------------------------------------
    print("\n[QACIN v2.0] Running robustness experiments (EXP-11)...")
    robustness = run_robustness_tests(best_concat_pack["model"], data)
    for r in robustness:
        print(f"  {r['scenario']:48s}: Acc={r['accuracy']:.5f} MF1={r['macro_f1']:.5f} ECE={r['ece']:.5f} CritF1={r['critical_f1']:.4f}")

    # Save QACIN raw logits/probs for calibration script
    np.savez_compressed(
        ART_DIR / "qacin_v2_outputs.npz",
        val_logits=best_concat_pack["val_logits"],
        val_probs=best_concat_pack["val_probs"],
        te_logits=best_concat_pack["te_logits"],
        te_probs=best_concat_pack["te_probs"],
        te_probs_temp=best_concat_pack["te_probs_temp"],
        p_pred_concat=best_concat_pack["p_pred"],
        r_pred_concat=best_concat_pack["r_pred"],
        p_pred_attn_seed42=np.zeros(1),  # placeholder overwritten below if needed
    )

    # ---------------------------------------------------------------
    # Paired McNemar + Holm-Bonferroni Statistical Tests
    # ---------------------------------------------------------------
    stat_tests = {}
    pred_path = RES_DIR / "baseline_vuln_predictions.json"
    if pred_path.exists():
        bp = json.loads(pred_path.read_text(encoding="utf-8"))
        yt = np.array(bp["y_true"])
        cmp_models = {}
        for k in ["Logistic Regression (Dampened)", "Random Forest (Dampened)", "XGBoost", "XGBoost (Dampened, Tuned)", "LightGBM (Dampened, Tuned)", "CatBoost (Dampened)", "MLP"]:
            if k in bp:
                cmp_models[k] = np.array(bp[k])
        stat_tests = mcnemar_holm_suite(yt, vpred_concat, cmp_models)

    out = {
        "version": "2.0.0",
        "architecture_note": "Unused nn.LSTM removed from tabular Branch 2 (0 dead parameters). Recommended v2.0 model: QACIN-Concat (fewer parameters, stronger ranking, lower latency than Attention).",
        "recommended_model": "QACIN-Concat",
        "full_qacin_seed42": concat_runs[0],
        "multi_seed_summary_concat": summarize_5seed(concat_runs),
        "multi_seed_summary_attention": summarize_5seed(attn_runs),
        # Backward-compatible key pointing to recommended 5-seed summary
        "multi_seed_summary": {
            "seeds": SEEDS_5,
            "vuln_accuracy_mean": summarize_5seed(concat_runs)["vuln_accuracy"]["mean"],
            "vuln_accuracy_std": summarize_5seed(concat_runs)["vuln_accuracy"]["std"],
            "vuln_macro_f1_mean": summarize_5seed(concat_runs)["vuln_macro_f1"]["mean"],
            "vuln_macro_f1_std": summarize_5seed(concat_runs)["vuln_macro_f1"]["std"],
            "anomaly_f1_mean": summarize_5seed(concat_runs)["anomaly_f1"]["mean"],
            "anomaly_f1_std": summarize_5seed(concat_runs)["anomaly_f1"]["std"],
        },
        "multi_seed_runs": [{k: v for k, v in r.items() if k != "training_history"} for r in concat_runs],
        "multi_seed_runs_attention": [{k: v for k, v in r.items() if k != "training_history"} for r in attn_runs],
        "ablation_study": arch_variants,
        "single_task_vs_multitask": stl_results,
        "critical_class_optimization": crit_study,
        "robustness_evaluation": robustness,
        "paired_mcnemar_tests": stat_tests,
    }
    out_path = RES_DIR / "qacin_evaluation.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[QACIN v2.0] Complete. Saved all results to {out_path}")


if __name__ == "__main__":
    main()
