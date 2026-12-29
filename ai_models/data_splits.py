"""Leakage-Free Grouped Train/Validation/Test Splitter for PQCTID.

Ensures that NO `system_id` overlaps across train (70%), validation (15%),
and independent test (15%) sets, preventing entity-level data leakage.
All baselines, QACIN, and ablation studies use this exact deterministic split.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "datasets" / "integrated_pqctid.parquet"
SPLIT_CACHE = ROOT / "ai_models" / "artifacts" / "split_indices.npz"

CRYPTO_NUMERIC_FEATURES = [
    "classical_security_bits",
    "quantum_security_bits_theory",
    "is_pqc",
    "nist_pqc_level",
    "pub_key_bytes",
    "signature_or_ct_bytes",
    "op_latency_us",
    "key_age_ratio",
    "hsm_backed",
]

TEMPORAL_BEHAVIOR_FEATURES = [
    "sig_failure_rate",
    "auth_failure_count",
    "event_frequency_per_min",
    "adversarial_score",
    "integrity_drift",
]

QUANTUM_EXPOSURE_FEATURES = [
    "data_lifetime_years",
    "migration_time_years",
    "crqc_horizon_years",
    "is_public_facing",
    "quantum_security_bits_theory",
    "is_pqc",
]

ALL_NUMERIC_FEATURES = [
    "classical_security_bits",
    "quantum_security_bits_theory",
    "is_pqc",
    "nist_pqc_level",
    "pub_key_bytes",
    "signature_or_ct_bytes",
    "op_latency_us",
    "data_lifetime_years",
    "migration_time_years",
    "crqc_horizon_years",
    "key_age_ratio",
    "hsm_backed",
    "is_public_facing",
    "sig_failure_rate",
    "auth_failure_count",
    "event_frequency_per_min",
    "adversarial_score",
    "integrity_drift",
]

CATEGORICAL_FEATURES = ["domain", "algorithm_family", "migration_status"]


def get_grouped_split(df: pd.DataFrame, seed: int = 1337) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Splits row indices 70/15/15 strictly grouped by `system_id`."""
    unique_sys = np.sort(df["system_id"].unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_sys)
    n_sys = len(unique_sys)
    n_train = int(0.70 * n_sys)
    n_val = int(0.15 * n_sys)

    train_sys = set(unique_sys[:n_train])
    val_sys = set(unique_sys[n_train:n_train + n_val])
    test_sys = set(unique_sys[n_train + n_val:])

    # Verify zero overlap
    assert len(train_sys & val_sys) == 0
    assert len(train_sys & test_sys) == 0
    assert len(val_sys & test_sys) == 0

    sys_col = df["system_id"].values
    train_idx = np.flatnonzero(np.isin(sys_col, list(train_sys)))
    val_idx = np.flatnonzero(np.isin(sys_col, list(val_sys)))
    test_idx = np.flatnonzero(np.isin(sys_col, list(test_sys)))
    return train_idx, val_idx, test_idx


def prepare_tabular_data(seed: int = 1337) -> Dict[str, Any]:
    df = pd.read_parquet(DATA_PATH)
    train_idx, val_idx, test_idx = get_grouped_split(df, seed=seed)

    # Fit encoders/scalers STRICTLY on training fold
    scaler = StandardScaler()
    X_num_tr = scaler.fit_transform(df.iloc[train_idx][ALL_NUMERIC_FEATURES].values.astype(np.float32))
    X_num_va = scaler.transform(df.iloc[val_idx][ALL_NUMERIC_FEATURES].values.astype(np.float32))
    X_num_te = scaler.transform(df.iloc[test_idx][ALL_NUMERIC_FEATURES].values.astype(np.float32))

    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    X_cat_tr = ohe.fit_transform(df.iloc[train_idx][CATEGORICAL_FEATURES])
    X_cat_va = ohe.transform(df.iloc[val_idx][CATEGORICAL_FEATURES])
    X_cat_te = ohe.transform(df.iloc[test_idx][CATEGORICAL_FEATURES])

    feature_names = ALL_NUMERIC_FEATURES + list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))

    X_train = np.hstack([X_num_tr, X_cat_tr]).astype(np.float32)
    X_val = np.hstack([X_num_va, X_cat_va]).astype(np.float32)
    X_test = np.hstack([X_num_te, X_cat_te]).astype(np.float32)

    targets = {}
    for col in [
        "target_vulnerability_class",
        "is_anomaly",
        "target_quantum_exposure",
        "target_migration_priority",
        "target_compliance_control",
        "risk_score",
    ]:
        targets[col] = (
            df.iloc[train_idx][col].values,
            df.iloc[val_idx][col].values,
            df.iloc[test_idx][col].values,
        )

    return {
        "df": df,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "feature_names": feature_names,
        "scaler": scaler,
        "ohe": ohe,
        "targets": targets,
    }


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Computes Expected Calibration Error (ECE) for multiclass predictions."""
    conf = np.max(y_prob, axis=1)
    preds = np.argmax(y_prob, axis=1)
    acc = (preds == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (conf > bins[i]) & (conf <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(np.mean(acc[mask]) - np.mean(conf[mask]))
    return float(ece)
