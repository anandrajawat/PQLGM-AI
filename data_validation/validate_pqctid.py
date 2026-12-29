"""Strict Scientific Integrity Validator for the PQCTID Dataset."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "datasets"
REPORT_PATH = ROOT / "evaluation" / "results" / "dataset_validation_report.json"

FORBIDDEN_SECRET_PATTERNS = ["BEGIN PRIVATE KEY", "BEGIN RSA PRIVATE KEY", "BEGIN EC PRIVATE KEY", "SECRET_KEY="]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate() -> Dict[str, Any]:
    checks: Dict[str, Any] = {}
    errors = []

    manifest = json.loads((DATA_DIR / "dataset_manifest.json").read_text(encoding="utf-8"))
    expected_counts = {
        "classical_crypto.csv": 50000,
        "pqc_benchmarks.csv": 40000,
        "quantum_threats.csv": 45000,
        "blockchain_events.csv": 45000,
        "ai_security_events.csv": 35000,
        "legal_compliance.csv": 35000,
    }

    total_csv = 0
    for fname, exp in expected_counts.items():
        p = DATA_DIR / fname
        if not p.exists():
            errors.append(f"Missing {fname}")
            continue
        df = pd.read_csv(p)
        total_csv += len(df)
        dups = int(df["record_id"].duplicated().sum())
        nulls = int(df.isna().sum().sum())
        has_prov = "provenance" in df.columns and df["provenance"].notna().all()
        # Sample text check for private keys
        sample_txt = df.head(200).to_csv(index=False)
        secret_hit = any(pat in sample_txt for pat in FORBIDDEN_SECRET_PATTERNS)
        digest_ok = sha256_file(p) == manifest["files"][fname]["sha256"]

        checks[fname] = {
            "rows": len(df),
            "expected_rows": exp,
            "count_ok": len(df) == exp,
            "duplicates": dups,
            "null_cells": nulls,
            "provenance_complete": bool(has_prov),
            "secret_pattern_found": secret_hit,
            "sha256_verified": digest_ok,
        }
        if len(df) != exp:
            errors.append(f"{fname} count mismatch: {len(df)} != {exp}")
        if dups > 0:
            errors.append(f"{fname} has {dups} duplicate record_ids")
        if not has_prov:
            errors.append(f"{fname} missing provenance labels")
        if secret_hit:
            errors.append(f"{fname} contains forbidden secret pattern")
        if not digest_ok:
            errors.append(f"{fname} SHA-256 checksum mismatch")

    pq_path = DATA_DIR / "integrated_pqctid.parquet"
    int_df = pd.read_parquet(pq_path)
    obs_attacks = int(int_df["observed_quantum_attack"].sum())
    vuln_vals = sorted(int_df["target_vulnerability_class"].unique().tolist())
    qexp_vals = sorted(int_df["target_quantum_exposure"].unique().tolist())
    anom_vals = sorted(int_df["is_anomaly"].unique().tolist())
    pq_ok = (
        len(int_df) == 250000
        and int(int_df["record_id"].duplicated().sum()) == 0
        and obs_attacks == 0
        and int(int_df.isna().sum().sum()) == 0
        and vuln_vals == [0, 1, 2, 3]
        and qexp_vals == [0, 1, 2, 3]
        and anom_vals == [0, 1]
    )
    if not pq_ok:
        errors.append("Integrated parquet failed integrity assertions")

    checks["integrated_pqctid.parquet"] = {
        "rows": int(len(int_df)),
        "columns": int(int_df.shape[1]),
        "duplicates": int(int_df["record_id"].duplicated().sum()),
        "null_cells": int(int_df.isna().sum().sum()),
        "observed_quantum_attacks": obs_attacks,
        "vulnerability_classes": vuln_vals,
        "quantum_exposure_classes": qexp_vals,
        "anomaly_classes": anom_vals,
        "unique_system_ids": int(int_df["system_id"].nunique()),
        "sha256_verified": sha256_file(pq_path) == manifest["files"]["integrated_pqctid.parquet"]["sha256"],
        "class_balance": {
            "vulnerability": {str(k): int(v) for k, v in int_df["target_vulnerability_class"].value_counts().sort_index().items()},
            "quantum_exposure": {str(k): int(v) for k, v in int_df["target_quantum_exposure"].value_counts().sort_index().items()},
            "anomaly": {str(k): int(v) for k, v in int_df["is_anomaly"].value_counts().sort_index().items()},
        },
    }

    report = {
        "status": "PASS" if not errors else "FAIL",
        "total_csv_rows": total_csv,
        "errors": errors,
        "checks": checks,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = validate()
    print(json.dumps(rep, indent=2))
    sys.exit(0 if rep["status"] == "PASS" else 1)
