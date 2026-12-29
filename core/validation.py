"""Validation helpers for user inputs and dataset artifacts."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict

import pandas as pd


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def summarize_dataframe_quality(df: pd.DataFrame) -> Dict[str, Any]:
    if df.empty:
        return {"rows": 0, "columns": 0, "null_cells": 0, "duplicate_rows": 0, "null_by_col": {}}
    null_col = df.isna().sum()
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "null_cells": int(null_col.sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "null_by_col": {k: int(v) for k, v in null_col.items() if v > 0},
    }
