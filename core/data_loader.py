"""Memory-efficient data loader with full-dataset & sample-dataset fallback.

Uses PyArrow parquet scanning (and optional DuckDB when installed) to support
efficient pagination, filtering, and quality checks on 250K-record PQCTID datasets
without loading unnecessary copies into browser memory.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd
import pyarrow.parquet as pq
import streamlit as st

from core.config import BENCH_DIR, DATA_DIR, EVAL_DIR, SAMPLE_DATA_DIR, SHAP_DIR


def resolve_table_path(table_name: str) -> Tuple[Path | None, bool]:
    """Returns (path, is_sample)."""
    full_p = DATA_DIR / table_name
    if full_p.exists():
        return full_p, False
    sample_p = SAMPLE_DATA_DIR / table_name
    if sample_p.exists():
        return sample_p, True
    return None, True


@st.cache_data(show_spinner=False)
def load_json_artifact(path_str: str) -> Dict[str, Any]:
    p = Path(path_str)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_benchmarks_df() -> pd.DataFrame:
    p = BENCH_DIR / "openssl_benchmarks_summary.csv"
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


def get_table_stats(table_name: str) -> Dict[str, Any]:
    p, is_sample = resolve_table_path(table_name)
    if p is None:
        return {"exists": False, "is_sample": True, "rows": 0, "columns": [], "size_mb": 0.0}
    if p.suffix == ".parquet":
        pf = pq.ParquetFile(p)
        return {
            "exists": True,
            "is_sample": is_sample,
            "path": p.name,
            "rows": int(pf.metadata.num_rows),
            "columns": list(pf.schema_arrow.names),
            "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
        }
    # Fast line count for CSV without loading full table into memory
    with open(p, "rb") as f:
        header = f.readline().decode("utf-8", errors="ignore").strip().split(",")
        row_count = sum(1 for _ in f)
    return {
        "exists": True,
        "is_sample": is_sample,
        "path": p.name,
        "rows": int(row_count),
        "columns": header,
        "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
    }


@st.cache_data(show_spinner=False, max_entries=12)
def query_table_page(
    table_name: str,
    offset: int = 0,
    limit: int = 50,
    search: str = "",
    column_filter: str = "",
    filter_value: str = "",
    scan_cap: int = 50000,
) -> Tuple[pd.DataFrame, int, bool]:
    """Loads only the requested slice/page using PyArrow batching or chunked CSV reads."""
    p, is_sample = resolve_table_path(table_name)
    if p is None:
        return pd.DataFrame(), 0, True

    if p.suffix == ".parquet":
        pf = pq.ParquetFile(p)
        total_rows = int(pf.metadata.num_rows)
        if not search and not (column_filter and filter_value):
            # Zero-bloat row-group slicing
            chunks = []
            seen = 0
            for rg in range(pf.num_row_groups):
                rg_len = pf.metadata.row_group(rg).num_rows
                if seen + rg_len <= offset:
                    seen += rg_len
                    continue
                tbl = pf.read_row_group(rg)
                df_rg = tbl.to_pandas()
                start_in_rg = max(0, offset - seen)
                chunks.append(df_rg.iloc[start_in_rg:])
                seen += rg_len
                if sum(len(c) for c in chunks) >= limit:
                    break
            res = pd.concat(chunks, ignore_index=True).iloc[:limit] if chunks else pd.DataFrame()
            return res, total_rows, is_sample
        df = pd.read_parquet(p)
        if len(df) > scan_cap:
            df = df.iloc[:scan_cap]
    else:
        if not search and not (column_filter and filter_value):
            # Skiprows pagination
            header = pd.read_csv(p, nrows=0).columns.tolist()
            df = pd.read_csv(p, skiprows=range(1, offset + 1), nrows=limit, names=header, header=0)
            stats = get_table_stats(table_name)
            return df, stats["rows"], is_sample
        df = pd.read_csv(p, nrows=scan_cap)

    if column_filter and filter_value and column_filter in df.columns:
        df = df[df[column_filter].astype(str) == filter_value]
    if search:
        s = search.lower()
        mask = df.astype(str).apply(lambda col: col.str.lower().str.contains(s, na=False)).any(axis=1)
        df = df[mask]
    matched = int(len(df))
    return df.iloc[offset : offset + limit], matched, is_sample


@st.cache_data(show_spinner=False)
def sample_for_quality_audit(table_name: str, sample_rows: int = 10000) -> pd.DataFrame:
    p, _ = resolve_table_path(table_name)
    if p is None:
        return pd.DataFrame()
    if p.suffix == ".parquet":
        pf = pq.ParquetFile(p)
        tbl = pf.read_row_group(0)
        return tbl.to_pandas().head(sample_rows)
    return pd.read_csv(p, nrows=sample_rows)


def load_core_artifacts() -> Dict[str, Any]:
    return {
        "manifest": load_json_artifact(str(DATA_DIR / "dataset_manifest.json")),
        "dictionary": load_json_artifact(str(DATA_DIR / "data_dictionary.json")),
        "validation": load_json_artifact(str(EVAL_DIR / "dataset_validation_report.json")),
        "baselines": load_json_artifact(str(EVAL_DIR / "baseline_evaluation.json")),
        "qacin": load_json_artifact(str(EVAL_DIR / "qacin_evaluation.json")),
        "rag_eval": load_json_artifact(str(EVAL_DIR / "legal_rag_evaluation.json")),
        "shap": load_json_artifact(str(SHAP_DIR / "global_shap_summary.json")),
        "openssl_raw": load_json_artifact(str(BENCH_DIR / "openssl_raw_benchmarks.json")),
        "pqcrypto_crossval": load_json_artifact(str(BENCH_DIR / "pqcrypto_crossval.json")),
        "blockchain": load_json_artifact(str(BENCH_DIR / "blockchain_experiment_results.json")),
    }
