"""Page 12: PQCTID Dataset Explorer (Memory-Efficient Paginated Browser)."""
from __future__ import annotations

import streamlit as st

from core.config import DATASET_TABLES
from core.data_loader import get_table_stats, query_table_page, sample_for_quality_audit
from core.theme import integrity_note, kpi_card, setup_page
from core.validation import summarize_dataframe_quality

setup_page("Dataset Explorer", "Memory-efficient PyArrow/chunked pagination over the 250,000-record PQCTID dataset (auto-falls back to sample mode on cloud).")

table = st.selectbox("Select PQCTID Table", DATASET_TABLES)
stats = get_table_stats(table)

if not stats["exists"]:
    st.error(f"Neither full nor sample file found for `{table}`.")
    st.stop()

if stats["is_sample"]:
    st.warning("Running in **lightweight sample mode** (`datasets/sample/`). Generate full 250K dataset locally via `python3 data_generation/generate_pqctid.py`.")

c1, c2, c3, c4 = st.columns(4)
with c1:
    kpi_card("Rows", f"{stats['rows']:,}", "Sample" if stats["is_sample"] else "Full PQCTID")
with c2:
    kpi_card("Columns", str(len(stats["columns"])), table, "#818cf8")
with c3:
    kpi_card("File Size", f"{stats['size_mb']} MB", "On disk", "#34d399")
with c4:
    kpi_card("Storage Mode", "Sample" if stats["is_sample"] else "Full Local", "Paginated reads", "#fbbf24")

tab_b, tab_q = st.tabs(["Browse & Filter (Paginated)", "Data Quality Audit"])

with tab_b:
    fc1, fc2, fc3 = st.columns([2, 1, 1])
    search = fc1.text_input("Substring Search (first 50K rows scanned when searching)", "")
    page_size = fc2.selectbox("Rows per page", [25, 50, 100, 200], index=1)
    page_num = fc3.number_input("Page #", min_value=1, value=1, step=1)
    offset = int((page_num - 1) * page_size)

    df_page, total_matched, _ = query_table_page(table, offset=offset, limit=int(page_size), search=search)
    st.caption(f"Showing rows **{offset + 1:,}–{offset + len(df_page):,}** of **{total_matched:,}** rows.")
    st.dataframe(df_page, width="stretch", height=430)

    ec1, ec2 = st.columns(2)
    ec1.download_button("Export Current Page (CSV)", df_page.to_csv(index=False).encode("utf-8"), f"{table}_page{page_num}.csv", "text/csv")
    ec2.download_button("Export Current Page (Parquet)", df_page.to_parquet(index=False), f"{table}_page{page_num}.parquet", "application/octet-stream")

with tab_q:
    df_sample = sample_for_quality_audit(table, sample_rows=10000)
    qual = summarize_dataframe_quality(df_sample)
    q1, q2, q3 = st.columns(3)
    q1.metric("Audited Sample Rows", f"{qual['rows']:,}")
    q2.metric("Null Cells", qual["null_cells"])
    q3.metric("Duplicate Rows", qual["duplicate_rows"])
    if qual["null_by_col"]:
        st.json(qual["null_by_col"])
    else:
        st.success("Zero missing values detected in audited sample.")

integrity_note("Every record carries explicit `provenance`, `is_synthetic`, and `source_ref` tags. Zero private keys are stored.")
