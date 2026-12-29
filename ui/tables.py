"""Standardized data table & download control helpers."""
from __future__ import annotations

import pandas as pd
import streamlit as st


def render_data_table(df: pd.DataFrame, height: int | None = None, hide_index: bool = True) -> None:
    kwargs = {"width": "stretch", "hide_index": hide_index}
    if height is not None:
        kwargs["height"] = height
    st.dataframe(df, **kwargs)


def render_download_controls(label: str, data: bytes, file_name: str, mime: str, primary: bool = False) -> None:
    st.download_button(
        label=label,
        data=data,
        file_name=file_name,
        mime=mime,
        type="primary" if primary else "secondary",
        width="stretch",
    )
