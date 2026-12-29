"""Global responsive CSS stylesheet for PQLGM-AI (SOC cybersecurity console)."""
from __future__ import annotations

ENTERPRISE_CSS = """
<style>
  /* Base surface & typography */
  html, body, .stApp {
    background-color: #0B1120 !important;
    color: #F8FAFC !important;
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    overflow-x: hidden;
  }

  .main .block-container {
    padding-top: 1.15rem !important;
    padding-bottom: 2.25rem !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
    max-width: 1480px;
  }

  /* Compact top Streamlit header strip */
  header[data-testid="stHeader"] {
    background: rgba(11, 17, 32, 0.90) !important;
    border-bottom: 1px solid #1E293B;
    height: 2.75rem;
  }

  /* Sidebar styling */
  section[data-testid="stSidebar"] {
    background-color: #0F172A !important;
    border-right: 1px solid #263449 !important;
  }
  section[data-testid="stSidebar"] [data-testid="stSidebarNav"] {
    padding-top: 0.4rem;
  }
  section[data-testid="stSidebar"] [data-testid="stNavSectionHeader"] {
    font-size: 0.66rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
    color: #64748B !important;
    margin-top: 0.75rem !important;
    margin-bottom: 0.15rem !important;
  }
  section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"] {
    border-radius: 6px !important;
    margin: 1px 0 !important;
    padding: 0.36rem 0.6rem !important;
    color: #CBD5E1 !important;
    font-size: 0.82rem !important;
    border: 1px solid transparent;
    transition: background-color 120ms ease, border-color 120ms ease;
  }
  section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"]:hover {
    background-color: #172235 !important;
    color: #F8FAFC !important;
  }
  section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"][aria-current="page"] {
    background-color: rgba(56, 189, 248, 0.12) !important;
    border-color: rgba(56, 189, 248, 0.35) !important;
    color: #38BDF8 !important;
    font-weight: 600 !important;
  }

  /* Enterprise Brand Bar (Sidebar top) */
  .pq-brand {
    padding: 0.65rem 0.75rem 0.8rem 0.75rem;
    border-bottom: 1px solid #263449;
    margin-bottom: 0.5rem;
  }
  .pq-brand-mark {
    display: inline-block;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: #38BDF8;
    border: 1px solid rgba(56, 189, 248, 0.45);
    background: rgba(56, 189, 248, 0.10);
    padding: 0.12rem 0.45rem;
    border-radius: 4px;
    margin-bottom: 0.35rem;
  }
  .pq-brand-title {
    font-size: 1.02rem;
    font-weight: 700;
    color: #F8FAFC;
    letter-spacing: -0.01em;
    line-height: 1.2;
  }
  .pq-brand-sub {
    font-size: 0.72rem;
    color: #94A3B8;
    margin-top: 0.15rem;
  }

  /* Global Compact Console Header */
  .pq-topbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    background: #0F172A;
    border: 1px solid #263449;
    border-radius: 8px;
    padding: 0.6rem 1rem;
    margin-bottom: 0.9rem;
  }
  .pq-topbar-left {
    display: flex;
    flex-direction: column;
    gap: 0.1rem;
  }
  .pq-topbar-eyebrow {
    font-size: 0.64rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #38BDF8;
  }
  .pq-topbar-name {
    font-size: 0.88rem;
    font-weight: 600;
    color: #F8FAFC;
  }
  .pq-topbar-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    align-items: center;
  }
  .pq-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    font-size: 0.7rem;
    font-weight: 600;
    color: #CBD5E1;
    background: #172235;
    border: 1px solid #263449;
    border-radius: 4px;
    padding: 0.2rem 0.52rem;
    white-space: nowrap;
  }
  .pq-dot {
    width: 6px;
    height: 6px;
    border-radius: 9999px;
    display: inline-block;
  }

  /* Page Header */
  .pq-page-header {
    padding: 0.1rem 0 0.75rem 0;
    border-bottom: 1px solid #1E293B;
    margin-bottom: 1rem;
  }
  .pq-page-title {
    font-size: 1.38rem;
    font-weight: 700;
    color: #F8FAFC;
    letter-spacing: -0.02em;
    margin: 0;
    line-height: 1.25;
  }
  .pq-page-desc {
    font-size: 0.85rem;
    color: #94A3B8;
    margin: 0.25rem 0 0 0;
    line-height: 1.45;
  }

  /* Section Header */
  .pq-section-hdr {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
    border-bottom: 1px solid #1E293B;
    padding-bottom: 0.35rem;
    margin: 1.05rem 0 0.65rem 0;
  }
  .pq-section-title {
    font-size: 0.82rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #CBD5E1;
  }
  .pq-section-meta {
    font-size: 0.72rem;
    color: #64748B;
  }

  /* KPI Cards */
  .pq-kpi {
    background: #172235;
    border: 1px solid #263449;
    border-top: 2px solid var(--kpi-accent, #38BDF8);
    border-radius: 6px;
    padding: 0.85rem 1rem;
    min-height: 106px;
    margin-bottom: 1.0rem;
    box-sizing: border-box;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }
  /* Guarantee breathing room between KPI card row and alerts/tables below */
  div[data-testid="stAlert"] {
    margin-top: 0.6rem !important;
    margin-bottom: 0.6rem !important;
  }
  div[data-testid="stElementContainer"]:has(.pq-kpi) {
    margin-bottom: 0.35rem !important;
  }
  /* Prevent dataframe header clipping */
  div[data-testid="stDataFrame"] {
    border: 1px solid #263449;
    border-radius: 6px;
    overflow: hidden;
    margin-top: 0.35rem;
  }
  .pq-kpi-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.4rem;
  }
  .pq-kpi-label {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94A3B8;
  }
  .pq-kpi-val {
    font-size: 1.42rem;
    font-weight: 700;
    color: #F8FAFC;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    margin: 0.25rem 0 0.2rem 0;
    line-height: 1.15;
  }
  .pq-kpi-sub {
    font-size: 0.72rem;
    color: #94A3B8;
    line-height: 1.3;
  }

  /* Badges */
  .pq-badge {
    display: inline-flex;
    align-items: center;
    font-size: 0.64rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    padding: 0.14rem 0.46rem;
    border-radius: 4px;
    border: 1px solid;
    white-space: nowrap;
  }

  /* Integrity / Disclosure strip */
  .pq-notice {
    background: #111827;
    border: 1px solid #263449;
    border-left: 3px solid #F59E0B;
    border-radius: 6px;
    padding: 0.58rem 0.85rem;
    font-size: 0.76rem;
    color: #CBD5E1;
    margin-top: 1rem;
    line-height: 1.45;
  }
  .pq-notice strong {
    color: #F59E0B;
    text-transform: uppercase;
    font-size: 0.7rem;
    letter-spacing: 0.05em;
  }

  /* Empty / Error states */
  .pq-state-box {
    background: #111827;
    border: 1px dashed #263449;
    border-radius: 6px;
    padding: 1.1rem;
    text-align: center;
    color: #94A3B8;
    font-size: 0.84rem;
  }

  /* Native Streamlit widget alignment */
  div[data-testid="stMetric"] {
    background: #172235 !important;
    border: 1px solid #263449 !important;
    border-radius: 6px !important;
    padding: 0.65rem 0.85rem !important;
  }
  div[data-testid="stMetricLabel"] {
    color: #94A3B8 !important;
    font-size: 0.72rem !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }
  div[data-testid="stMetricValue"] {
    color: #F8FAFC !important;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace !important;
  }
  div[data-testid="stForm"], div[data-testid="stVerticalBlockBorderWrapper"] > div {
    border-color: #263449 !important;
    background: #111827 !important;
    border-radius: 6px !important;
  }
  div[data-baseweb="tab-list"] {
    border-bottom: 1px solid #263449 !important;
    gap: 0.25rem;
  }
  button[data-baseweb="tab"] {
    color: #94A3B8 !important;
    font-size: 0.8rem !important;
    font-weight: 600 !important;
    padding: 0.45rem 0.85rem !important;
    border-radius: 4px 4px 0 0 !important;
  }
  button[data-baseweb="tab"][aria-selected="true"] {
    color: #38BDF8 !important;
    border-bottom: 2px solid #38BDF8 !important;
    background: rgba(56, 189, 248, 0.06) !important;
  }

  /* Focus accessibility */
  button:focus-visible, input:focus-visible, select:focus-visible, a:focus-visible {
    outline: 2px solid #38BDF8 !important;
    outline-offset: 2px !important;
  }

  /* Buttons */
  div.stButton > button, div.stDownloadButton > button, div.stFormSubmitButton > button {
    border-radius: 6px !important;
    font-weight: 600 !important;
    font-size: 0.82rem !important;
    border: 1px solid #263449 !important;
    min-height: 2.35rem;
  }
  div.stButton > button[kind="primary"],
  div.stDownloadButton > button[kind="primary"],
  div.stFormSubmitButton > button[kind="primary"] {
    background-color: #38BDF8 !important;
    color: #0B1120 !important;
    border-color: #38BDF8 !important;
  }
  div.stButton > button[kind="primary"]:hover,
  div.stDownloadButton > button[kind="primary"]:hover,
  div.stFormSubmitButton > button[kind="primary"]:hover {
    background-color: #7DD3FC !important;
    color: #0B1120 !important;
  }

  /* Responsive breakpoints: Tablet (<= 1024px) & Mobile (<= 768px / 480px) */
  @media (max-width: 1024px) {
    .main .block-container {
      padding-left: 1rem !important;
      padding-right: 1rem !important;
    }
    .pq-kpi-val {
      font-size: 1.24rem;
    }
    [data-testid="stHorizontalBlock"] {
      flex-wrap: wrap !important;
    }
    [data-testid="column"] {
      min-width: calc(50% - 0.5rem) !important;
    }
  }

  @media (max-width: 640px) {
    .main .block-container {
      padding-left: 0.7rem !important;
      padding-right: 0.7rem !important;
      padding-top: 0.7rem !important;
    }
    .pq-topbar {
      padding: 0.55rem 0.75rem;
    }
    .pq-page-title {
      font-size: 1.15rem;
    }
    .pq-kpi {
      min-height: 82px;
      padding: 0.65rem 0.75rem;
    }
    .pq-kpi-val {
      font-size: 1.15rem;
    }
    [data-testid="column"] {
      min-width: 100% !important;
      flex: 1 1 100% !important;
    }
    div.stButton > button, div.stDownloadButton > button, div.stFormSubmitButton > button {
      width: 100% !important;
      min-height: 2.65rem;
    }
    div[data-baseweb="tab-list"] {
      overflow-x: auto;
      flex-wrap: nowrap !important;
    }
  }
</style>
"""
