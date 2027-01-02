# PQLGM-AI Streamlit UI/UX Audit (Pre-Redesign)

**Audit Date:** 2026-12-29  
**Scope:** `app.py`, `.streamlit/config.toml`, `core/theme.py`, `pages/01..14*.py`

---

## 1. Current UI Problems Identified
1. **Emoji-based navigation & headers:** Every page uses emoji icons (`📊`, `🔐`, `⚛️`, `🤖`, etc.) instead of a clean enterprise icon system (`:material/...:` Lucide-style vector icons via Streamlit `st.navigation`).
2. **Flat ungrouped sidebar:** Streamlit's automatic `pages/` list displays 14 numbered files (`01 Executive Dashboard`..`14 Research Reports`) as a single flat list without logical enterprise domains (`OVERVIEW`, `CRYPTOGRAPHIC INTELLIGENCE`, `ARTIFICIAL INTELLIGENCE`, `BLOCKCHAIN SECURITY`, `LEGAL GOVERNANCE`, `RESEARCH MANAGEMENT`).
3. **Inconsistent colour palette & surfaces:** Current CSS mixes `#060a14`, `#0c1322`, `#111a2e`, `#22d3ee`, and `#1f2d47`, plus a heavy gradient banner and bright teal/amber ad-hoc accents rather than a disciplined SOC palette (`#0B1120` bg, `#0F172A` sidebar, `#111827` secondary, `#172235` card, `#263449` border, `#38BDF8` primary, `#818CF8` secondary).
4. **No unified top console status bar:** Missing compact global enterprise header displaying live Dataset Status, Pre-Trained Model Status, Platform Version (`v1.0.0`), and Runtime Mode (`Inference-Only`).
5. **No reusable `ui/` component library:** Layout helpers are concentrated in a single small `core/theme.py` file, with inline styling, ad-hoc `st.columns`, ad-hoc Plotly colour arrays, and unstandardized risk/compliance badges scattered across all 14 pages.
6. **Non-text / colour-only status indicators:** Several charts and KPI cards distinguish risk levels primarily by hue without paired text labels/semantic badges (`[LOW]`, `[MODERATE]`, `[HIGH]`, `[CRITICAL]`).
7. **Responsive layout gaps on narrow/mobile screens (`360px–768px`):** Fixed 5-column KPI rows (`st.columns(5)`) and side-by-side Plotly charts can squeeze labels or compress horizontal bars on tablet/mobile without responsive CSS breakpoints (`@media (max-width: 1024px)` and `(max-width: 640px)`).
8. **Duplicated Plotly chart configuration:** Chart font sizes, margins, legend positioning, hover templates, and grid colours vary slightly between pages.
9. **Landing page (`app.py`) duplicates Executive Dashboard concepts:** `app.py` currently renders a separate overview list rather than routing cleanly through `st.navigation()` directly to the Executive Dashboard as the crisp landing experience.

---

## 2. Preserved Technical Components (Zero Changes)
- All pre-trained models in `models/` (`qacin_full.pt`, `xgboost_vuln.joblib`, `lightgbm_vuln.joblib`, `logistic_regression_vuln.joblib`, `random_forest_vuln.joblib`, `lstm_anomaly.pt`, `autoencoder_anomaly.pt`, `tabular_preprocessors.joblib`)
- Zero live training anywhere in Streamlit (inference-only architecture preserved)
- `core/config.py`, `core/data_loader.py`, `core/model_loader.py`, `core/validation.py`
- All domain engines (`cryptographic_engine/`, `pqc_engine/`, `quantum_threat_engine/`, `blockchain_engine/`, `explainable_ai/`, `legal_intelligence/`, `governance_engine/`, `reports/`)
- Real 250K PQCTID dataset + `datasets/sample/` + all 12 PNGs in `visualizations/`

---

## 3. Recommended Redesign Plan
1. Update `.streamlit/config.toml` to the exact enterprise palette (`#0B1120`, `#172235`, `#38BDF8`, `#F8FAFC`).
2. Create modular `ui/` package (`theme.py`, `styles.py`, `layout.py`, `navigation.py`, `cards.py`, `charts.py`, `tables.py`, `status.py`, `components.py`) with reusable enterprise SOC functions and full desktop/tablet/mobile CSS responsiveness.
3. Refactor `app.py` to use Streamlit's native `st.navigation()` grouped into 6 crisp categories with Material icons (zero emojis, zero duplicated sidebar nav!), pointing the default landing page to the redesigned **Executive Dashboard** (`pages/01_Executive_Dashboard.py`).
4. Upgrade all 14 pages (`01`..`14`) to use the unified `ui/` design system, semantic text+colour risk badges, standardized Plotly hover/legend/axis styling, crisp tables, and consistent headers/status/empty/error states.
5. Verify via `pytest`, `AppTest` across every page, and live **Chrome browser inspection** at desktop & mobile viewports.
