# PQLGM-AI Complete Project Audit (Pre-Migration)

**Audit Date:** 2026-12-29  
**Target:** Migrate existing React/TypeScript/Vite frontend (`118 MB`) to a Python-first **Streamlit 1.64.0** multi-page research platform (`streamlit run app.py`) and prepare the repository for clean, secret-free GitHub publication and Docker / Streamlit Community Cloud deployment.

---

## 1. Existing Architecture
- **Frontend (to remove):** React 18 + TypeScript + Vite 5 + Tailwind CSS + Plotly.js inside `frontend/` (`118 MB`, dominated by `node_modules/` and `dist/`). Communicates with FastAPI via `/api/*` Vite proxy.
- **Backend API (optional, retained for programmatic access or headless tests):** FastAPI app at `backend/app/main.py` wrapping reusable Python engines. Note: Streamlit will call the Python engines **directly** (no HTTP loopback server required for `streamlit run app.py`).
- **Core Research Engines (PRESERVE 100%):**
  - `cryptographic_engine/`: `openssl_bench.c` + compiled binary `openssl_bench` (OpenSSL 4.1.0, Apple M2) + `analyzer.py`
  - `pqc_engine/`: `pqc_manager.py` (`pqcrypto 1.0.0` PQClean C + `cryptography 50.0.2`)
  - `quantum_threat_engine/`: `threat_model.py` (Shor/Grover/Mosca inequality)
  - `blockchain_engine/`: `pqc_chain.py` + `contracts/PQCGovernanceRegistry.sol`
  - `ai_models/`: `data_splits.py`, `train_baselines.py`, `artifacts/` (`50 MB`, 7 files including `xgboost_vuln.joblib` `3.0 MB`, `random_forest_vuln.joblib` `41 MB`, `lightgbm_vuln.joblib` `3.4 MB`, `lstm_anomaly.pt` `46 KB`, `autoencoder_anomaly.pt` `25 KB`, `logistic_regression_vuln.joblib` `1.4 KB`, `tabular_preprocessors.joblib` `3.3 KB`)
  - `qacin_architecture/`: `model.py`, `train_qacin.py`, `artifacts/qacin_full.pt` (`892 KB`)
  - `explainable_ai/`: `shap_explainer.py`, `artifacts/global_shap_summary.json`
  - `legal_intelligence/`: `rag_engine.py`, `knowledge_base/provisions.json` (15 verified official provisions)
  - `governance_engine/`: `framework.py` (4-dimension governance scoring + SHA3-256 commitment)
  - `data_generation/` & `data_validation/`: `generate_pqctid.py`, `validate_pqctid.py`
  - `datasets/`: Full 250,000-row PQCTID (`96 MB` total across 6 CSVs + `integrated_pqctid.parquet` + `data_dictionary.json` + `dataset_manifest.json`)
  - `benchmarking/results/`, `evaluation/results/`, `experiments/`, `reports/`, `visualizations/` (12 publication-grade PNG graphs, `3.8 MB`), `configs/`, `documentation/`, `tests/`

---

## 2. Files Safely Removable (Phase 2)
- `frontend/` (entire directory, `118 MB`: `node_modules/`, `dist/`, `src/`, `package.json`, `package-lock.json`, `vite.config.ts`, `tsconfig.json`, `tailwind.config.js`, `postcss.config.js`, `index.html`).
  - *Reusability check:* All business logic, API schemas, risk calculations, Plotly data structures, and governance rules already live inside the Python backend/engine modules; `frontend/` contains **zero unique research logic**.
- `docker/Dockerfile.frontend` (obsolete Nginx/Node build).
- Stale `__pycache__/` and `.pytest_cache/` folders (excluded via `.gitignore`).

---

## 3. Files That Must Be Preserved
All Python research engines, `configs/`, `datasets/` (with full CSVs/Parquet excluded from Git via `.gitignore` and a lightweight `datasets/sample/` committed instead), `ai_models/artifacts/`, `qacin_architecture/artifacts/`, `benchmarking/results/`, `evaluation/results/`, `explainable_ai/artifacts/`, `legal_intelligence/knowledge_base/`, `reports/`, `visualizations/` (12 PNGs), `tests/`, `documentation/`, and `experiments/`.

---

## 4. Broken Dependencies & Gaps Identified
- `duckdb` and `polars` are not installed in this Python 3.14 environment; **PyArrow dataset scanning (`pyarrow.parquet` predicate pushdown / batch slicing) + Pandas chunking** will be used as the zero-dependency high-efficiency backend, with optional `duckdb` auto-detection when installed.
- No root-level `app.py`, `pages/` (14 modular Streamlit pages), `core/` utilities, `.streamlit/config.toml`, `.gitignore`, `.env.example`, `LICENSE`, `runtime.txt`, root `Dockerfile`, `docker-compose.yml`, `datasets/sample/`, or `models/manifests/`.
- No Git repository initialized yet (`git init` not yet run).

---

## 5. Migration Strategy
1. Delete `frontend/` and `docker/Dockerfile.frontend`.
2. Add `core/` (`config.py`, `theme.py`, `data_loader.py`, `model_loader.py`, `validation.py`, `logging_config.py`).
3. Create `.streamlit/config.toml` (dark navy/slate theme, headless server config).
4. Create `app.py` (main Streamlit entry point & overview) + 14 modular pages in `pages/01_Executive_Dashboard.py` through `pages/14_Research_Reports.py`, calling the real Python engines directly with `@st.cache_data` and `@st.cache_resource` (never retraining on page refresh!).
5. Generate compact `datasets/sample/` (500 rows/table + sample parquet) and `models/manifests/` JSON manifests; add `datasets/README.md` and `models/README.md`.
6. Update `requirements.txt`, root `Dockerfile`, `docker-compose.yml`, `runtime.txt`, `.gitignore`, `.env.example`, `LICENSE`, and comprehensive `README.md`.
7. Expand `tests/` to cover Streamlit imports, `core/` loaders, pagination, PDF/CSV exports, and every domain engine; run `pytest` and a headless Streamlit smoke test; write `FINAL_MIGRATION_REPORT.md`.

---

## 6. Deployment Limitations
- **Streamlit Community Cloud:** Cannot execute precompiled macOS arm64 C binary (`cryptographic_engine/openssl_bench`) or commit the `96 MB` full PQCTID CSVs / `41 MB` Random Forest checkpoint directly in GitHub. Cloud deployments automatically fall back to the committed `datasets/sample/` + precomputed real OpenSSL 4.1.0 benchmark JSON/CSV + `xgboost_vuln.joblib` (`3.0 MB`) / `qacin_full.pt` (`892 KB`) inference mode (documented honestly in UI & `README.md`).
- **Docker / Local Full Mode:** Supports full 250K PQCTID, native `gcc`/`libssl-dev` OpenSSL compilation, live `pqcrypto` execution, optional Qdrant vector DB, and optional MLflow tracking.
