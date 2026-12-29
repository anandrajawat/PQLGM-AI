# PQCTID Dataset Directory

- **`datasets/sample/`** (committed to GitHub): Lightweight demonstration sample (250 rows per CSV, 500 rows for `integrated_pqctid.parquet`) used automatically by Streamlit Community Cloud and CI smoke tests.
- **Full 250,000-record dataset (`datasets/*.csv`, `datasets/integrated_pqctid.parquet`, ~96 MB):** Excluded from Git via `.gitignore` because GitHub is not intended for large research datasets.

## Reproduce the Full 250,000-Record Dataset Locally
```bash
python3 data_generation/generate_pqctid.py
python3 data_validation/validate_pqctid.py
```
Verify integrity against `datasets/dataset_manifest.json` (SHA-256 checksums for every file).

## External Hosting
No external download URL is currently configured; generate deterministically from source using `seed=20261229` or configure your own S3 / Zenodo / Hugging Face Dataset mirror via `PQLGM_DATA_DIR`.
