# Trained Model Registry & Manifests

All pre-trained models used by the **inference-only Streamlit dashboard** are saved directly inside `models/`, with SHA-256 metadata manifests in `models/manifests/*.json`.

| Model | File in `models/` | Size | GitHub Policy |
|---|---|---|---|
| `qacin_full` | `models/qacin_full.pt` | ~892 KB | Tracked in Git |
| `xgboost_vuln` | `models/xgboost_vuln.joblib` | ~3.0 MB | Tracked in Git |
| `lightgbm_vuln` | `models/lightgbm_vuln.joblib` | ~3.4 MB | Tracked in Git |
| `logistic_regression_vuln` | `models/logistic_regression_vuln.joblib` | ~1.4 KB | Tracked in Git |
| `lstm_anomaly` | `models/lstm_anomaly.pt` | ~46 KB | Tracked in Git |
| `autoencoder_anomaly` | `models/autoencoder_anomaly.pt` | ~25 KB | Tracked in Git |
| `tabular_preprocessors` | `models/tabular_preprocessors.joblib` | ~3.3 KB | Tracked in Git |
| `random_forest_vuln` | `models/random_forest_vuln.joblib` | ~41 MB | Excluded (`.gitignore`, local only) |

> **No live training runs inside Streamlit.** To retrain offline, run `python3 ai_models/train_baselines.py` or `python3 qacin_architecture/train_qacin.py` from the CLI and copy updated artifacts into `models/` with refreshed manifests.
