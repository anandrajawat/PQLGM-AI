"""Environment-aware centralized configuration for PQLGM-AI (zero hardcoded absolute paths)."""
from __future__ import annotations

import os
from pathlib import Path

# Prevent macOS arm64 libomp conflicts when PyTorch, FAISS, XGBoost & LightGBM share a process.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = Path(os.getenv("PQLGM_DATA_DIR", str(ROOT_DIR / "datasets")))
SAMPLE_DATA_DIR = Path(os.getenv("PQLGM_SAMPLE_DATA_DIR", str(DATA_DIR / "sample")))
BENCH_DIR = ROOT_DIR / "benchmarking" / "results"
EVAL_DIR = ROOT_DIR / "evaluation" / "results"
SHAP_DIR = ROOT_DIR / "explainable_ai" / "artifacts"
MODELS_DIR = ROOT_DIR / "models"
QACIN_MODEL_PATH = MODELS_DIR / "qacin_full.pt"
MODEL_MANIFEST_DIR = MODELS_DIR / "manifests"
VIZ_DIR = ROOT_DIR / "visualizations"
CONFIGS_DIR = ROOT_DIR / "configs"
PROVISIONS_PATH = ROOT_DIR / "legal_intelligence" / "knowledge_base" / "provisions.json"
CONTRACT_PATH = ROOT_DIR / "blockchain_engine" / "contracts" / "PQCGovernanceRegistry.sol"

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "")
APP_MODE = os.getenv("PQLGM_APP_MODE", "auto")  # auto | full | lightweight

DATASET_TABLES = [
    "integrated_pqctid.parquet",
    "classical_crypto.csv",
    "pqc_benchmarks.csv",
    "quantum_threats.csv",
    "blockchain_events.csv",
    "ai_security_events.csv",
    "legal_compliance.csv",
]

CLASS_LABELS = ["Low", "Medium", "High", "Critical"]
