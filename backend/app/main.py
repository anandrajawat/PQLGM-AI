"""FastAPI Backend Service for PQLGM-AI Research Platform.

Serves real benchmark data, PQCTID dataset exploration, live cryptographic
analysis & ephemeral PQC sign/verify demos, quantum threat modelling,
ML/QACIN evaluations, SHAP explanations, PQC blockchain benchmarks,
source-grounded Legal RAG, 4-dimension Governance assessments, and PDF/CSV exports.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from cryptographic_engine.analyzer import CryptoAlgorithmAnalyzer
from explainable_ai.shap_explainer import LiveSHAPExplainer
from governance_engine.framework import GovernanceAssessmentEngine
from legal_intelligence.rag_engine import LegalRAGEngine
from pqc_engine.pqc_manager import PQCManager
from quantum_threat_engine.threat_model import QuantumThreatInput, QuantumThreatModel
from reports.pdf_generator import build_executive_pdf

app = FastAPI(
    title="PQLGM-AI Research API",
    description="Post-Quantum Legal Governance of AI-Driven Blockchain Ecosystems",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Shared engine instances
crypto_analyzer = CryptoAlgorithmAnalyzer()
pqc_mgr = PQCManager()
threat_model = QuantumThreatModel()
legal_rag = LegalRAGEngine()
gov_engine = GovernanceAssessmentEngine()
live_shap = LiveSHAPExplainer()

DATA_DIR = ROOT / "datasets"
RES_DIR = ROOT / "evaluation" / "results"
BENCH_DIR = ROOT / "benchmarking" / "results"
SHAP_PATH = ROOT / "explainable_ai" / "artifacts" / "global_shap_summary.json"


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {"available": False, "path": str(path.name)}
    return json.loads(path.read_text(encoding="utf-8"))


# ---------- Request Models ----------
class ThreatRequest(BaseModel):
    algorithm: str = "RSA-2048"
    data_confidentiality_years: float = Field(10.0, ge=0.1, le=50.0)
    migration_time_years: float = Field(3.5, ge=0.1, le=20.0)
    estimated_crqc_horizon_years: float = Field(12.0, ge=1.0, le=50.0)
    is_public_facing: bool = True
    stores_long_term_secrets: bool = True
    migration_status: str = "not_started"


class PredictRequest(BaseModel):
    algorithm_family: str = "RSA"
    domain: str = "classical_crypto"
    migration_status: str = "not_started"
    classical_security_bits: float = 112
    quantum_security_bits_theory: float = 0
    is_pqc: float = 0
    nist_pqc_level: float = 0
    pub_key_bytes: float = 294
    signature_or_ct_bytes: float = 256
    op_latency_us: float = 746
    data_lifetime_years: float = 12
    migration_time_years: float = 3.5
    crqc_horizon_years: float = 12
    key_age_ratio: float = 0.85
    hsm_backed: float = 0
    is_public_facing: float = 1
    sig_failure_rate: float = 0.04
    auth_failure_count: float = 1
    event_frequency_per_min: float = 55
    adversarial_score: float = 0.1
    integrity_drift: float = 0.08


class LegalQueryRequest(BaseModel):
    query: str
    top_k: int = Field(5, ge=1, le=15)
    jurisdiction: Optional[str] = "all"
    risk_level: Optional[str] = "all"


class LiveSignRequest(BaseModel):
    algorithm: str = "ML-DSA-65"
    message: str = "PQLGM-AI verified research payload"


class GovernanceRequest(BaseModel):
    system_name: str = "AI-Driven Blockchain Settlement Platform"
    algorithm: str = "RSA-2048"
    signature_algorithm: str = "ECDSA-secp256k1"
    data_lifetime_years: float = 12.0
    jurisdiction: str = "all"
    migration_status: str = "planning"
    has_crypto_inventory: bool = True
    hsm_backed: bool = False
    crypto_agility_supported: bool = False
    explainability_enabled: bool = True
    human_oversight: bool = True
    model_version_tracking: bool = True
    anomaly_monitoring: bool = True
    model_integrity_signed: bool = False
    smart_contract_audited: bool = False
    tx_auditability: bool = True
    key_compromise_response_plan: bool = False
    dpia_completed: bool = False
    personal_data_offchain: bool = True
    log_retention_180d: bool = True
    incident_sla_6h: bool = False


# ---------- Endpoints ----------
@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "project": "PQLGM-AI",
        "version": "1.0.0",
        "openssl_version": crypto_analyzer.load_benchmarks().get("openssl_version", "unknown"),
        "dataset_ready": (DATA_DIR / "integrated_pqctid.parquet").exists(),
        "models_ready": (RES_DIR / "baseline_evaluation.json").exists(),
        "qacin_ready": (RES_DIR / "qacin_evaluation.json").exists(),
        "blockchain_ready": (BENCH_DIR / "blockchain_experiment_results.json").exists(),
    }


@app.get("/api/overview")
def get_overview() -> Dict[str, Any]:
    manifest = _read_json(DATA_DIR / "dataset_manifest.json")
    bench = crypto_analyzer.load_benchmarks()
    base_eval = _read_json(RES_DIR / "baseline_evaluation.json")
    qacin_eval = _read_json(RES_DIR / "qacin_evaluation.json")
    bc = _read_json(BENCH_DIR / "blockchain_experiment_results.json")
    val_rep = _read_json(RES_DIR / "dataset_validation_report.json")
    rag_eval = _read_json(RES_DIR / "legal_rag_evaluation.json")

    return {
        "project": "PQLGM-AI",
        "title": "Post-Quantum Legal Governance of AI-Driven Blockchain Ecosystems",
        "dataset_manifest": manifest,
        "dataset_validation_status": val_rep.get("status", "UNKNOWN"),
        "openssl_version": bench.get("openssl_version"),
        "total_benchmarks": len(bench.get("results", [])),
        "baseline_summary": [
            {
                "model": m["model"],
                "accuracy": m["accuracy"],
                "macro_f1": m["macro_f1"],
                "roc_auc": m["roc_auc_ovr_macro"],
                "ece": m["ece"],
            }
            for m in base_eval.get("tabular_baselines", {}).get("models", [])
        ],
        "qacin_highlight": qacin_eval.get("multi_seed_summary"),
        "blockchain_count": len(bc.get("algorithm_benchmarks", [])),
        "legal_provisions_count": len(legal_rag.provisions),
        "legal_rag_eval": {k: rag_eval.get(k) for k in ("recall_at_1", "recall_at_3", "mrr")},
        "observed_real_world_quantum_attacks": 0,
    }


@app.get("/api/crypto/algorithms")
def list_algorithms() -> Dict[str, Any]:
    return {
        "metadata": crypto_analyzer.metadata,
        "algorithms": crypto_analyzer.list_algorithms(),
    }


@app.get("/api/crypto/analyze")
def analyze_algorithm(algorithm: str = "RSA-2048", data_lifetime_years: float = 10.0) -> Dict[str, Any]:
    return crypto_analyzer.analyze_algorithm(algorithm, data_lifetime_years)


@app.get("/api/crypto/benchmarks")
def get_benchmarks(category: Optional[str] = None) -> Dict[str, Any]:
    return crypto_analyzer.compare_algorithms([], category=category)


@app.get("/api/crypto/crossval")
def get_crossval() -> Dict[str, Any]:
    return _read_json(BENCH_DIR / "pqcrypto_crossval.json")


@app.post("/api/crypto/live-sign-verify")
def live_sign_verify(req: LiveSignRequest) -> Dict[str, Any]:
    try:
        if req.algorithm == "Hybrid-Ed25519-MLDSA65":
            return pqc_mgr.hybrid_sign_and_verify("Ed25519", "ML-DSA-65", req.message.encode("utf-8"))
        return pqc_mgr.sign_and_verify_ephemeral(req.algorithm, req.message.encode("utf-8"))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/quantum/evaluate")
def evaluate_quantum_threat(req: ThreatRequest) -> Dict[str, Any]:
    try:
        return threat_model.evaluate(QuantumThreatInput(**req.model_dump()))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/quantum/portfolio")
def default_portfolio(crqc_horizon_years: float = 12.0) -> Dict[str, Any]:
    items = [
        QuantumThreatInput("RSA-2048", 15, 4, crqc_horizon_years, True, True, "not_started"),
        QuantumThreatInput("ECDSA-secp256k1", 12, 5, crqc_horizon_years, True, True, "not_started"),
        QuantumThreatInput("Ed25519", 10, 3, crqc_horizon_years, True, True, "planning"),
        QuantumThreatInput("ECDH-P256", 12, 3, crqc_horizon_years, True, True, "planning"),
        QuantumThreatInput("AES-128-GCM", 10, 2, crqc_horizon_years, False, True, "planning"),
        QuantumThreatInput("AES-256-GCM", 20, 1, crqc_horizon_years, False, True, "completed"),
        QuantumThreatInput("X25519MLKEM768", 15, 2, crqc_horizon_years, True, True, "hybrid"),
        QuantumThreatInput("ML-KEM-768", 20, 1, crqc_horizon_years, True, True, "completed"),
        QuantumThreatInput("ML-DSA-65", 20, 1, crqc_horizon_years, True, True, "completed"),
    ]
    return threat_model.evaluate_portfolio(items)


@app.post("/api/ai/predict")
def predict_and_explain(req: PredictRequest) -> Dict[str, Any]:
    return live_shap.explain_instance(req.model_dump())


@app.get("/api/ai/baselines")
def get_baselines() -> Dict[str, Any]:
    return _read_json(RES_DIR / "baseline_evaluation.json")


@app.get("/api/ai/qacin")
def get_qacin() -> Dict[str, Any]:
    return _read_json(RES_DIR / "qacin_evaluation.json")


@app.get("/api/explainability/shap")
def get_global_shap() -> Dict[str, Any]:
    return _read_json(SHAP_PATH)


@app.get("/api/blockchain/benchmarks")
def get_blockchain_benchmarks() -> Dict[str, Any]:
    return _read_json(BENCH_DIR / "blockchain_experiment_results.json")


@app.get("/api/blockchain/contract")
def get_solidity_contract() -> Dict[str, str]:
    p = ROOT / "blockchain_engine" / "contracts" / "PQCGovernanceRegistry.sol"
    return {"filename": p.name, "source": p.read_text(encoding="utf-8") if p.exists() else ""}


@app.post("/api/legal/query")
def query_legal_rag(req: LegalQueryRequest) -> Dict[str, Any]:
    return legal_rag.retrieve(req.query, req.top_k, req.jurisdiction, req.risk_level)


@app.get("/api/legal/provisions")
def list_legal_provisions() -> Dict[str, Any]:
    return {
        "metadata": legal_rag.metadata,
        "provisions": legal_rag.provisions,
        "conflicts": legal_rag.conflicts,
        "evaluation": _read_json(RES_DIR / "legal_rag_evaluation.json"),
    }


@app.post("/api/governance/assess")
def assess_governance(req: GovernanceRequest) -> Dict[str, Any]:
    return gov_engine.assess_system(req.model_dump())


@app.get("/api/dataset/manifest")
def get_dataset_manifest() -> Dict[str, Any]:
    return {
        "manifest": _read_json(DATA_DIR / "dataset_manifest.json"),
        "dictionary": _read_json(DATA_DIR / "data_dictionary.json"),
        "validation": _read_json(RES_DIR / "dataset_validation_report.json"),
    }


@app.get("/api/dataset/preview")
def preview_dataset(
    table: str = "integrated_pqctid.parquet",
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    search: Optional[str] = None,
) -> Dict[str, Any]:
    allowed = {
        "classical_crypto.csv",
        "pqc_benchmarks.csv",
        "quantum_threats.csv",
        "blockchain_events.csv",
        "ai_security_events.csv",
        "legal_compliance.csv",
        "integrated_pqctid.parquet",
    }
    if table not in allowed:
        raise HTTPException(status_code=400, detail=f"Invalid table. Allowed: {sorted(allowed)}")
    p = DATA_DIR / table
    if not p.exists():
        raise HTTPException(status_code=404, detail="Dataset file not found")
    if table.endswith(".parquet"):
        df = pd.read_parquet(p)
    else:
        df = pd.read_csv(p, nrows=max(2000, offset + limit))
    if search:
        s = search.lower()
        mask = df.astype(str).apply(lambda col: col.str.lower().str.contains(s, na=False)).any(axis=1)
        df = df[mask]
    total = int(len(df))
    slice_df = df.iloc[offset:offset + limit].fillna("")
    return {
        "table": table,
        "total_loaded_rows": total,
        "columns": list(slice_df.columns),
        "rows": slice_df.to_dict(orient="records"),
    }


@app.get("/api/experiments/summary")
def get_experiments_summary() -> Dict[str, Any]:
    return {
        "experiments": [
            {"id": "EXP-01", "title": "Classical vs Post-Quantum Cryptographic Performance", "status": "completed", "artifact": "benchmarking/results/openssl_benchmarks_summary.csv"},
            {"id": "EXP-02", "title": "Quantum Vulnerability Classification (Baseline ML Models)", "status": "completed", "artifact": "evaluation/results/baseline_evaluation.json"},
            {"id": "EXP-03", "title": "QACIN Multi-Task vs Conventional ML Architectures", "status": "completed", "artifact": "evaluation/results/qacin_evaluation.json"},
            {"id": "EXP-04", "title": "Cryptographic & Temporal Anomaly Detection (LSTM, Autoencoder, QACIN)", "status": "completed", "artifact": "evaluation/results/baseline_evaluation.json"},
            {"id": "EXP-05", "title": "Quantum Exposure Prediction & Migration Prioritization", "status": "completed", "artifact": "evaluation/results/qacin_evaluation.json"},
            {"id": "EXP-06", "title": "SHAP Explainability & Feature Contribution Analysis", "status": "completed", "artifact": "explainable_ai/artifacts/global_shap_summary.json"},
            {"id": "EXP-07", "title": "Classical vs PQC Blockchain Signature Verification", "status": "completed", "artifact": "benchmarking/results/blockchain_experiment_results.json"},
            {"id": "EXP-08", "title": "Hybrid Cryptographic Migration Overhead", "status": "completed", "artifact": "benchmarking/results/blockchain_experiment_results.json"},
            {"id": "EXP-09", "title": "Legal RAG Compliance Provision Mapping Accuracy", "status": "completed", "artifact": "evaluation/results/legal_rag_evaluation.json"},
            {"id": "EXP-10", "title": "QACIN Branch & Attention Ablation Study (with McNemar Tests)", "status": "completed", "artifact": "evaluation/results/qacin_evaluation.json"},
        ]
    }


@app.get("/api/reports/executive.pdf")
def export_pdf_report() -> Response:
    pdf_bytes = build_executive_pdf()
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="PQLGM-AI_Executive_Research_Report.pdf"'},
    )


@app.get("/api/reports/benchmarks.csv")
def export_benchmarks_csv() -> Response:
    p = BENCH_DIR / "openssl_benchmarks_summary.csv"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Benchmark CSV not found")
    return Response(
        content=p.read_bytes(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="PQLGM-AI_OpenSSL_Benchmarks.csv"'},
    )
