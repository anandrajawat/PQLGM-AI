"""End-to-End Automated Test Suite for PQLGM-AI."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.app.main import app
from blockchain_engine.pqc_chain import PQCPolicyEngine
from cryptographic_engine.analyzer import CryptoAlgorithmAnalyzer
from governance_engine.framework import GovernanceAssessmentEngine
from legal_intelligence.rag_engine import LegalRAGEngine
from pqc_engine.pqc_manager import PQCManager
from qacin_architecture.model import QACIN
from quantum_threat_engine.threat_model import QuantumThreatInput, QuantumThreatModel

client = TestClient(app)


def test_openssl_benchmark_artifact_valid():
    p = ROOT / "benchmarking" / "results" / "openssl_raw_benchmarks.json"
    assert p.exists(), "OpenSSL benchmark JSON missing"
    data = json.loads(p.read_text(encoding="utf-8"))
    assert len(data["results"]) >= 30
    assert all(r["verified"] is True for r in data["results"])
    algs = {r["algorithm"] for r in data["results"]}
    for req in ["RSA-2048", "ECDSA-secp256k1", "Ed25519", "ML-KEM-768", "ML-DSA-65", "SLH-DSA-SHA2-128f"]:
        assert req in algs


def test_pqctid_dataset_integrity():
    pq = ROOT / "datasets" / "integrated_pqctid.parquet"
    assert pq.exists()
    df = pd.read_parquet(pq)
    assert len(df) == 250000
    assert int(df["record_id"].duplicated().sum()) == 0
    assert int(df.isna().sum().sum()) == 0
    assert int(df["observed_quantum_attack"].sum()) == 0
    assert df["provenance"].notna().all()


def test_pqc_sign_verify_and_tamper_rejection():
    mgr = PQCManager()
    res = mgr.sign_and_verify_ephemeral("ML-DSA-65", b"test-payload")
    assert res["verified"] is True
    assert res["signature_bytes"] == 3309
    hyb = mgr.hybrid_sign_and_verify("Ed25519", "ML-DSA-65", b"hybrid-msg")
    assert hyb["verified"] is True
    assert hyb["combined_signature_bytes"] == 64 + 3309
    kem = mgr.hybrid_kem_aead_roundtrip(b"confidential-data")
    assert kem["verified"] is True

    # Negative tamper test
    import importlib
    m65 = importlib.import_module("pqcrypto.sign.ml_dsa_65")
    from pqcrypto import InvalidSignatureError
    pk, sk = m65.keygen()
    sig = m65.sign(sk, b"good")
    with pytest.raises(InvalidSignatureError):
        m65.verify(pk, b"bad!", sig)


def test_quantum_threat_model_mosca():
    tm = QuantumThreatModel()
    r = tm.evaluate(QuantumThreatInput("RSA-2048", 12, 4, 12, True, True, "not_started"))
    assert r["observed_quantum_attack"] is False
    assert r["mosca_theorem"]["exceeds_horizon_under_assumption"] is True
    assert r["theoretical_exposure_class"] in ("High", "Critical")

    rp = tm.evaluate(QuantumThreatInput("ML-KEM-768", 12, 4, 12, True, True, "completed"))
    assert rp["theoretical_exposure_class"] == "Minimal"


def test_qacin_forward_and_ablation_switches():
    for flags in [
        dict(use_crypto=True, use_temporal=True, use_quantum=True, use_attention=True),
        dict(use_crypto=False, use_temporal=True, use_quantum=True, use_attention=True),
        dict(use_crypto=True, use_temporal=False, use_quantum=True, use_attention=True),
        dict(use_crypto=True, use_temporal=True, use_quantum=False, use_attention=True),
        dict(use_crypto=True, use_temporal=True, use_quantum=True, use_attention=False),
    ]:
        m = QACIN(crypto_dim=12, temporal_dim=5, quantum_dim=8, num_compliance_classes=15, **flags)
        out = m(torch.randn(4, 12), torch.randn(4, 5), torch.randn(4, 8), return_attention=flags["use_attention"])
        assert out["vuln_logits"].shape == (4, 4)
        assert out["anomaly_logits"].shape == (4, 2)
        assert out["qexp_logits"].shape == (4, 4)
        assert out["priority"].shape == (4,)
        assert out["risk"].shape == (4,)
        assert out["compliance_logits"].shape == (4, 15)


def test_blockchain_policy_epochs():
    p_hyb = PQCPolicyEngine("hybrid_transition")
    assert p_hyb.check_tx_allowed("T1", "RSA-2048")[0] is False
    assert p_hyb.check_tx_allowed("T2", "ML-DSA-65")[0] is True
    p_pqc = PQCPolicyEngine("pqc_only")
    assert p_pqc.check_tx_allowed("T3", "ECDSA-secp256k1")[0] is False
    assert p_pqc.check_tx_allowed("T4", "Hybrid-Ed25519-MLDSA65")[0] is True


def test_legal_rag_and_governance():
    rag = LegalRAGEngine()
    exp = rag.evaluate_retrieval_accuracy()
    assert exp["recall_at_3"] >= 0.9

    gov = GovernanceAssessmentEngine()
    rep = gov.assess_system({"algorithm": "RSA-2048", "signature_algorithm": "ECDSA-secp256k1"})
    assert 0 <= rep["overall_governance_score"] <= 100
    assert len(rep["integrity_commitment_sha3_256"]) == 64


def test_api_endpoints():
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/overview").status_code == 200
    assert client.get("/api/crypto/analyze?algorithm=ML-KEM-768").status_code == 200
    assert client.get("/api/quantum/portfolio").status_code == 200
    assert client.get("/api/blockchain/benchmarks").status_code == 200
    assert client.get("/api/legal/provisions").status_code == 200
    assert client.get("/api/dataset/manifest").status_code == 200
    assert client.get("/api/dataset/preview?table=classical_crypto.csv&limit=5").status_code == 200
    r_pdf = client.get("/api/reports/executive.pdf")
    assert r_pdf.status_code == 200 and r_pdf.content[:4] == b"%PDF"
    r_csv = client.get("/api/reports/benchmarks.csv")
    assert r_csv.status_code == 200


def test_streamlit_pages_syntax_and_no_frontend():
    import py_compile
    assert not (ROOT / "frontend").exists(), "React frontend/ must be removed"
    assert (ROOT / "app.py").exists()
    assert (ROOT / ".streamlit" / "config.toml").exists()
    py_compile.compile(str(ROOT / "app.py"), doraise=True)
    pages = sorted((ROOT / "pages").glob("*.py"))
    assert len(pages) == 14, f"Expected 14 Streamlit pages, found {len(pages)}"
    for p in pages:
        py_compile.compile(str(p), doraise=True)


def test_core_data_loader_pagination_and_manifests():
    from core.data_loader import get_table_stats, query_table_page
    stats = get_table_stats("integrated_pqctid.parquet")
    assert stats["exists"] is True and stats["rows"] >= 500
    df_p, total, _ = query_table_page("integrated_pqctid.parquet", offset=0, limit=25)
    assert len(df_p) == 25 and total == stats["rows"]

    # Sample dataset present
    assert (ROOT / "datasets" / "sample" / "integrated_pqctid.parquet").exists()
    # Model manifests present
    manifests = list((ROOT / "models" / "manifests").glob("*.json"))
    assert len(manifests) >= 4
    # Visualizations present
    pngs = list((ROOT / "visualizations").glob("*.png"))
    assert len(pngs) == 12


def test_pdf_report_and_live_shap_inference():
    from explainable_ai.shap_explainer import LiveSHAPExplainer
    from reports.pdf_generator import build_executive_pdf
    pdf = build_executive_pdf()
    assert pdf[:4] == b"%PDF" and len(pdf) > 2000

    expl = LiveSHAPExplainer()
    out = expl.explain_instance({"algorithm_family": "RSA", "domain": "blockchain_events", "data_lifetime_years": 15})
    assert out["predicted_class"] in ("Low", "Medium", "High", "Critical")
    assert len(out["important_contributing_features"]) > 0


def test_pretrained_models_in_models_dir_and_no_live_training():
    from core.model_loader import PretrainedModelHub
    # Verify no subprocess training calls inside Streamlit pages
    for pg in sorted((ROOT / "pages").glob("*.py")):
        src = pg.read_text(encoding="utf-8")
        assert "subprocess.run" not in src, f"Live training subprocess found in {pg.name}"
        assert "train_qacin.py" not in src or "CLI" in src

    hub = PretrainedModelHub()
    avail = hub.available_models()
    assert "QACIN (Multi-Task, PyTorch)" in avail
    assert "XGBoost" in avail
    assert "LightGBM" in avail
    assert "Logistic Regression" in avail

    sample = {
        "algorithm_family": "RSA",
        "domain": "blockchain_events",
        "migration_status": "not_started",
        "classical_security_bits": 112,
        "quantum_security_bits_theory": 0,
        "data_lifetime_years": 15,
        "migration_time_years": 4,
        "crqc_horizon_years": 12,
    }
    q_res = hub.predict("QACIN (Multi-Task, PyTorch)", sample)
    assert q_res["artifact_path"] == "models/qacin_full.pt"
    assert q_res["predicted_class"] in ("Low", "Medium", "High", "Critical")
    assert "multi_task_outputs" in q_res

    x_res = hub.predict("XGBoost", sample)
    assert x_res["artifact_path"] == "models/xgboost_vuln.joblib"
    assert x_res["predicted_class"] in ("Low", "Medium", "High", "Critical")

