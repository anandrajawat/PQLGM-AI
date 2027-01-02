"""End-to-End Automated Test Suite for PQLGM-AI (v2.0)."""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import copy
import hashlib
import importlib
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
from governance_engine.framework import GovernanceAssessmentEngine, verify_report_commitment
from legal_intelligence.rag_engine import LegalRAGEngine
from pqc_engine.pqc_manager import PQCManager, decode_composite_signature, encode_composite_signature
from qacin_architecture.model import QACIN, SharedEncoderMTL, SingleTaskNet
from quantum_threat_engine.threat_model import QuantumThreatInput, QuantumThreatModel

client = TestClient(app)


def test_openssl_benchmark_artifact_valid():
    p = ROOT / "benchmarking" / "results" / "openssl_raw_benchmarks.json"
    assert p.exists()
    data = json.loads(p.read_text(encoding="utf-8"))
    assert len(data["results"]) == 37
    assert len({r["algorithm"] for r in data["results"]}) == 34
    assert all(r["verified"] is True for r in data["results"])
    # Verify X25519/ECDH ephemeral keygen & Eq. 4 totals are present
    for alg in ("ECDH-P256", "X25519"):
        rec = next(r for r in data["results"] if r["algorithm"] == alg)
        assert rec["ephemeral_keygen_mean_us"] > 0
        assert rec["eq4_total_mean_us"] > rec["encap_mean_us"] + rec["decap_mean_us"]
        assert rec["iterations"] >= 100
    for alg in ("ML-KEM-512", "ML-KEM-768", "ML-KEM-1024", "X25519MLKEM768", "SecP256r1MLKEM768"):
        rec = next(r for r in data["results"] if r["algorithm"] == alg)
        assert rec["iterations"] >= 100
        assert "keygen_p99_us" in rec


def test_pqctid_dataset_integrity_and_no_split_overlap():
    from ai_models.data_splits import get_grouped_split
    pq = ROOT / "datasets" / "integrated_pqctid.parquet"
    assert pq.exists()
    df = pd.read_parquet(pq)
    assert len(df) == 250000
    assert int(df["record_id"].duplicated().sum()) == 0
    assert int(df.isna().sum().sum()) == 0
    assert int(df["observed_quantum_attack"].sum()) == 0
    assert bool(df["is_synthetic"].all()) is True
    assert df["provenance"].notna().all()

    tr, va, te = get_grouped_split(df, seed=1337)
    s_tr = set(df.iloc[tr]["system_id"].unique())
    s_va = set(df.iloc[va]["system_id"].unique())
    s_te = set(df.iloc[te]["system_id"].unique())
    assert len(s_tr & s_va) == 0
    assert len(s_tr & s_te) == 0
    assert len(s_va & s_te) == 0
    assert (len(s_tr), len(s_va), len(s_te)) == (4550, 975, 975)


def test_crypto_catalog_scales_and_hybrid_signature():
    an = CryptoAlgorithmAnalyzer()
    assert "Hybrid-Ed25519-MLDSA65" in an.catalog
    h = an.catalog["Hybrid-Ed25519-MLDSA65"]
    assert h["is_pqc"] is True and h["is_hybrid"] is True and h["nist_pqc_level"] == 3
    assert h["security_scale"] == "nist_pqc_category"
    assert h["quantum_security_bits_theory"] is None
    assert an.catalog["AES-256-GCM"]["grover_security_bits"] == 128
    assert an.catalog["AES-128-GCM"]["grover_security_bits"] == 64


def test_pqc_sign_verify_hybrid_kem_and_composite_fail_closed():
    mgr = PQCManager()
    res = mgr.sign_and_verify_ephemeral("ML-DSA-65", b"test-payload")
    assert res["verified"] is True
    assert res["signature_bytes"] == 3309

    # SP 800-227 aligned hybrid KEMs
    for c_alg in ("X25519", "P-256"):
        hk = mgr.hybrid_kem_roundtrip(c_alg, "ML-KEM-768")
        assert hk["verified"] is True
        assert hk["shared_secret_bytes"] == 32
        assert "SP 800-227" in hk["combiner"]

    # Canonical composite signature (fail-closed)
    m65 = importlib.import_module("pqcrypto.sign.ml_dsa_65")
    from cryptography.hazmat.primitives.asymmetric import ed25519
    sk_e = ed25519.Ed25519PrivateKey.generate()
    pk_e = sk_e.public_key().public_bytes_raw()
    pk_p, sk_p = m65.keygen()
    msg = b"composite-test-message"
    dm = b"PQLGM-HYB-SIG-V1|Ed25519|ML-DSA-65|" + hashlib.sha3_256(msg).digest()
    sig_e = sk_e.sign(dm)
    sig_p = m65.sign(sk_p, dm)
    enc = encode_composite_signature("Ed25519", "ML-DSA-65", sig_e, sig_p)
    assert decode_composite_signature(enc)["classical_id"] == "Ed25519"
    assert mgr.verify_composite_signature(pk_e, pk_p, msg, enc) is True
    assert mgr.verify_composite_signature(pk_e, pk_p, b"tampered", enc) is False
    assert mgr.verify_composite_signature(pk_e, pk_p, msg, enc[:-8]) is False
    bad_missing = encode_composite_signature("Ed25519", "ML-DSA-65", sig_e, b"")
    assert mgr.verify_composite_signature(pk_e, pk_p, msg, bad_missing) is False


def test_quantum_threat_model_separated_risks():
    tm = QuantumThreatModel()
    # Confidentiality KEM -> HNDL applies
    r_kem = tm.evaluate(QuantumThreatInput("RSA-2048", 12, 4, 12, True, True, "not_started"))
    assert r_kem["observed_quantum_attack"] is False
    assert r_kem["hndl_applicable"] is True
    assert r_kem["threat_category"] == "confidentiality_hndl"
    assert r_kem["mosca_theorem"]["exceeds_horizon_under_assumption"] is True

    # Digital signature -> forgery risk (NOT HNDL!)
    r_sig = tm.evaluate(QuantumThreatInput("ECDSA-secp256k1", 12, 4, 12, True, True, "not_started", signature_validity_years=12))
    assert r_sig["hndl_applicable"] is False
    assert r_sig["threat_category"] == "signature_forgery_authenticity"
    assert r_sig["signature_horizon_model"] is not None

    # Symmetric Grover -> independent of X, Y, Z!
    r_aes1 = tm.evaluate(QuantumThreatInput("AES-128-GCM", 1, 1, 50))
    r_aes2 = tm.evaluate(QuantumThreatInput("AES-128-GCM", 30, 10, 5))
    assert r_aes1["hndl_applicable"] is False
    assert r_aes1["threat_category"] == "symmetric_hash_grover"
    assert r_aes1["hndl_exposure_index"] == r_aes2["hndl_exposure_index"]


def test_qacin_v2_no_dead_lstm_and_variants():
    m_att = QACIN(crypto_dim=25, temporal_dim=5, quantum_dim=10, num_compliance_classes=15, fusion_mode="attention")
    m_cat = QACIN(crypto_dim=25, temporal_dim=5, quantum_dim=10, num_compliance_classes=15, fusion_mode="concat")
    # Ensure ZERO LSTM parameters exist in tabular QACIN
    assert not any("lstm" in n.lower() for n, _ in m_att.named_parameters())
    assert not any("lstm" in n.lower() for n, _ in m_cat.named_parameters())
    for mode in ("attention", "concat", "gated", "residual"):
        m = QACIN(crypto_dim=12, temporal_dim=5, quantum_dim=8, num_compliance_classes=15, fusion_mode=mode)
        out = m(torch.randn(4, 12), torch.randn(4, 5), torch.randn(4, 8), return_attention=(mode in ("attention", "gated")))
        assert out["vuln_logits"].shape == (4, 4)
        assert out["priority"].shape == (4,)
        assert out["risk"].shape == (4,)
    sm = SharedEncoderMTL(in_dim=40, num_compliance_classes=15)
    assert sm(torch.randn(4, 40))["vuln_logits"].shape == (4, 4)
    st_net = SingleTaskNet(in_dim=40, out_dim=4)
    assert st_net(torch.randn(4, 40)).shape == (4, 4)


def test_blockchain_policy_epochs_and_security():
    sample = [("T1", "RSA-2048"), ("T2", "ECDSA-secp256k1"), ("T3", "Ed25519"), ("T4", "Hybrid-Ed25519-MLDSA65"), ("T5", "ML-DSA-65"), ("T6", "SLH-DSA-SHA2-128f")]
    assert sum(PQCPolicyEngine("legacy_classical", 2027).check_tx_allowed(t, a)[0] for t, a in sample) == 6
    assert sum(PQCPolicyEngine("hybrid_transition", 2027).check_tx_allowed(t, a)[0] for t, a in sample) == 5
    assert sum(PQCPolicyEngine("pqc_only", 2027).check_tx_allowed(t, a)[0] for t, a in sample) == 3

    p = PQCPolicyEngine("pqc_only", 2027)
    assert p.check_tx_allowed("T-R", "ML-DSA-65", nonce="abc")[0] is True
    assert p.check_tx_allowed("T-R", "ML-DSA-65", nonce="abc")[1] == "REJECTED_REPLAY_NONCE"
    assert p.check_tx_allowed("T-U", "UNKNOWN-ALG")[1] == "REJECTED_UNAPPROVED"
    p.revoke_algorithm("ML-DSA-65")
    assert p.check_tx_allowed("T-REV", "ML-DSA-65")[0] is False


def test_legal_rag_expanded_and_governance_caps_and_commitment():
    rag = LegalRAGEngine()
    assert len(rag.provisions) == 17
    exp = rag.evaluate_retrieval_accuracy()
    assert exp["num_queries"] == 36
    assert exp["recall_at_3"] >= 0.90
    assert exp["out_of_scope_flagged_rate"] == 1.0

    # Jurisdiction-filtered tensions (India-only query must NOT return EU-only CONF-01!)
    ind_res = rag.retrieve("India CERT-In 6 hours incident reporting", top_k=3, jurisdiction="India")
    assert all(c["conflict_id"] != "CONF-01" for c in ind_res["regulatory_conflicts_and_uncertainties"])

    gov = GovernanceAssessmentEngine()
    # Hybrid archetype missing DPIA/IR/model-sign MUST be capped at Level 3 even if uncapped >= 85
    hyb_arch = gov.default_archetypes()[2]
    rep = gov.assess_system(hyb_arch, enforce_mandatory_caps=True)
    assert rep["overall_governance_score"] == 84.5
    assert rep["maturity_numeric_level"] <= 3
    assert len(rep["maturity_cap_reasons"]) >= 1
    assert verify_report_commitment(rep) is True

    # Tampering ANY committed field invalidates SHA3-256 commitment
    tampered = copy.deepcopy(rep)
    tampered["canonical_commitment_payload"]["control_answers"]["dpia_completed"] = True
    assert verify_report_commitment(tampered) is False


def test_v2_evaluation_artifacts_present_and_fair():
    be = json.loads((ROOT / "evaluation" / "results" / "baseline_evaluation.json").read_text(encoding="utf-8"))
    for m in be["tabular_baselines"]["models"]:
        assert m["train_rows_used"] == 174924, f"{m['model']} did not use full training fold!"
        # Every ROC curve ends at (1.0, 1.0)
        for lbl, rc in m["roc_curves"].items():
            assert rc["fpr"][-1] == 1.0 and rc["tpr"][-1] == 1.0

    qe = json.loads((ROOT / "evaluation" / "results" / "qacin_evaluation.json").read_text(encoding="utf-8"))
    assert qe["multi_seed_summary_concat"]["num_params"] == 146043
    assert qe["multi_seed_summary_attention"]["num_params"] == 183483
    assert len(qe["multi_seed_runs"]) == 5
    for k, v in qe["paired_mcnemar_tests"].items():
        assert "p_value_holm_fmt" in v
        assert v["p_value_raw_fmt"] != "0.0"

    assert (ROOT / "evaluation" / "results" / "migration_ranking_evaluation.json").exists()
    assert (ROOT / "evaluation" / "results" / "calibration_evaluation.json").exists()
    assert (ROOT / "evaluation" / "results" / "governance_sensitivity.json").exists()
    assert (ROOT / "benchmarking" / "results" / "pqcrypto_crossval.json").exists()
    assert (ROOT / "benchmarking" / "results" / "blockchain_experiment_results.json").exists()


def test_api_endpoints():
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/overview").status_code == 200
    assert client.get("/api/crypto/analyze?algorithm=ML-KEM-768").status_code == 200
    assert client.get("/api/quantum/portfolio").status_code == 200
    assert client.get("/api/blockchain/benchmarks").status_code == 200
    assert client.get("/api/legal/provisions").status_code == 200
    assert client.get("/api/dataset/manifest").status_code == 200
    r_pdf = client.get("/api/reports/executive.pdf")
    assert r_pdf.status_code == 200 and r_pdf.content[:4] == b"%PDF"


def test_streamlit_pages_syntax_and_visualizations():
    import py_compile
    assert not (ROOT / "frontend").exists()
    py_compile.compile(str(ROOT / "app.py"), doraise=True)
    pages = sorted((ROOT / "pages").glob("*.py"))
    assert len(pages) == 14
    for p in pages:
        py_compile.compile(str(p), doraise=True)
    pngs = list((ROOT / "visualizations").glob("*.png"))
    assert len(pngs) >= 13


def test_pretrained_models_and_live_shap():
    from core.model_loader import PretrainedModelHub
    from explainable_ai.shap_explainer import LiveSHAPExplainer
    hub = PretrainedModelHub()
    sample = {
        "algorithm_family": "RSA", "domain": "blockchain_events", "migration_status": "not_started",
        "classical_security_bits": 112, "quantum_security_bits_theory": 0,
        "data_lifetime_years": 15, "migration_time_years": 4, "crqc_horizon_years": 12,
    }
    q_res = hub.predict("QACIN (Multi-Task, PyTorch)", sample)
    assert q_res["predicted_class"] in ("Low", "Medium", "High", "Critical")
    assert "multi_task_outputs" in q_res
    x_res = hub.predict("XGBoost", sample)
    assert x_res["predicted_class"] in ("Low", "Medium", "High", "Critical")
    expl = LiveSHAPExplainer().explain_instance(sample)
    assert len(expl["important_contributing_features"]) > 0
