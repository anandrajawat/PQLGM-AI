"""Four-Dimension Post-Quantum Legal Governance Framework (PQLGM-AI).

Generates structured, auditable governance assessment reports across:
  A. Cryptographic Governance
  B. AI Governance
  C. Blockchain Governance
  D. Legal Governance
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cryptographic_engine.analyzer import CryptoAlgorithmAnalyzer
from legal_intelligence.rag_engine import LegalRAGEngine


class GovernanceAssessmentEngine:
    def __init__(self) -> None:
        self.crypto = CryptoAlgorithmAnalyzer()
        self.rag = LegalRAGEngine()

    def assess_system(self, config: Dict[str, Any]) -> Dict[str, Any]:
        sys_name = config.get("system_name", "Evaluated AI-Blockchain System")
        alg = config.get("algorithm", "RSA-2048")
        sig_alg = config.get("signature_algorithm", "ECDSA-secp256k1")
        data_years = float(config.get("data_lifetime_years", 10.0))
        jurisdiction = config.get("jurisdiction", "all")

        # Dimension A: Cryptographic Governance
        alg_analysis = self.crypto.analyze_algorithm(alg, data_years)
        sig_analysis = self.crypto.analyze_algorithm(sig_alg, data_years)
        has_inventory = bool(config.get("has_crypto_inventory", True))
        has_hsm = bool(config.get("hsm_backed", False))
        has_agility = bool(config.get("crypto_agility_supported", False))
        pqc_status = config.get("migration_status", "not_started")

        a_score = 20.0
        if alg_analysis.get("found") and alg_analysis["specification"]["quantum_security_bits_theory"] >= 112:
            a_score += 30.0
        elif pqc_status == "hybrid":
            a_score += 18.0
        if sig_analysis.get("found") and sig_analysis["specification"]["quantum_security_bits_theory"] >= 112:
            a_score += 20.0
        if has_inventory:
            a_score += 10.0
        if has_hsm:
            a_score += 10.0
        if has_agility:
            a_score += 10.0

        # Dimension B: AI Governance
        has_shap = bool(config.get("explainability_enabled", True))
        has_human = bool(config.get("human_oversight", True))
        has_versioning = bool(config.get("model_version_tracking", True))
        has_monitoring = bool(config.get("anomaly_monitoring", True))
        has_model_sig = bool(config.get("model_integrity_signed", False))
        b_score = (25.0 if has_shap else 0.0) + (25.0 if has_human else 0.0) + (20.0 if has_versioning else 0.0) + (15.0 if has_monitoring else 0.0) + (15.0 if has_model_sig else 0.0)

        # Dimension C: Blockchain Governance
        uses_pqc_sig = bool(sig_analysis.get("found") and sig_analysis["specification"]["is_pqc"])
        has_sc_audit = bool(config.get("smart_contract_audited", False))
        has_audit_trail = bool(config.get("tx_auditability", True))
        has_ir_plan = bool(config.get("key_compromise_response_plan", False))
        c_score = (30.0 if uses_pqc_sig else (15.0 if pqc_status == "hybrid" else 5.0)) + (25.0 if has_sc_audit else 0.0) + (25.0 if has_audit_trail else 0.0) + (20.0 if has_ir_plan else 0.0)

        # Dimension D: Legal Governance
        has_dpia = bool(config.get("dpia_completed", False))
        has_offchain = bool(config.get("personal_data_offchain", True))
        has_log_retention = bool(config.get("log_retention_180d", True))
        has_sla_6h = bool(config.get("incident_sla_6h", False))
        d_score = (25.0 if has_dpia else 0.0) + (30.0 if has_offchain else 0.0) + (25.0 if has_log_retention else 0.0) + (20.0 if has_sla_6h else 0.0)

        overall = round((a_score + b_score + c_score + d_score) / 4.0, 2)
        maturity = (
            "Level 4 — Quantum-Resilient Governed" if overall >= 85
            else ("Level 3 — Transitioning / Managed" if overall >= 65
                  else ("Level 2 — Developing" if overall >= 45 else "Level 1 — High Exposure / Ad-hoc"))
        )

        # Source-grounded legal references
        rag_hits = self.rag.map_finding_to_controls(
            algorithm=alg,
            vulnerability_class="Critical" if a_score < 50 else ("High" if a_score < 70 else "Medium"),
            domain="blockchain ai cryptography governance",
            jurisdiction=jurisdiction,
        )

        payload_for_hash = {
            "system_name": sys_name,
            "scores": {"cryptographic": a_score, "ai": b_score, "blockchain": c_score, "legal": d_score},
            "overall": overall,
            "algorithm": alg,
            "signature_algorithm": sig_alg,
        }
        commitment = hashlib.sha3_256(json.dumps(payload_for_hash, sort_keys=True).encode("utf-8")).hexdigest()

        return {
            "report_id": f"PQLGM-GOV-{commitment[:10].upper()}",
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "system_name": sys_name,
            "jurisdiction_scope": jurisdiction,
            "overall_governance_score": overall,
            "maturity_level": maturity,
            "integrity_commitment_sha3_256": commitment,
            "dimensions": {
                "cryptographic_governance": {
                    "score": round(a_score, 1),
                    "controls": {
                        "primary_algorithm": alg,
                        "quantum_resistant_key_alg": bool(alg_analysis.get("found") and alg_analysis["specification"]["quantum_security_bits_theory"] >= 112),
                        "crypto_inventory_maintained": has_inventory,
                        "hsm_backed_keys": has_hsm,
                        "crypto_agility_supported": has_agility,
                        "migration_status": pqc_status,
                    },
                    "recommendation": alg_analysis.get("assessment", {}).get("recommended_replacement", "Review algorithm catalog"),
                },
                "ai_governance": {
                    "score": round(b_score, 1),
                    "controls": {
                        "shap_explainability_enabled": has_shap,
                        "human_oversight_required": has_human,
                        "model_version_tracking": has_versioning,
                        "continuous_anomaly_monitoring": has_monitoring,
                        "model_integrity_signed_pqc": has_model_sig,
                    },
                    "recommendation": "Sign model weights/manifests with ML-DSA-65 and preserve SHA3-256 explainability bundles for EU AI Act Art. 12/13/15 alignment." if not has_model_sig else "Maintain human oversight and drift monitoring.",
                },
                "blockchain_governance": {
                    "score": round(c_score, 1),
                    "controls": {
                        "signature_algorithm": sig_alg,
                        "uses_pqc_signatures": uses_pqc_sig,
                        "smart_contract_audited": has_sc_audit,
                        "transaction_auditability": has_audit_trail,
                        "key_compromise_response_plan": has_ir_plan,
                    },
                    "recommendation": "Pilot domain-separated hybrid Ed25519 + ML-DSA-65 verification and document key compromise rotation procedures.",
                },
                "legal_governance": {
                    "score": round(d_score, 1),
                    "controls": {
                        "dpia_completed": has_dpia,
                        "personal_data_offchain_encrypted": has_offchain,
                        "log_retention_180_days": has_log_retention,
                        "incident_reporting_sla_6h": has_sla_6h,
                    },
                    "recommendation": "Align incident workflows to strictest jurisdictional SLA (6h under CERT-In 2022 vs 72h under GDPR Art. 33) and store personal data off-chain.",
                },
            },
            "applicable_legal_provisions": rag_hits["results"],
            "regulatory_conflicts": rag_hits["regulatory_conflicts_and_uncertainties"],
            "disclaimer": "Structured governance assessment for research and planning; does NOT constitute legal certification or guarantee of compliance.",
        }
