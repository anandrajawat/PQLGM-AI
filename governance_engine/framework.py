"""Four-Dimension Post-Quantum Legal Governance Framework (PQLGM-AI v2.0).

Generates structured, auditable governance assessment reports across:
  A. Cryptographic Governance
  B. AI Governance
  C. Blockchain Governance
  D. Legal Governance

Key improvements (resolving PQLGM A2, A3, A11, A12, B3, B14, B16, B19, C9, C10):
  - Correctly recognizes Hybrid-Ed25519-MLDSA65 in crypto_catalog.json.
  - Uses NIST PQC security categories (1-5) separately from Grover-adjusted bits.
  - Explicitly states equal weights (0.25 each) are a neutral starting assumption,
    NOT derived from data or an external Ethereum governance model.
  - Implements MANDATORY-CONTROL MATURITY CAPS: missing mandatory legal controls
    (e.g., DPIA under GDPR Art. 35, off-chain personal data, 6h incident workflow
    when India is in scope) or critical security controls prevent reaching Level 4.
  - Full canonical SHA3-256 commitment covering ALL material inputs, control answers,
    evidence references, timestamp, framework version, and catalog version, plus a
    deterministic `verify_commitment()` helper.
  - Built-in weight, threshold, and cap sensitivity analysis across four archetypes.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cryptographic_engine.analyzer import CryptoAlgorithmAnalyzer
from legal_intelligence.rag_engine import LegalRAGEngine

FRAMEWORK_VERSION = "2.0.0"
DEFAULT_WEIGHTS = {
    "cryptographic": 0.25,
    "ai": 0.25,
    "blockchain": 0.25,
    "legal": 0.25,
}
DEFAULT_THRESHOLDS = {"level_4": 85.0, "level_3": 65.0, "level_2": 45.0}


def _score_key_alg(spec: Optional[Dict[str, Any]], pqc_status: str) -> tuple[float, str]:
    """Scores key-establishment/primary algorithm without conflating NIST categories & Grover bits."""
    if not spec:
        return 0.0, "unknown"
    scale = spec.get("security_scale", "")
    if scale == "nist_pqc_category":
        if spec.get("is_hybrid"):
            return 28.0, "hybrid_pqc"
        return 30.0, "pure_pqc"
    if scale == "grover_quadratic":
        g = int(spec.get("grover_security_bits") or 0)
        return (30.0, "grover_ge_112") if g >= 112 else (14.0, "grover_lt_112")
    # Shor-vulnerable classical algorithm
    if pqc_status == "hybrid":
        return 18.0, "classical_with_hybrid_transition"
    return 0.0, "classical_shor_vulnerable"


def _score_sig_alg(spec: Optional[Dict[str, Any]]) -> tuple[float, str, bool]:
    """Scores digital signature algorithm cleanly (pure PQC vs hybrid vs legacy)."""
    if not spec:
        return 0.0, "unknown", False
    scale = spec.get("security_scale", "")
    if scale == "nist_pqc_category":
        if spec.get("is_hybrid"):
            return 20.0, "hybrid_pqc_signature", True
        return 20.0, "pure_pqc_signature", True
    return 0.0, "classical_shor_vulnerable_signature", False


def _maturity_label(score: float, thresholds: Dict[str, float]) -> tuple[int, str]:
    if score >= thresholds["level_4"]:
        return 4, "Level 4 - Quantum-Resilient Governed"
    if score >= thresholds["level_3"]:
        return 3, "Level 3 - Transitioning / Managed"
    if score >= thresholds["level_2"]:
        return 2, "Level 2 - Developing"
    return 1, "Level 1 - High Exposure / Ad-hoc"


def canonical_json_bytes(obj: Dict[str, Any]) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def compute_report_commitment(record: Dict[str, Any]) -> str:
    return hashlib.sha3_256(canonical_json_bytes(record)).hexdigest()


def verify_report_commitment(report: Dict[str, Any]) -> bool:
    """Verifies that the report's canonical payload matches its SHA3-256 commitment."""
    if "canonical_commitment_payload" not in report or "integrity_commitment_sha3_256" not in report:
        return False
    expected = compute_report_commitment(report["canonical_commitment_payload"])
    return expected == report["integrity_commitment_sha3_256"]


class GovernanceAssessmentEngine:
    def __init__(self) -> None:
        self.crypto = CryptoAlgorithmAnalyzer()
        self.rag = LegalRAGEngine()
        self.catalog_version = self.crypto.metadata.get("catalog_version", "2.0.0")

    def assess_system(
        self,
        config: Dict[str, Any],
        weights: Optional[Dict[str, float]] = None,
        thresholds: Optional[Dict[str, float]] = None,
        enforce_mandatory_caps: bool = True,
        generated_at_utc: Optional[str] = None,
    ) -> Dict[str, Any]:
        w_raw = weights or DEFAULT_WEIGHTS
        w_sum = sum(w_raw.values())
        w = {k: float(v) / w_sum for k, v in w_raw.items()}
        thr = thresholds or DEFAULT_THRESHOLDS

        sys_name = config.get("system_name", "Evaluated AI-Blockchain System")
        alg = config.get("algorithm", "RSA-2048")
        sig_alg = config.get("signature_algorithm", "ECDSA-secp256k1")
        data_years = float(config.get("data_lifetime_years", 10.0))
        jurisdiction = config.get("jurisdiction", "all")
        reviewer_id = config.get("reviewer_id", "unassigned")
        evidence_refs = dict(config.get("evidence_references", {}))

        # Dimension A: Cryptographic Governance
        alg_analysis = self.crypto.analyze_algorithm(alg, data_years)
        sig_analysis = self.crypto.analyze_algorithm(sig_alg, data_years)
        alg_spec = alg_analysis.get("specification") if alg_analysis.get("found") else None
        sig_spec = sig_analysis.get("specification") if sig_analysis.get("found") else None

        has_inventory = bool(config.get("has_crypto_inventory", True))
        has_hsm = bool(config.get("hsm_backed", False))
        has_agility = bool(config.get("crypto_agility_supported", False))
        pqc_status = config.get("migration_status", "not_started")

        s_kem, kem_status = _score_key_alg(alg_spec, pqc_status)
        s_sig, sig_status, uses_pqc_sig = _score_sig_alg(sig_spec)
        a_score = 20.0 + s_kem + s_sig + (10.0 if has_inventory else 0.0) + (10.0 if has_hsm else 0.0) + (10.0 if has_agility else 0.0)

        # Dimension B: AI Governance
        has_shap = bool(config.get("explainability_enabled", True))
        has_human = bool(config.get("human_oversight", True))
        has_versioning = bool(config.get("model_version_tracking", True))
        has_monitoring = bool(config.get("anomaly_monitoring", True))
        has_model_sig = bool(config.get("model_integrity_signed", False))
        b_score = (25.0 if has_shap else 0.0) + (25.0 if has_human else 0.0) + (20.0 if has_versioning else 0.0) + (15.0 if has_monitoring else 0.0) + (15.0 if has_model_sig else 0.0)

        # Dimension C: Blockchain Governance
        has_sc_audit = bool(config.get("smart_contract_audited", False))
        has_audit_trail = bool(config.get("tx_auditability", True))
        has_ir_plan = bool(config.get("key_compromise_response_plan", False))
        sig_bc_pts = 30.0 if uses_pqc_sig else (15.0 if pqc_status == "hybrid" else 5.0)
        c_score = sig_bc_pts + (25.0 if has_sc_audit else 0.0) + (25.0 if has_audit_trail else 0.0) + (20.0 if has_ir_plan else 0.0)

        # Dimension D: Legal Governance
        has_dpia = bool(config.get("dpia_completed", False))
        has_offchain = bool(config.get("personal_data_offchain", True))
        has_log_retention = bool(config.get("log_retention_180d", True))
        has_sla_6h = bool(config.get("incident_sla_6h", False))
        d_score = (25.0 if has_dpia else 0.0) + (30.0 if has_offchain else 0.0) + (25.0 if has_log_retention else 0.0) + (20.0 if has_sla_6h else 0.0)

        overall = round(
            w["cryptographic"] * a_score
            + w["ai"] * b_score
            + w["blockchain"] * c_score
            + w["legal"] * d_score,
            2,
        )

        raw_lvl, raw_maturity = _maturity_label(overall, thr)

        # Mandatory-control maturity caps (PQLGM A11)
        cap_reasons: List[str] = []
        capped_lvl = raw_lvl
        if enforce_mandatory_caps:
            if not has_dpia:
                capped_lvl = min(capped_lvl, 3)
                cap_reasons.append("Missing mandatory DPIA control (GDPR Art. 35 analog) -> capped at Level 3")
            if not has_offchain:
                capped_lvl = min(capped_lvl, 2)
                cap_reasons.append("Personal data not segregated off-chain (GDPR Art. 17/25 tension) -> capped at Level 2")
            if not has_sla_6h and jurisdiction.lower() in ("all", "india"):
                capped_lvl = min(capped_lvl, 3)
                cap_reasons.append("Missing 6-hour incident-response workflow (CERT-In 2022) -> capped at Level 3")
            if not has_ir_plan:
                capped_lvl = min(capped_lvl, 3)
                cap_reasons.append("Missing key-compromise response plan -> capped at Level 3")
            if not has_model_sig:
                capped_lvl = min(capped_lvl, 3)
                cap_reasons.append("Missing PQC model-integrity signing control -> capped at Level 3")
            if not uses_pqc_sig:
                capped_lvl = min(capped_lvl, 2)
                cap_reasons.append("No PQC or hybrid transaction signature deployed -> capped at Level 2")
            if not has_agility:
                capped_lvl = min(capped_lvl, 3)
                cap_reasons.append("Cryptographic agility not supported -> capped at Level 3")

        level_names = {
            4: "Level 4 - Quantum-Resilient Governed",
            3: "Level 3 - Transitioning / Managed",
            2: "Level 2 - Developing",
            1: "Level 1 - High Exposure / Ad-hoc",
        }
        final_maturity = level_names[capped_lvl]

        rag_hits = self.rag.map_finding_to_controls(
            algorithm=alg,
            vulnerability_class="Critical" if a_score < 50 else ("High" if a_score < 70 else "Medium"),
            domain="blockchain ai cryptography governance",
            jurisdiction=jurisdiction,
        )

        ts = generated_at_utc or dt.datetime.now(dt.timezone.utc).isoformat()
        all_controls = {
            "has_crypto_inventory": has_inventory,
            "hsm_backed": has_hsm,
            "crypto_agility_supported": has_agility,
            "migration_status": pqc_status,
            "explainability_enabled": has_shap,
            "human_oversight": has_human,
            "model_version_tracking": has_versioning,
            "anomaly_monitoring": has_monitoring,
            "model_integrity_signed": has_model_sig,
            "smart_contract_audited": has_sc_audit,
            "tx_auditability": has_audit_trail,
            "key_compromise_response_plan": has_ir_plan,
            "dpia_completed": has_dpia,
            "personal_data_offchain": has_offchain,
            "log_retention_180d": has_log_retention,
            "incident_sla_6h": has_sla_6h,
        }

        # Complete canonical commitment covering ALL material inputs & outputs (PQLGM B14)
        canonical_payload = {
            "framework_version": FRAMEWORK_VERSION,
            "catalog_version": self.catalog_version,
            "generated_at_utc": ts,
            "system_name": sys_name,
            "jurisdiction_scope": jurisdiction,
            "reviewer_id": reviewer_id,
            "algorithm": alg,
            "signature_algorithm": sig_alg,
            "data_lifetime_years": data_years,
            "weights": {k: round(v, 6) for k, v in sorted(w.items())},
            "thresholds": {k: float(v) for k, v in sorted(thr.items())},
            "enforce_mandatory_caps": enforce_mandatory_caps,
            "control_answers": all_controls,
            "evidence_references": evidence_refs,
            "scores": {"cryptographic": round(a_score, 2), "ai": round(b_score, 2), "blockchain": round(c_score, 2), "legal": round(d_score, 2)},
            "overall_governance_score": overall,
            "raw_maturity_level": raw_lvl,
            "capped_maturity_level": capped_lvl,
            "cap_reasons": cap_reasons,
        }
        commitment = compute_report_commitment(canonical_payload)

        return {
            "report_id": f"PQLGM-GOV-{commitment[:10].upper()}",
            "framework_version": FRAMEWORK_VERSION,
            "catalog_version": self.catalog_version,
            "generated_at_utc": ts,
            "system_name": sys_name,
            "jurisdiction_scope": jurisdiction,
            "reviewer_id": reviewer_id,
            "weights_used": {k: round(v, 4) for k, v in w.items()},
            "weight_rationale": "Equal weights (0.25 each) are a neutral starting assumption; they are NOT empirically derived or sourced from an external governance model.",
            "overall_governance_score": overall,
            "raw_maturity_level_uncapped": raw_maturity,
            "maturity_level": final_maturity,
            "maturity_numeric_level": capped_lvl,
            "mandatory_caps_enforced": enforce_mandatory_caps,
            "maturity_cap_reasons": cap_reasons,
            "integrity_commitment_sha3_256": commitment,
            "commitment_scope_note": (
                "SHA3-256 hash covers the complete canonical assessment record (control answers, "
                "evidence references, scores, weights, thresholds, versions, and timestamp). "
                "A hash commitment detects post-hoc modification; it does NOT verify the truth of underlying evidence."
            ),
            "canonical_commitment_payload": canonical_payload,
            "dimensions": {
                "cryptographic_governance": {
                    "score": round(a_score, 1),
                    "controls": {
                        "primary_algorithm": alg,
                        "kem_scoring_status": kem_status,
                        "signature_scoring_status": sig_status,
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
                        "uses_pqc_or_hybrid_signatures": uses_pqc_sig,
                        "smart_contract_audited": has_sc_audit,
                        "transaction_auditability": has_audit_trail,
                        "key_compromise_response_plan": has_ir_plan,
                    },
                    "recommendation": "Pilot domain-separated composite Ed25519 + ML-DSA-65 verification and document key-compromise rotation procedures.",
                },
                "legal_governance": {
                    "score": round(d_score, 1),
                    "controls": {
                        "dpia_completed": has_dpia,
                        "personal_data_offchain_encrypted": has_offchain,
                        "log_retention_180_days": has_log_retention,
                        "incident_reporting_sla_6h": has_sla_6h,
                    },
                    "recommendation": "Align incident workflows to strictest jurisdictional SLA (6h under CERT-In 2022 vs 72h under GDPR Art. 33 / DPDP Rule 7 from May 2027) and store personal data off-chain.",
                },
            },
            "applicable_legal_provisions": rag_hits["results"],
            "regulatory_conflicts": rag_hits["regulatory_conflicts_and_uncertainties"],
            "disclaimer": "Structured governance assessment recording declarative control inputs (not independent audit verification). Does NOT constitute legal advice, certification, or guarantee of compliance.",
        }

    def default_archetypes(self) -> List[Dict[str, Any]]:
        """Explicit, fully documented illustrative archetype configurations (PQLGM A2)."""
        return [
            {
                "system_name": "Legacy Baseline (RSA-2048 / ECDSA)",
                "algorithm": "RSA-2048",
                "signature_algorithm": "ECDSA-secp256k1",
                "migration_status": "not_started",
                "has_crypto_inventory": True,
                "hsm_backed": False,
                "crypto_agility_supported": False,
                "explainability_enabled": True,
                "human_oversight": False,
                "model_version_tracking": True,
                "anomaly_monitoring": False,
                "model_integrity_signed": False,
                "smart_contract_audited": False,
                "tx_auditability": True,
                "key_compromise_response_plan": False,
                "dpia_completed": False,
                "personal_data_offchain": True,
                "log_retention_180d": True,
                "incident_sla_6h": False,
                "evidence_references": {"type": "illustrative_hypothetical_configuration"},
            },
            {
                "system_name": "Hybrid Transition (X25519MLKEM768 + ML-DSA-65)",
                "algorithm": "X25519MLKEM768",
                "signature_algorithm": "ML-DSA-65",
                "migration_status": "hybrid",
                "has_crypto_inventory": True,
                "hsm_backed": True,
                "crypto_agility_supported": True,
                "explainability_enabled": True,
                "human_oversight": True,
                "model_version_tracking": True,
                "anomaly_monitoring": True,
                "model_integrity_signed": False,
                "smart_contract_audited": True,
                "tx_auditability": True,
                "key_compromise_response_plan": False,
                "dpia_completed": False,
                "personal_data_offchain": True,
                "log_retention_180d": True,
                "incident_sla_6h": True,
                "evidence_references": {"type": "illustrative_hypothetical_configuration"},
            },
            {
                "system_name": "Hybrid Transition (X25519MLKEM768 + Hybrid Ed25519+ML-DSA-65)",
                "algorithm": "X25519MLKEM768",
                "signature_algorithm": "Hybrid-Ed25519-MLDSA65",
                "migration_status": "hybrid",
                "has_crypto_inventory": True,
                "hsm_backed": True,
                "crypto_agility_supported": True,
                "explainability_enabled": True,
                "human_oversight": True,
                "model_version_tracking": True,
                "anomaly_monitoring": True,
                "model_integrity_signed": False,
                "smart_contract_audited": True,
                "tx_auditability": True,
                "key_compromise_response_plan": False,
                "dpia_completed": False,
                "personal_data_offchain": True,
                "log_retention_180d": True,
                "incident_sla_6h": True,
                "evidence_references": {"type": "illustrative_hypothetical_configuration"},
            },
            {
                "system_name": "Target PQC-Governed (ML-KEM-768 + ML-DSA-65)",
                "algorithm": "ML-KEM-768",
                "signature_algorithm": "ML-DSA-65",
                "migration_status": "completed",
                "has_crypto_inventory": True,
                "hsm_backed": True,
                "crypto_agility_supported": True,
                "explainability_enabled": True,
                "human_oversight": True,
                "model_version_tracking": True,
                "anomaly_monitoring": True,
                "model_integrity_signed": True,
                "smart_contract_audited": True,
                "tx_auditability": True,
                "key_compromise_response_plan": True,
                "dpia_completed": True,
                "personal_data_offchain": True,
                "log_retention_180d": True,
                "incident_sla_6h": True,
                "evidence_references": {"type": "illustrative_hypothetical_configuration"},
            },
        ]

    def run_sensitivity_analysis(self, n_draws: int = 2000, seed: int = 42) -> Dict[str, Any]:
        """Evaluates weight, threshold, and mandatory-cap sensitivity (PQLGM A11 & A12)."""
        rng = np.random.default_rng(seed)
        archetypes = self.default_archetypes()
        fixed_ts = "2027-01-02T00:00:00+00:00"

        baseline_capped = [self.assess_system(a, enforce_mandatory_caps=True, generated_at_utc=fixed_ts) for a in archetypes]
        baseline_uncapped = [self.assess_system(a, enforce_mandatory_caps=False, generated_at_utc=fixed_ts) for a in archetypes]

        # 2,000 random weight vectors drawn uniformly from [0.15, 0.35] and normalized
        w_samples = rng.uniform(0.15, 0.35, size=(n_draws, 4))
        w_samples /= w_samples.sum(axis=1, keepdims=True)

        summary = []
        for idx, arch in enumerate(archetypes):
            dims = baseline_capped[idx]["dimensions"]
            vec = np.array([
                dims["cryptographic_governance"]["score"],
                dims["ai_governance"]["score"],
                dims["blockchain_governance"]["score"],
                dims["legal_governance"]["score"],
            ])
            scores = w_samples @ vec
            l4_uncapped = float(np.mean(scores >= 85.0))
            l3_uncapped = float(np.mean((scores >= 65.0) & (scores < 85.0)))
            l4_thr_m5 = float(np.mean(scores >= 80.0))
            l4_thr_p5 = float(np.mean(scores >= 90.0))

            # Under mandatory caps, level cannot exceed baseline_capped numeric level
            has_cap = len(baseline_capped[idx]["maturity_cap_reasons"]) > 0
            l4_capped = 0.0 if has_cap else l4_uncapped

            summary.append({
                "archetype": arch["system_name"],
                "dimension_scores": {
                    "cryptographic": vec[0],
                    "ai": vec[1],
                    "blockchain": vec[2],
                    "legal": vec[3],
                },
                "equal_weight_score": baseline_capped[idx]["overall_governance_score"],
                "uncapped_maturity": baseline_uncapped[idx]["maturity_level"],
                "capped_maturity": baseline_capped[idx]["maturity_level"],
                "cap_reasons": baseline_capped[idx]["maturity_cap_reasons"],
                "sha3_256_commitment_prefix": baseline_capped[idx]["integrity_commitment_sha3_256"][:16],
                "monte_carlo_score_mean": round(float(scores.mean()), 2),
                "monte_carlo_score_std": round(float(scores.std()), 2),
                "monte_carlo_score_p05": round(float(np.percentile(scores, 5)), 2),
                "monte_carlo_score_p95": round(float(np.percentile(scores, 95)), 2),
                "prob_level_4_uncapped": round(l4_uncapped, 4),
                "prob_level_3_uncapped": round(l3_uncapped, 4),
                "prob_level_4_capped": round(l4_capped, 4),
                "prob_level_4_thr_80_uncapped": round(l4_thr_m5, 4),
                "prob_level_4_thr_90_uncapped": round(l4_thr_p5, 4),
            })

        return {
            "framework_version": FRAMEWORK_VERSION,
            "n_weight_draws": n_draws,
            "weight_distribution": "Uniform [0.15, 0.35] per dimension, normalized to sum=1",
            "note": "Archetypes are illustrative hypothetical configurations, NOT empirical organizational validation.",
            "archetype_results": summary,
        }


if __name__ == "__main__":
    eng = GovernanceAssessmentEngine()
    sens = eng.run_sensitivity_analysis()
    out_p = ROOT / "evaluation" / "results" / "governance_sensitivity.json"
    out_p.write_text(json.dumps(sens, indent=2), encoding="utf-8")
    print(f"Saved governance sensitivity analysis to {out_p}")
    for r in sens["archetype_results"]:
        print(f"  {r['archetype']:58s} G={r['equal_weight_score']:6.2f} | uncapped={r['uncapped_maturity']} | capped={r['capped_maturity']} | P(L4_uncap)={r['prob_level_4_uncapped']:.2f} P(L4_cap)={r['prob_level_4_capped']:.2f}")
