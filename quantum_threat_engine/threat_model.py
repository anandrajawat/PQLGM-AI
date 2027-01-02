"""Deterministic Quantum Threat Modelling Engine (PQLGM-AI v2.0).

Explicitly SEPARATES three distinct quantum threat models (resolving PQLGM A8 & A9):
  A. Confidentiality / HNDL Risk (Mosca's inequality: X + Y > Z)
     Applies strictly to key establishment / encryption schemes (RSA-KEM, ECDH, X25519,
     ML-KEM, hybrid KEMs).
  B. Signature Authenticity / Forgery Risk
     Applies to digital signatures (RSA, ECDSA, Ed25519, ML-DSA, SLH-DSA, hybrid sigs).
     Driven by signature validity / long-term trust horizon, public-key exposure,
     re-signing feasibility, and migration lead time — NOT data confidentiality HNDL.
  C. Symmetric / Hash Grover Risk
     Applies to AES and SHA-2/SHA-3 families. Evaluated purely on Grover/BHT-adjusted
     residual security bits (X, Y, Z do NOT alter Grover's quadratic factor).

Security Scale Separation:
  - Public-key Shor-vulnerable: classical bits reported; quantum_security_bits_theory = 0
  - Symmetric / Hash: Grover-adjusted residual bits reported in `grover_security_bits`
  - PQC / Hybrid: Official NIST PQC Security Category (1, 2, 3, or 5) reported separately
    in `nist_pqc_level`; NOT placed on the same numeric scale as Grover-halved AES bits.

SCIENTIFIC INTEGRITY RULE:
All outputs represent THEORETICAL EXPOSURE PLANNING ESTIMATES under explicit CRQC
horizon assumptions (e.g., Z years) — NOT predictions of CRQC arrival or observed attacks.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

CATALOG_PATH = Path(__file__).resolve().parent.parent / "configs" / "crypto_catalog.json"


@dataclass
class QuantumThreatInput:
    algorithm: str
    data_confidentiality_years: float = 10.0  # X (confidentiality only: HNDL)
    migration_time_years: float = 3.0         # Y (expected migration lead time)
    estimated_crqc_horizon_years: float = 12.0  # Z (planning assumption, NOT prediction)
    is_public_facing: bool = True
    stores_long_term_secrets: bool = True
    migration_status: str = "not_started"     # not_started | planning | hybrid | completed
    # Signature-specific parameters (used only for category="signature")
    signature_validity_years: Optional[float] = None
    public_key_exposed_onchain: bool = True
    resigning_feasible: bool = False


def is_quantum_resilient_spec(spec: Dict[str, Any]) -> bool:
    """Authoritative check without conflating NIST categories and Grover bits."""
    scale = spec.get("security_scale", "")
    if scale == "nist_pqc_category":
        return int(spec.get("nist_pqc_level", 0)) >= 1
    if scale == "grover_quadratic":
        g = spec.get("grover_security_bits")
        return g is not None and int(g) >= 112
    return False


class QuantumThreatModel:
    def __init__(self, catalog_path: Path = CATALOG_PATH) -> None:
        with open(catalog_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self.catalog_metadata = raw["metadata"]
        self.catalog = {item["name"]: item for item in raw["algorithms"]}

    def _eval_confidentiality_hndl(self, spec: Dict[str, Any], inp: QuantumThreatInput) -> Dict[str, Any]:
        x = float(inp.data_confidentiality_years)
        y = float(inp.migration_time_years)
        z = float(inp.estimated_crqc_horizon_years)
        mosca_lhs = x + y
        margin = z - mosca_lhs
        is_shor = spec["security_scale"] == "shor_vulnerable"

        if inp.migration_status == "completed" or not is_shor:
            exposure = "Minimal"
            score = 0.02
        else:
            if margin < -3.0:
                exposure, score = "Critical", 0.95
            elif margin < 0.0:
                exposure, score = "High", 0.80
            elif margin < 3.0:
                exposure, score = "Medium", 0.55
            else:
                exposure, score = "Low", 0.30
            if inp.is_public_facing:
                score = min(0.99, score + 0.04)
            if not inp.stores_long_term_secrets:
                score = max(0.12, score - 0.22)
            if inp.migration_status == "hybrid":
                score = max(0.08, score * 0.40)
                exposure = "Low" if exposure in ("Medium", "Low") else "Medium"

        urgency = round(
            min(
                100.0,
                max(
                    0.0,
                    score * 75.0
                    + (15.0 if is_shor and inp.migration_status != "completed" else 0.0)
                    + (10.0 if inp.migration_status == "not_started" and is_shor else (4.0 if inp.migration_status == "planning" and is_shor else 0.0)),
                ),
            ),
            2,
        )
        return {
            "threat_category": "confidentiality_hndl",
            "hndl_applicable": bool(is_shor),
            "mosca_theorem": {
                "X_data_lifetime_years": x,
                "Y_migration_years": y,
                "Z_assumed_crqc_horizon_years": z,
                "X_plus_Y": round(mosca_lhs, 2),
                "margin_years_Z_minus_XY": round(margin, 2),
                "exceeds_horizon_under_assumption": margin < 0,
            },
            "exposure_class": exposure,
            "risk_index": round(score, 4),
            "priority_score": urgency,
        }

    def _eval_signature_forgery(self, spec: Dict[str, Any], inp: QuantumThreatInput) -> Dict[str, Any]:
        """Distinct signature authenticity/forgery risk model (NOT HNDL)."""
        validity = float(inp.signature_validity_years if inp.signature_validity_years is not None else inp.data_confidentiality_years)
        y = float(inp.migration_time_years)
        z = float(inp.estimated_crqc_horizon_years)
        trust_horizon = validity + y
        margin = z - trust_horizon
        is_shor = spec["security_scale"] == "shor_vulnerable"

        if inp.migration_status == "completed" or not is_shor:
            exposure = "Minimal"
            score = 0.03
        else:
            if margin < -3.0:
                exposure, score = "Critical", 0.90
            elif margin < 0.0:
                exposure, score = "High", 0.74
            elif margin < 3.0:
                exposure, score = "Medium", 0.48
            else:
                exposure, score = "Low", 0.25
            # Exposed on-chain/long-lived public keys raise future forgery attack surface
            if inp.public_key_exposed_onchain:
                score = min(0.98, score + 0.06)
            if inp.resigning_feasible:
                score = max(0.10, score - 0.14)
            if inp.migration_status == "hybrid":
                score = max(0.08, score * 0.42)
                exposure = "Low" if exposure in ("Medium", "Low") else "Medium"

        urgency = round(
            min(
                100.0,
                max(
                    0.0,
                    score * 75.0
                    + (15.0 if is_shor and inp.migration_status != "completed" else 0.0)
                    + (10.0 if inp.migration_status == "not_started" and is_shor else (4.0 if inp.migration_status == "planning" and is_shor else 0.0)),
                ),
            ),
            2,
        )
        return {
            "threat_category": "signature_forgery_authenticity",
            "hndl_applicable": False,
            "signature_horizon_model": {
                "V_signature_validity_years": validity,
                "Y_migration_years": y,
                "Z_assumed_crqc_horizon_years": z,
                "V_plus_Y": round(trust_horizon, 2),
                "margin_years_Z_minus_VY": round(margin, 2),
                "public_key_exposed_onchain": bool(inp.public_key_exposed_onchain),
                "resigning_feasible": bool(inp.resigning_feasible),
                "exceeds_horizon_under_assumption": margin < 0,
            },
            "exposure_class": exposure,
            "risk_index": round(score, 4),
            "priority_score": urgency,
        }

    def _eval_grover_symmetric_hash(self, spec: Dict[str, Any], inp: QuantumThreatInput) -> Dict[str, Any]:
        """Grover/BHT risk depends ONLY on residual security bits, not X/Y/Z."""
        g_bits = int(spec.get("grover_security_bits") or 0)
        if g_bits >= 112:
            exposure, score = "Minimal", 0.05
        elif g_bits >= 80:
            exposure, score = "Low", 0.20
        else:
            exposure, score = "Medium", 0.40
        urgency = round(min(100.0, score * 65.0), 2)
        return {
            "threat_category": "symmetric_hash_grover",
            "hndl_applicable": False,
            "grover_model": {
                "classical_security_bits": spec["classical_security_bits"],
                "grover_residual_bits": g_bits,
                "meets_112bit_threshold": g_bits >= 112,
                "horizon_independent_note": "Grover-weakened risk depends solely on residual bits (X, Y, Z have no effect).",
            },
            "exposure_class": exposure,
            "risk_index": round(score, 4),
            "priority_score": urgency,
        }

    def evaluate(self, inp: QuantumThreatInput) -> Dict[str, Any]:
        spec = self.catalog.get(inp.algorithm)
        if spec is None:
            raise ValueError(f"Unknown algorithm: {inp.algorithm}")

        cat = spec["category"]
        scale = spec["security_scale"]

        if scale == "grover_quadratic" or cat in ("symmetric", "hash"):
            res = self._eval_grover_symmetric_hash(spec, inp)
            mosca_block = {
                "X_data_lifetime_years": float(inp.data_confidentiality_years),
                "Y_migration_years": float(inp.migration_time_years),
                "Z_assumed_crqc_horizon_years": float(inp.estimated_crqc_horizon_years),
                "X_plus_Y": round(float(inp.data_confidentiality_years) + float(inp.migration_time_years), 2),
                "margin_years_Z_minus_XY": None,
                "exceeds_horizon_under_assumption": False,
                "applicable": False,
            }
        elif cat == "signature":
            res = self._eval_signature_forgery(spec, inp)
            shm = res["signature_horizon_model"]
            mosca_block = {
                "X_data_lifetime_years": shm["V_signature_validity_years"],
                "Y_migration_years": shm["Y_migration_years"],
                "Z_assumed_crqc_horizon_years": shm["Z_assumed_crqc_horizon_years"],
                "X_plus_Y": shm["V_plus_Y"],
                "margin_years_Z_minus_XY": shm["margin_years_Z_minus_VY"],
                "exceeds_horizon_under_assumption": shm["exceeds_horizon_under_assumption"],
                "applicable": False,
                "note": "Signature forgery risk uses trust/validity horizon V (not confidentiality HNDL).",
            }
        else:
            # key_establishment or asymmetric_dual -> confidentiality HNDL applies
            res = self._eval_confidentiality_hndl(spec, inp)
            mosca_block = dict(res["mosca_theorem"])
            mosca_block["applicable"] = True

        security_summary = {
            "security_scale": scale,
            "classical_security_bits": spec["classical_security_bits"],
            "nist_pqc_category": spec["nist_pqc_level"] if scale == "nist_pqc_category" else None,
            "grover_residual_bits": spec["grover_security_bits"] if scale == "grover_quadratic" else None,
            "quantum_security_bits_theory_legacy": spec["quantum_security_bits_theory"],
        }

        return {
            "decision_type": "DETERMINISTIC_THREAT_MODEL_RULE",
            "algorithm": inp.algorithm,
            "family": spec["family"],
            "category": cat,
            "threat_category": res["threat_category"],
            "hndl_applicable": res["hndl_applicable"],
            "threat_model": spec["threat_model"],
            "security_summary": security_summary,
            "quantum_security_bits_theory": spec["quantum_security_bits_theory"],
            "nist_pqc_level": spec["nist_pqc_level"],
            "mosca_theorem": mosca_block,
            "signature_horizon_model": res.get("signature_horizon_model"),
            "grover_model": res.get("grover_model"),
            "theoretical_exposure_class": res["exposure_class"],
            "hndl_exposure_index": res["risk_index"],
            "migration_priority_score": res["priority_score"],
            "migration_status": inp.migration_status,
            "observed_quantum_attack": False,
            "recommended_action": self._recommend(spec, res["exposure_class"], inp.migration_status, res["threat_category"]),
            "assumption_disclosure": (
                f"Evaluation assumes a hypothetical CRQC planning horizon of Z={inp.estimated_crqc_horizon_years} years. "
                "This is a planning parameter from published risk-management frameworks, not a prediction of CRQC arrival. "
                "NIST PQC security categories (1-5) are reported separately from Grover-adjusted symmetric bits."
            ),
        }

    def scenario_sensitivity(
        self,
        algorithm: str,
        x_years: float = 10.0,
        y_years: float = 3.0,
        horizons: List[float] | None = None,
    ) -> List[Dict[str, Any]]:
        """Evaluates exposure across planning CRQC arrival horizons Z."""
        hs = horizons or [5.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0]
        rows = []
        for z in hs:
            r = self.evaluate(QuantumThreatInput(
                algorithm=algorithm,
                data_confidentiality_years=x_years,
                migration_time_years=y_years,
                estimated_crqc_horizon_years=z,
                signature_validity_years=x_years,
            ))
            rows.append({
                "algorithm": algorithm,
                "threat_category": r["threat_category"],
                "Z_years": z,
                "margin_years": r["mosca_theorem"]["margin_years_Z_minus_XY"],
                "exposure_class": r["theoretical_exposure_class"],
                "risk_index": r["hndl_exposure_index"],
                "priority_score": r["migration_priority_score"],
            })
        return rows

    def _recommend(self, spec: Dict[str, Any], exposure: str, status: str, threat_cat: str) -> str:
        if status == "completed" or exposure == "Minimal":
            return f"Maintain {spec['name']} with periodic cryptographic agility reviews."
        rep = spec["recommended_replacement"]
        if threat_cat == "symmetric_hash_grover":
            return f"Evaluate longer key/output in the same primitive family: {rep}."
        if threat_cat == "signature_forgery_authenticity":
            if exposure in ("Critical", "High"):
                return f"Plan signature migration to {rep} (composite hybrid during transition) and review long-term re-signing/anchoring procedures."
            return f"Schedule signature transition to {rep} aligned with NIST IR 8547 (Oct 2026) 2030/2035 milestones."
        if exposure == "Critical":
            return f"Immediate migration planning to {rep}; prioritize SP 800-227 hybrid deployment for HNDL-exposed key establishment."
        if exposure == "High":
            return f"Initiate near-term pilot and transition roadmap toward {rep}."
        if exposure == "Medium":
            return f"Schedule phased migration to {rep} before NIST IR 8547 (Oct 2026) 2030/2035 milestones."
        return f"Monitor standardization updates and plan eventual transition to {rep}."

    def evaluate_portfolio(self, items: List[QuantumThreatInput]) -> Dict[str, Any]:
        results = [self.evaluate(i) for i in items]
        results.sort(key=lambda r: r["migration_priority_score"], reverse=True)
        dist: Dict[str, int] = {}
        cat_dist: Dict[str, int] = {}
        for r in results:
            dist[r["theoretical_exposure_class"]] = dist.get(r["theoretical_exposure_class"], 0) + 1
            cat_dist[r["threat_category"]] = cat_dist.get(r["threat_category"], 0) + 1
        return {
            "total_evaluated": len(results),
            "exposure_distribution": dist,
            "threat_category_distribution": cat_dist,
            "ranked_migrations": results,
        }
