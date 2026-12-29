"""Deterministic Quantum Threat Modelling Engine (PQLGM-AI).

Implements Mosca's Inequality (X + Y > Z) and published asymptotic threat assumptions
for Shor's algorithm (IFP/ECDLP) and Grover's algorithm (symmetric/hash search).

IMPORTANT SCIENTIFIC INTEGRITY RULE:
All outputs represent THEORETICAL EXPOSURE ESTIMATES under explicit CRQC horizon
assumptions — NOT observed real-world quantum attacks or active compromises.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

CATALOG_PATH = Path(__file__).resolve().parent.parent / "configs" / "crypto_catalog.json"


@dataclass
class QuantumThreatInput:
    algorithm: str
    data_confidentiality_years: float  # X in Mosca's theorem
    migration_time_years: float        # Y in Mosca's theorem
    estimated_crqc_horizon_years: float = 12.0  # Z (assumption, configurable!)
    is_public_facing: bool = True
    stores_long_term_secrets: bool = True
    migration_status: str = "not_started"  # not_started | planning | hybrid | completed


class QuantumThreatModel:
    def __init__(self, catalog_path: Path = CATALOG_PATH) -> None:
        with open(catalog_path, "r", encoding="utf-8") as f:
            self.catalog = {item["name"]: item for item in json.load(f)["algorithms"]}

    def evaluate(self, inp: QuantumThreatInput) -> Dict[str, Any]:
        spec = self.catalog.get(inp.algorithm)
        if spec is None:
            raise ValueError(f"Unknown algorithm: {inp.algorithm}")

        qbits = spec["quantum_security_bits_theory"]
        threat_model = spec["threat_model"]
        x, y, z = (
            float(inp.data_confidentiality_years),
            float(inp.migration_time_years),
            float(inp.estimated_crqc_horizon_years),
        )
        mosca_lhs = x + y
        mosca_margin = z - mosca_lhs  # negative => HNDL deadline exceeded under assumption

        is_shor_vulnerable = qbits == 0 and "Shor" in threat_model
        is_grover_weakened = 0 < qbits < 112

        if inp.migration_status == "completed" or (not is_shor_vulnerable and not is_grover_weakened):
            exposure_class = "Minimal"
            hndl_score = 0.05 if is_grover_weakened else 0.02
        elif is_shor_vulnerable:
            if mosca_margin < -3.0:
                exposure_class = "Critical"
                hndl_score = 0.95
            elif mosca_margin < 0.0:
                exposure_class = "High"
                hndl_score = 0.80
            elif mosca_margin < 3.0:
                exposure_class = "Medium"
                hndl_score = 0.55
            else:
                exposure_class = "Low"
                hndl_score = 0.30
            if inp.is_public_facing:
                hndl_score = min(0.99, hndl_score + 0.04)
            if not inp.stores_long_term_secrets:
                hndl_score = max(0.15, hndl_score - 0.18)
            if inp.migration_status == "hybrid":
                hndl_score = max(0.10, hndl_score * 0.45)
                exposure_class = "Low" if exposure_class in ("Medium", "Low") else "Medium"
        else:
            # Grover-weakened (e.g., AES-128, SHA-256 depending on margin)
            exposure_class = "Medium" if (mosca_margin < 0 and qbits < 80) else "Low"
            hndl_score = 0.40 if qbits < 80 else 0.20

        # Priority score in [0, 100]
        urgency_score = round(
            min(
                100.0,
                max(
                    0.0,
                    hndl_score * 75.0
                    + (15.0 if is_shor_vulnerable else 0.0)
                    + (10.0 if inp.migration_status == "not_started" else (4.0 if inp.migration_status == "planning" else 0.0)),
                ),
            ),
            2,
        )

        return {
            "decision_type": "DETERMINISTIC_THREAT_MODEL_RULE",
            "algorithm": inp.algorithm,
            "family": spec["family"],
            "threat_model": threat_model,
            "quantum_security_bits_theory": qbits,
            "mosca_theorem": {
                "X_data_lifetime_years": x,
                "Y_migration_years": y,
                "Z_assumed_crqc_horizon_years": z,
                "X_plus_Y": round(mosca_lhs, 2),
                "margin_years_Z_minus_XY": round(mosca_margin, 2),
                "exceeds_horizon_under_assumption": mosca_margin < 0,
            },
            "theoretical_exposure_class": exposure_class,
            "hndl_exposure_index": round(hndl_score, 4),
            "migration_priority_score": urgency_score,
            "migration_status": inp.migration_status,
            "observed_quantum_attack": False,
            "recommended_action": self._recommend(spec, exposure_class, inp.migration_status),
            "assumption_disclosure": (
                f"Evaluation assumes a hypothetical CRQC horizon of Z={z} years. "
                "This is a planning parameter from published risk-management frameworks "
                "(e.g., Mosca's inequality), not a prediction of when CRQCs will exist."
            ),
        }

    def _recommend(self, spec: Dict[str, Any], exposure: str, status: str) -> str:
        if status == "completed" or exposure == "Minimal":
            return f"Maintain {spec['name']} with periodic cryptographic agility reviews."
        rep = spec["recommended_replacement"]
        if exposure == "Critical":
            return f"Immediate migration planning to {rep}; prioritize hybrid deployment for HNDL-exposed flows."
        if exposure == "High":
            return f"Initiate near-term pilot and transition roadmap toward {rep}."
        if exposure == "Medium":
            return f"Schedule phased migration to {rep} before NIST IR 8547 2030/2035 milestones."
        return f"Monitor standardization updates and plan eventual transition to {rep}."

    def evaluate_portfolio(self, items: List[QuantumThreatInput]) -> Dict[str, Any]:
        results = [self.evaluate(i) for i in items]
        results.sort(key=lambda r: r["migration_priority_score"], reverse=True)
        dist: Dict[str, int] = {}
        for r in results:
            k = r["theoretical_exposure_class"]
            dist[k] = dist.get(k, 0) + 1
        return {
            "total_evaluated": len(results),
            "exposure_distribution": dist,
            "ranked_migrations": results,
        }
