"""Cryptographic Algorithm Analyzer for PQLGM-AI (v2.0).

Uses authoritative algorithm metadata from configs/crypto_catalog.json
and real OpenSSL 4.1.0 benchmark measurements. Separates Shor-vulnerable,
Grover-adjusted symmetric/hash, and NIST PQC security categories (1-5)
without conflating incompatible numeric scales.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = ROOT / "configs" / "crypto_catalog.json"
BENCH_PATH = ROOT / "benchmarking" / "results" / "openssl_raw_benchmarks.json"


class CryptoAlgorithmAnalyzer:
    def __init__(
        self,
        catalog_path: Path = CATALOG_PATH,
        bench_path: Path = BENCH_PATH,
    ) -> None:
        with open(catalog_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self.metadata: Dict[str, Any] = raw["metadata"]
        self.catalog: Dict[str, Dict[str, Any]] = {
            item["name"]: item for item in raw["algorithms"]
        }
        self._bench_cache: Optional[Dict[str, Any]] = None
        self.bench_path = bench_path

    def load_benchmarks(self) -> Dict[str, Any]:
        if self._bench_cache is not None:
            return self._bench_cache
        if self.bench_path.exists():
            with open(self.bench_path, "r", encoding="utf-8") as f:
                self._bench_cache = json.load(f)
            return self._bench_cache
        return {"openssl_version": "unavailable", "results": []}

    def list_algorithms(self) -> List[Dict[str, Any]]:
        bench = self.load_benchmarks().get("results", [])
        bench_by_alg_cat: Dict[str, List[Dict[str, Any]]] = {}
        for r in bench:
            bench_by_alg_cat.setdefault(r["algorithm"], []).append(r)
        out = []
        for name, info in self.catalog.items():
            entry = dict(info)
            entry["benchmarks"] = bench_by_alg_cat.get(name, [])
            out.append(entry)
        return out

    def analyze_algorithm(self, algorithm_name: str, data_lifetime_years: float = 10.0) -> Dict[str, Any]:
        matched_key = None
        norm = algorithm_name.strip().lower()
        for k in self.catalog:
            if k.lower() == norm or k.lower().replace("-", "") == norm.replace("-", ""):
                matched_key = k
                break
        if matched_key is None:
            return {
                "found": False,
                "query": algorithm_name,
                "error": f"Algorithm '{algorithm_name}' not found in catalog.",
                "available_algorithms": sorted(self.catalog.keys()),
            }

        spec = dict(self.catalog[matched_key])
        bench = [
            r for r in self.load_benchmarks().get("results", [])
            if r["algorithm"] == matched_key
        ]

        scale = spec.get("security_scale", "")
        cat = spec.get("category", "")
        if scale == "shor_vulnerable":
            quantum_status = "VULNERABLE_TO_SHOR_THEORETICAL"
            if cat == "signature":
                threat_type = "SIGNATURE_FORGERY_RISK (not HNDL)"
                hndl_risk = "NOT_APPLICABLE"
                urgency = "CRITICAL" if data_lifetime_years >= 10 else ("HIGH" if data_lifetime_years >= 5 else "MEDIUM")
            else:
                threat_type = "CONFIDENTIALITY_HNDL_RISK"
                hndl_risk = "HIGH" if data_lifetime_years >= 7 else ("MEDIUM" if data_lifetime_years >= 3 else "LOW")
                urgency = "CRITICAL" if data_lifetime_years >= 10 else ("HIGH" if data_lifetime_years >= 5 else "MEDIUM")
        elif scale == "grover_quadratic":
            g = int(spec.get("grover_security_bits") or 0)
            threat_type = "SYMMETRIC_OR_HASH_GROVER"
            if g < 112:
                quantum_status = "WEAKENED_BY_GROVER_THEORETICAL"
                hndl_risk = "NOT_APPLICABLE"
                urgency = "MEDIUM" if g < 80 else "LOW"
            else:
                quantum_status = "QUANTUM_RESISTANT_GROVER_MARGIN"
                hndl_risk = "NOT_APPLICABLE"
                urgency = "MAINTAIN"
        else:
            threat_type = f"NIST_PQC_CATEGORY_{spec.get('nist_pqc_level', 0)}"
            quantum_status = "QUANTUM_RESISTANT_ASSUMPTION"
            hndl_risk = "MINIMAL" if cat != "signature" else "NOT_APPLICABLE"
            urgency = "MAINTAIN"

        return {
            "found": True,
            "decision_type": "DETERMINISTIC_CRYPTOGRAPHIC_RULE",
            "specification": spec,
            "assessment": {
                "threat_type": threat_type,
                "security_scale": scale,
                "nist_pqc_category": spec.get("nist_pqc_level") if scale == "nist_pqc_category" else None,
                "grover_residual_bits": spec.get("grover_security_bits") if scale == "grover_quadratic" else None,
                "quantum_exposure_status": quantum_status,
                "observed_real_world_quantum_attack": False,
                "hndl_exposure_at_lifetime": hndl_risk,
                "data_lifetime_years": data_lifetime_years,
                "migration_urgency": urgency,
                "recommended_replacement": spec["recommended_replacement"],
                "nist_ir8547_note": (
                    "NIST IR 8547 (final, October 2026) sets deprecation of quantum-vulnerable "
                    "public-key algorithms after 2030 and disallowance after 2035."
                    if spec["deprecated_by_2030_nist_ir8547"]
                    else "Not targeted for deprecation under NIST IR 8547 (October 2026) quantum-vulnerable asymmetric schedule."
                ),
            },
            "measured_benchmarks": bench,
            "scientific_disclaimer": (
                "Theoretical quantum resistance relies on hardness assumptions (e.g., Module-LWE/SIS "
                "or hash security) and does not guarantee absence of future cryptanalytic breakthroughs. "
                "NIST PQC security categories (1-5) are reported separately from Grover-adjusted symmetric bits."
            ),
        }

    def compare_algorithms(self, algorithm_names: List[str], category: Optional[str] = None) -> Dict[str, Any]:
        bench = self.load_benchmarks().get("results", [])
        rows = []
        for r in bench:
            if algorithm_names and r["algorithm"] not in algorithm_names:
                continue
            if category and r["category"] != category:
                continue
            spec = self.catalog.get(r["algorithm"], {})
            merged = dict(r)
            for k in list(merged.keys()):
                if k.endswith("_samples_us"):
                    merged.pop(k, None)
            merged["nist_pqc_level"] = spec.get("nist_pqc_level", 0)
            merged["security_scale"] = spec.get("security_scale", "unknown")
            merged["grover_security_bits"] = spec.get("grover_security_bits")
            merged["quantum_security_bits_theory"] = spec.get("quantum_security_bits_theory")
            merged["threat_model"] = spec.get("threat_model", "Unknown")
            rows.append(merged)
        return {
            "openssl_version": self.load_benchmarks().get("openssl_version", "unavailable"),
            "implementation_source": self.load_benchmarks().get("implementation_source", ""),
            "count": len(rows),
            "comparisons": rows,
        }
