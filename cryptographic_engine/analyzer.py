"""Cryptographic Algorithm Analyzer for PQLGM-AI.

Uses authoritative algorithm metadata from configs/crypto_catalog.json
and real OpenSSL 4.1.0 benchmark measurements. Clearly separates
standardized cryptographic facts from ML-based predictions.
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
        # Flexible lookup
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
        # Deterministic rule-based classification (distinct from ML)
        qbits = spec["quantum_security_bits_theory"]
        if qbits == 0:
            quantum_status = "VULNERABLE_TO_SHOR_THEORETICAL"
            hndl_risk = "HIGH" if data_lifetime_years >= 7 else ("MEDIUM" if data_lifetime_years >= 3 else "LOW")
            urgency = "CRITICAL" if data_lifetime_years >= 10 else ("HIGH" if data_lifetime_years >= 5 else "MEDIUM")
        elif qbits < 112:
            quantum_status = "WEAKENED_BY_GROVER_THEORETICAL"
            hndl_risk = "MEDIUM" if data_lifetime_years >= 10 else "LOW"
            urgency = "MEDIUM" if qbits < 80 else "LOW"
        else:
            quantum_status = "QUANTUM_RESISTANT_ASSUMPTION"
            hndl_risk = "MINIMAL"
            urgency = "MAINTAIN"

        return {
            "found": True,
            "decision_type": "DETERMINISTIC_CRYPTOGRAPHIC_RULE",
            "specification": spec,
            "assessment": {
                "quantum_exposure_status": quantum_status,
                "observed_real_world_quantum_attack": False,
                "hndl_exposure_at_lifetime": hndl_risk,
                "data_lifetime_years": data_lifetime_years,
                "migration_urgency": urgency,
                "recommended_replacement": spec["recommended_replacement"],
                "nist_ir8547_note": (
                    "NIST IR 8547 (initial public draft) plans deprecation of vulnerable "
                    "public-key algorithms by 2030 and disallowance by 2035."
                    if spec["deprecated_by_2030_nist_ir8547"]
                    else "Not targeted for deprecation under NIST IR 8547 quantum-vulnerable asymmetric schedule."
                ),
            },
            "measured_benchmarks": bench,
            "scientific_disclaimer": (
                "Theoretical quantum resistance relies on hardness assumptions (e.g., Module-LWE/SIS "
                "or hash security) and does not guarantee absence of future cryptanalytic breakthroughs."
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
            merged.pop("keygen_samples_us", None)
            merged.pop("encap_samples_us", None)
            merged.pop("decap_samples_us", None)
            merged.pop("sign_samples_us", None)
            merged.pop("verify_samples_us", None)
            merged.pop("hash_samples_us", None)
            merged["nist_pqc_level"] = spec.get("nist_pqc_level", 0)
            merged["quantum_security_bits_theory"] = spec.get("quantum_security_bits_theory", 0)
            merged["threat_model"] = spec.get("threat_model", "Unknown")
            rows.append(merged)
        return {
            "openssl_version": self.load_benchmarks().get("openssl_version", "unavailable"),
            "implementation_source": self.load_benchmarks().get("implementation_source", ""),
            "count": len(rows),
            "comparisons": rows,
        }
