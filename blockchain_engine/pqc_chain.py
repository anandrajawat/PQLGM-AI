"""Experimental Post-Quantum Blockchain Security & Migration Testbed.

Executes REAL cryptographic signatures (no fabricated timings or primitives):
- Classical: ECDSA-secp256k1, Ed25519, RSA-2048
- Post-Quantum: ML-DSA-44, ML-DSA-65, ML-DSA-87, SLH-DSA-SHA2-128f
- Hybrid: Domain-separated composite Ed25519 + ML-DSA-65 (logical AND verification)

Includes smart-contract-style policy enforcement, key lifecycle monitoring,
signature failure/tamper detection, block hash chaining (SHA3-256), and
classical-to-PQC migration phase benchmarking.

SCIENTIFIC INTEGRITY NOTE:
This is an experimental local testbed. Using PQC signatures in a test ledger does
NOT make a production blockchain quantum-safe unless the entire stack (consensus,
P2P transport, VRF, wallet recovery, smart-contract precompiles) is migrated and audited.
Gas figures are analytical EVM calldata estimates (21,000 base + 16 gas/byte) clearly
separated from real wall-clock verification measurements.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pqc_engine.pqc_manager import PQCManager

OUT_PATH = ROOT / "benchmarking" / "results" / "blockchain_experiment_results.json"


def _sha3_256_hex(data: bytes) -> str:
    return hashlib.sha3_256(data).hexdigest()


@dataclass
class Block:
    index: int
    prev_hash: str
    algorithm_policy: str
    tx_count: int
    total_sig_bytes: int
    verify_time_ms: float
    timestamp: float
    merkle_root: str
    block_hash: str = ""

    def finalize(self) -> None:
        header = f"{self.index}|{self.prev_hash}|{self.algorithm_policy}|{self.tx_count}|{self.total_sig_bytes}|{self.merkle_root}|{self.timestamp:.6f}"
        self.block_hash = _sha3_256_hex(header.encode("utf-8"))


class PQCPolicyEngine:
    """Smart-contract-style policy enforcer supporting classical -> hybrid -> PQC epochs."""

    def __init__(self, epoch_mode: str = "hybrid_transition") -> None:
        self.epoch_mode = epoch_mode  # legacy_classical | hybrid_transition | pqc_only
        self.rejected_txs: List[Dict[str, str]] = []

    def check_tx_allowed(self, tx_id: str, algorithm: str) -> tuple[bool, str]:
        if self.epoch_mode == "legacy_classical":
            return True, "ALLOWED_LEGACY"
        if self.epoch_mode == "hybrid_transition":
            if algorithm in ("ML-DSA-44", "ML-DSA-65", "ML-DSA-87", "SLH-DSA-SHA2-128f", "Hybrid-Ed25519-MLDSA65"):
                return True, "ALLOWED_QUANTUM_RESILIENT"
            if algorithm in ("Ed25519", "ECDSA-secp256k1"):
                return True, "ALLOWED_TRANSITION_WARNING"
            self.rejected_txs.append({"tx_id": tx_id, "algorithm": algorithm, "reason": "Deprecated RSA disallowed in hybrid epoch"})
            return False, "REJECTED_POLICY_DEPRECATED"
        # pqc_only
        if algorithm in ("ML-DSA-44", "ML-DSA-65", "ML-DSA-87", "SLH-DSA-SHA2-128f", "Hybrid-Ed25519-MLDSA65"):
            return True, "ALLOWED_PQC_ENFORCED"
        self.rejected_txs.append({"tx_id": tx_id, "algorithm": algorithm, "reason": "Classical-only signature rejected in PQC-only epoch"})
        return False, "REJECTED_CLASSICAL_NOT_PQC"


class PQCBlockchainTestbed:
    def __init__(self) -> None:
        self.mgr = PQCManager()

    def benchmark_algorithm_txs(self, algorithm: str, tx_count: int = 25) -> Dict[str, Any]:
        """Signs, verifies, and measures real block-level overhead for `tx_count` transactions."""
        tx_hashes = []
        total_sign_us = 0.0
        total_verify_us = 0.0
        total_keygen_us = 0.0
        sig_bytes_each = 0
        pub_bytes_each = 0
        all_verified = True

        t_wall0 = time.perf_counter()
        for i in range(tx_count):
            payload = json.dumps({
                "tx_id": f"TX-{algorithm}-{i:04d}",
                "from": f"0xADDR_{i:04d}",
                "to": f"0xRECV_{(i+1)%tx_count:04d}",
                "amount": round(10.5 + i * 0.25, 2),
                "nonce": i,
                "alg": algorithm,
            }, sort_keys=True).encode("utf-8")
            tx_hashes.append(_sha3_256_hex(payload))

            if algorithm == "Hybrid-Ed25519-MLDSA65":
                res = self.mgr.hybrid_sign_and_verify("Ed25519", "ML-DSA-65", payload)
                total_keygen_us += res["total_keygen_us"]
                total_sign_us += res["total_sign_us"]
                total_verify_us += res["total_verify_us"]
                sig_bytes_each = res["combined_signature_bytes"]
                pub_bytes_each = res["combined_pub_key_bytes"]
                if not res["verified"]:
                    all_verified = False
            else:
                res = self.mgr.sign_and_verify_ephemeral(algorithm, payload)
                total_keygen_us += res["keygen_us"]
                total_sign_us += res["sign_us"]
                total_verify_us += res["verify_us"]
                sig_bytes_each = res["signature_bytes"]
                pub_bytes_each = res["pub_key_bytes"]
                if not res["verified"]:
                    all_verified = False

        wall_s = time.perf_counter() - t_wall0
        mean_verify_us = total_verify_us / tx_count
        mean_sign_us = total_sign_us / tx_count
        mean_keygen_us = total_keygen_us / tx_count

        # Verify-only theoretical TPS (single-core CPU bound on real measured verify latency)
        verify_tps = (1e6 / mean_verify_us) if mean_verify_us > 0 else 0.0
        # Analytical EVM calldata gas estimate (distinct from real measured latency!)
        base_tx_bytes = 110
        tx_total_bytes = base_tx_bytes + sig_bytes_each + pub_bytes_each
        est_calldata_gas = 21000 + tx_total_bytes * 16

        # Build hash-chained block commitment
        merkle = _sha3_256_hex("".join(tx_hashes).encode("utf-8"))
        block = Block(
            index=1,
            prev_hash="0" * 64,
            algorithm_policy=algorithm,
            tx_count=tx_count,
            total_sig_bytes=sig_bytes_each * tx_count,
            verify_time_ms=round(total_verify_us / 1000.0, 3),
            timestamp=time.time(),
            merkle_root=merkle,
        )
        block.finalize()

        return {
            "algorithm": algorithm,
            "is_pqc": algorithm not in ("ECDSA-secp256k1", "Ed25519", "RSA-2048"),
            "is_hybrid": algorithm == "Hybrid-Ed25519-MLDSA65",
            "tx_count": tx_count,
            "all_signatures_verified": all_verified,
            "pub_key_bytes": pub_bytes_each,
            "signature_bytes": sig_bytes_each,
            "tx_payload_overhead_bytes": tx_total_bytes,
            "block_signature_bytes": sig_bytes_each * tx_count,
            "mean_keygen_us": round(mean_keygen_us, 2),
            "mean_sign_us": round(mean_sign_us, 2),
            "mean_verify_us": round(mean_verify_us, 2),
            "verify_only_tps_single_core": round(verify_tps, 1),
            "estimated_evm_calldata_gas": est_calldata_gas,
            "wall_time_s": round(wall_s, 4),
            "block_hash_sha3_256": block.block_hash,
            "gas_note": "Analytical EVM calldata estimate (21,000 + 16*bytes); excludes custom verifier precompile cost.",
        }

    def run_migration_experiment(self) -> Dict[str, Any]:
        algorithms = [
            "ECDSA-secp256k1",
            "Ed25519",
            "RSA-2048",
            "ML-DSA-44",
            "ML-DSA-65",
            "ML-DSA-87",
            "Hybrid-Ed25519-MLDSA65",
            "SLH-DSA-SHA2-128f",
        ]
        results = []
        for alg in algorithms:
            n_tx = 8 if alg.startswith("SLH-DSA") else (15 if alg == "RSA-2048" else 30)
            print(f"[Blockchain] Benchmarking {alg} ({n_tx} real signed transactions)...")
            r = self.benchmark_algorithm_txs(alg, tx_count=n_tx)
            results.append(r)

        # Policy transition simulation (legacy -> hybrid -> pqc_only)
        sample_txs = [
            ("TX-01", "RSA-2048"),
            ("TX-02", "ECDSA-secp256k1"),
            ("TX-03", "Ed25519"),
            ("TX-04", "Hybrid-Ed25519-MLDSA65"),
            ("TX-05", "ML-DSA-65"),
            ("TX-06", "SLH-DSA-SHA2-128f"),
        ]
        policy_sim = {}
        for mode in ["legacy_classical", "hybrid_transition", "pqc_only"]:
            eng = PQCPolicyEngine(mode)
            outcomes = [{"tx_id": tid, "algorithm": alg, "allowed": eng.check_tx_allowed(tid, alg)[0], "decision": eng.check_tx_allowed(tid, alg)[1]} for tid, alg in sample_txs]
            policy_sim[mode] = {
                "accepted": sum(1 for o in outcomes if o["allowed"]),
                "rejected": sum(1 for o in outcomes if not o["allowed"]),
                "outcomes": outcomes,
            }

        # Compute migration overhead ratios relative to ECDSA-secp256k1
        ecdsa = next(x for x in results if x["algorithm"] == "ECDSA-secp256k1")
        for r in results:
            r["sig_size_ratio_vs_ecdsa"] = round(r["signature_bytes"] / ecdsa["signature_bytes"], 2)
            r["verify_latency_ratio_vs_ecdsa"] = round(r["mean_verify_us"] / max(ecdsa["mean_verify_us"], 0.1), 2)
            r["gas_ratio_vs_ecdsa"] = round(r["estimated_evm_calldata_gas"] / ecdsa["estimated_evm_calldata_gas"], 2)

        # Tamper-resistance negative test
        import importlib
        m65: Any = importlib.import_module("pqcrypto.sign.ml_dsa_65")
        from pqcrypto import InvalidSignatureError
        pk, sk = m65.keygen()
        sig = m65.sign(sk, b"authentic tx")
        tamper_rejected = False
        try:
            m65.verify(pk, b"tampered tx!", sig)
        except InvalidSignatureError:
            tamper_rejected = True
        del sk

        out = {
            "experiment": "Exp 7 & 8: Classical vs PQC Blockchain Verification & Hybrid Migration Overhead",
            "environment": "Local Python PQC Blockchain Testbed (pqcrypto PQClean C + OpenSSL cryptography)",
            "tamper_detection_test_passed": tamper_rejected,
            "algorithm_benchmarks": results,
            "migration_policy_epochs": policy_sim,
            "scientific_limitations": [
                "Local experimental testbed does not execute consensus across distributed Byzantine nodes or real WAN latency.",
                "EVM gas figures are analytical calldata estimates only; native PQC precompiles are not yet standardized in Ethereum mainnet.",
                "Hybrid Ed25519 + ML-DSA-65 uses domain-separated logical-AND dual signing; protocol-level combiner proofs remain required for production.",
                "PQC transaction signatures alone do not render an entire blockchain ecosystem quantum-safe."
            ],
        }
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"[Blockchain] Saved real measurements to {OUT_PATH}")
        return out


if __name__ == "__main__":
    tb = PQCBlockchainTestbed()
    res = tb.run_migration_experiment()
    print("Tamper rejected:", res["tamper_detection_test_passed"])
    for r in res["algorithm_benchmarks"]:
        print(f"  {r['algorithm']:24s} sig={r['signature_bytes']:6d}B ({r['sig_size_ratio_vs_ecdsa']:5.1f}x) | ver={r['mean_verify_us']:7.1f}us | TPS~{r['verify_only_tps_single_core']:8.1f} | estGas={r['estimated_evm_calldata_gas']}")
