"""Experimental Post-Quantum Blockchain Security & Migration Testbed (v2.0).

Executes REAL cryptographic signatures (no fabricated timings or primitives):
- Classical: ECDSA-secp256k1, Ed25519, RSA-2048
- Post-Quantum: ML-DSA-44, ML-DSA-65, ML-DSA-87, SLH-DSA-SHA2-128f
- Hybrid: Canonical PQLGM-HYB-SIG-V1 composite Ed25519 + ML-DSA-65 (fail-closed AND)

Mirrors the EXACT state-machine logic of `contracts/PQCGovernanceRegistry.sol`
(activationEpoch, deprecationEpoch, isApproved, isPostQuantum, isHybrid, EpochMode).
Includes negative security tests: tampered message, wrong public key, truncated/missing
hybrid component, algorithm downgrade, replay nonce rejection, and deprecated epoch rejection.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pqc_engine.pqc_manager import PQCManager

OUT_PATH = ROOT / "benchmarking" / "results" / "blockchain_experiment_results.json"


def _sha3_256_hex(data: bytes) -> str:
    return hashlib.sha3_256(data).hexdigest()


def _stats_us(arr: List[float]) -> Dict[str, float]:
    a = np.asarray(arr, dtype=np.float64)
    return {
        "mean_us": round(float(a.mean()), 2) if len(a) else 0.0,
        "median_us": round(float(np.median(a)), 2) if len(a) else 0.0,
        "std_us": round(float(np.std(a, ddof=1)), 2) if len(a) > 1 else 0.0,
        "p95_us": round(float(np.percentile(a, 95)), 2) if len(a) else 0.0,
        "p99_us": round(float(np.percentile(a, 99)), 2) if len(a) else 0.0,
    }


@dataclass
class AlgorithmPolicyRecord:
    name: str
    is_post_quantum: bool
    is_hybrid: bool
    is_approved: bool
    nist_level: int
    activation_epoch: int = 0
    deprecation_epoch: int = 0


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


DEFAULT_POLICIES: Dict[str, AlgorithmPolicyRecord] = {
    "RSA-2048": AlgorithmPolicyRecord("RSA-2048", False, False, True, 0, 0, 2026),
    "ECDSA-secp256k1": AlgorithmPolicyRecord("ECDSA-secp256k1", False, False, True, 0, 0, 2030),
    "Ed25519": AlgorithmPolicyRecord("Ed25519", False, False, True, 0, 0, 2030),
    "ML-DSA-44": AlgorithmPolicyRecord("ML-DSA-44", True, False, True, 2, 2024, 0),
    "ML-DSA-65": AlgorithmPolicyRecord("ML-DSA-65", True, False, True, 3, 2024, 0),
    "ML-DSA-87": AlgorithmPolicyRecord("ML-DSA-87", True, False, True, 5, 2024, 0),
    "SLH-DSA-SHA2-128f": AlgorithmPolicyRecord("SLH-DSA-SHA2-128f", True, False, True, 1, 2024, 0),
    "Hybrid-Ed25519-MLDSA65": AlgorithmPolicyRecord("Hybrid-Ed25519-MLDSA65", True, True, True, 3, 2024, 0),
}


class PQCPolicyEngine:
    """Exact Python mirror of `PQCGovernanceRegistry.sol` evaluateAlgorithmPolicy()."""

    def __init__(self, epoch_mode: str = "hybrid_transition", current_epoch: int = 2027) -> None:
        if epoch_mode not in ("legacy_classical", "hybrid_transition", "pqc_only"):
            raise ValueError(f"Invalid epoch_mode: {epoch_mode}")
        self.epoch_mode = epoch_mode
        self.current_epoch = current_epoch
        self.policies: Dict[str, AlgorithmPolicyRecord] = dict(DEFAULT_POLICIES)
        self.rejected_txs: List[Dict[str, str]] = []
        self.seen_nonces: Set[str] = set()

    def revoke_algorithm(self, algorithm: str) -> None:
        if algorithm in self.policies:
            rec = self.policies[algorithm]
            self.policies[algorithm] = AlgorithmPolicyRecord(
                rec.name, rec.is_post_quantum, rec.is_hybrid, False, rec.nist_level, rec.activation_epoch, rec.deprecation_epoch
            )

    def check_tx_allowed(self, tx_id: str, algorithm: str, nonce: Optional[str] = None, epoch: Optional[int] = None) -> tuple[bool, str]:
        ep = self.current_epoch if epoch is None else epoch
        if nonce is not None:
            key = f"{tx_id}:{nonce}"
            if key in self.seen_nonces:
                self.rejected_txs.append({"tx_id": tx_id, "algorithm": algorithm, "reason": "Replay nonce detected"})
                return False, "REJECTED_REPLAY_NONCE"
            self.seen_nonces.add(key)

        p = self.policies.get(algorithm)
        if p is None or not p.is_approved or (p.activation_epoch > 0 and ep < p.activation_epoch):
            self.rejected_txs.append({"tx_id": tx_id, "algorithm": algorithm, "reason": "Algorithm unapproved or not yet active"})
            return False, "REJECTED_UNAPPROVED"

        is_deprecated = (p.deprecation_epoch > 0 and ep >= p.deprecation_epoch)

        if self.epoch_mode == "legacy_classical":
            return True, "ALLOWED_LEGACY"

        if self.epoch_mode == "hybrid_transition":
            if is_deprecated:
                self.rejected_txs.append({"tx_id": tx_id, "algorithm": algorithm, "reason": f"Deprecated at epoch {p.deprecation_epoch}"})
                return False, "REJECTED_POLICY_DEPRECATED"
            if p.is_post_quantum or p.is_hybrid:
                return True, "ALLOWED_QUANTUM_RESILIENT"
            return True, "ALLOWED_TRANSITION_WARNING"

        # pqc_only
        if is_deprecated:
            self.rejected_txs.append({"tx_id": tx_id, "algorithm": algorithm, "reason": f"Deprecated at epoch {p.deprecation_epoch}"})
            return False, "REJECTED_POLICY_DEPRECATED"
        if p.is_post_quantum or p.is_hybrid:
            return True, "ALLOWED_PQC_ENFORCED"
        self.rejected_txs.append({"tx_id": tx_id, "algorithm": algorithm, "reason": "Classical-only signature rejected in PQC-only epoch"})
        return False, "REJECTED_CLASSICAL_NOT_PQC"


class PQCBlockchainTestbed:
    def __init__(self) -> None:
        self.mgr = PQCManager()

    def benchmark_algorithm_txs(self, algorithm: str, tx_count: int = 100) -> Dict[str, Any]:
        tx_hashes = []
        kg_list: List[float] = []
        sg_list: List[float] = []
        vr_list: List[float] = []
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
                res = self.mgr.hybrid_sign_composite_keygen_sign_verify(payload)
                kg_list.append(res["total_keygen_us"])
                sg_list.append(res["total_sign_us"])
                vr_list.append(res["total_verify_us"])
                sig_bytes_each = res["encoded_signature_bytes"]
                pub_bytes_each = res["combined_pub_key_bytes"]
                if not res["verified"]:
                    all_verified = False
            else:
                res = self.mgr.sign_and_verify_ephemeral(algorithm, payload)
                kg_list.append(res["keygen_us"])
                sg_list.append(res["sign_us"])
                vr_list.append(res["verify_us"])
                sig_bytes_each = res["signature_bytes"]
                pub_bytes_each = res["pub_key_bytes"]
                if not res["verified"]:
                    all_verified = False

        wall_s = time.perf_counter() - t_wall0
        skg, ssg, svr = _stats_us(kg_list), _stats_us(sg_list), _stats_us(vr_list)
        verify_tps = (1e6 / svr["mean_us"]) if svr["mean_us"] > 0 else 0.0

        base_tx_bytes = 110
        tx_total_bytes = base_tx_bytes + sig_bytes_each + pub_bytes_each
        est_calldata_gas = 21000 + tx_total_bytes * 16

        merkle = _sha3_256_hex("".join(tx_hashes).encode("utf-8"))
        block = Block(
            index=1,
            prev_hash="0" * 64,
            algorithm_policy=algorithm,
            tx_count=tx_count,
            total_sig_bytes=sig_bytes_each * tx_count,
            verify_time_ms=round(sum(vr_list) / 1000.0, 3),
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
            "mean_keygen_us": skg["mean_us"],
            "mean_sign_us": ssg["mean_us"],
            "mean_verify_us": svr["mean_us"],
            "keygen_stats": skg,
            "sign_stats": ssg,
            "verify_stats": svr,
            "verify_only_tps_single_core": round(verify_tps, 1),
            "estimated_evm_calldata_gas": est_calldata_gas,
            "wall_time_s": round(wall_s, 4),
            "block_hash_sha3_256": block.block_hash,
            "gas_note": "Analytical EVM calldata estimate (21,000 + 16*bytes); excludes custom verifier precompile cost.",
        }

    def run_security_negative_tests(self) -> Dict[str, bool]:
        """Executes fail-closed negative security checks."""
        from pqcrypto import InvalidSignatureError
        m65: Any = importlib.import_module("pqcrypto.sign.ml_dsa_65")
        from cryptography.hazmat.primitives.asymmetric import ed25519

        # 1. Tampered message rejected (ML-DSA-65)
        pk, sk = m65.keygen()
        sig = m65.sign(sk, b"authentic tx")
        tamper_rejected = False
        try:
            m65.verify(pk, b"tampered tx!", sig)
        except InvalidSignatureError:
            tamper_rejected = True

        # 2. Wrong public key rejected (ML-DSA-65)
        pk2, sk2 = m65.keygen()
        wrong_pk_rejected = False
        try:
            m65.verify(pk2, b"authentic tx", sig)
        except InvalidSignatureError:
            wrong_pk_rejected = True

        # 3. Hybrid composite truncated / missing component rejected
        from pqc_engine.pqc_manager import encode_composite_signature
        sk_e = ed25519.Ed25519PrivateKey.generate()
        pk_e = sk_e.public_key().public_bytes_raw()
        msg = b"hybrid-security-test"
        dm = b"PQLGM-HYB-SIG-V1|Ed25519|ML-DSA-65|" + hashlib.sha3_256(msg).digest()
        sig_e = sk_e.sign(dm)
        sig_p = m65.sign(sk, dm)
        good_comp = encode_composite_signature("Ed25519", "ML-DSA-65", sig_e, sig_p)
        comp_valid = self.mgr.verify_composite_signature(pk_e, pk, msg, good_comp)
        comp_trunc_rejected = not self.mgr.verify_composite_signature(pk_e, pk, msg, good_comp[:-10])
        bad_missing = encode_composite_signature("Ed25519", "ML-DSA-65", sig_e, b"")
        comp_missing_rejected = not self.mgr.verify_composite_signature(pk_e, pk, msg, bad_missing)
        bad_single_flip = good_comp[:-1] + bytes([good_comp[-1] ^ 0xFF])
        comp_flip_rejected = not self.mgr.verify_composite_signature(pk_e, pk, msg, bad_single_flip)

        # 4. Replay & downgrade & unknown algorithm rejected
        pol = PQCPolicyEngine("pqc_only", current_epoch=2027)
        replay_ok1, _ = pol.check_tx_allowed("TX-R", "ML-DSA-65", nonce="n1")
        replay_ok2, r_code = pol.check_tx_allowed("TX-R", "ML-DSA-65", nonce="n1")
        downgrade_ok, _ = pol.check_tx_allowed("TX-D", "RSA-2048")
        unknown_ok, _ = pol.check_tx_allowed("TX-U", "FAKE-ALG-999")

        del sk, sk2
        return {
            "mldsa65_tamper_rejected": tamper_rejected,
            "mldsa65_wrong_pubkey_rejected": wrong_pk_rejected,
            "hybrid_composite_valid_accepted": comp_valid,
            "hybrid_composite_truncated_rejected": comp_trunc_rejected,
            "hybrid_composite_missing_component_rejected": comp_missing_rejected,
            "hybrid_composite_single_bitflip_rejected": comp_flip_rejected,
            "policy_replay_rejected": replay_ok1 and (not replay_ok2) and r_code == "REJECTED_REPLAY_NONCE",
            "policy_downgrade_rejected": not downgrade_ok,
            "policy_unknown_alg_rejected": not unknown_ok,
        }

    def run_migration_experiment(self) -> Dict[str, Any]:
        algorithms = [
            ("ECDSA-secp256k1", 100),
            ("Ed25519", 100),
            ("RSA-2048", 30),
            ("ML-DSA-44", 100),
            ("ML-DSA-65", 100),
            ("ML-DSA-87", 100),
            ("Hybrid-Ed25519-MLDSA65", 100),
            ("SLH-DSA-SHA2-128f", 20),
        ]
        results = []
        for alg, n_tx in algorithms:
            print(f"[Blockchain] Benchmarking {alg} ({n_tx} real signed transactions)...")
            results.append(self.benchmark_algorithm_txs(alg, tx_count=n_tx))

        # Policy transition simulation (exact parity with PQCGovernanceRegistry.sol)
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
            eng = PQCPolicyEngine(mode, current_epoch=2027)
            outcomes = []
            for tid, alg in sample_txs:
                allowed, dec = eng.check_tx_allowed(tid, alg)
                outcomes.append({"tx_id": tid, "algorithm": alg, "allowed": allowed, "decision": dec})
            policy_sim[mode] = {
                "current_epoch": 2027,
                "accepted": sum(1 for o in outcomes if o["allowed"]),
                "rejected": sum(1 for o in outcomes if not o["allowed"]),
                "outcomes": outcomes,
            }

        ecdsa = next(x for x in results if x["algorithm"] == "ECDSA-secp256k1")
        for r in results:
            r["sig_size_ratio_vs_ecdsa"] = round(r["signature_bytes"] / ecdsa["signature_bytes"], 2)
            r["verify_latency_ratio_vs_ecdsa"] = round(r["mean_verify_us"] / max(ecdsa["mean_verify_us"], 0.1), 2)
            r["gas_ratio_vs_ecdsa"] = round(r["estimated_evm_calldata_gas"] / ecdsa["estimated_evm_calldata_gas"], 2)

        neg_tests = self.run_security_negative_tests()

        out = {
            "experiment": "Exp 7 & 8 / EXP-16: Classical vs PQC vs Hybrid Blockchain Verification & Policy Parity",
            "environment": "Local Python PQC Blockchain Testbed (pqcrypto 1.0.0 PQClean C + OpenSSL cryptography 50.0.2)",
            "solidity_parity_note": "PQCPolicyEngine mirrors PQCGovernanceRegistry.sol evaluateAlgorithmPolicy(). EVM keccak256 is distinct from NIST SHA3-256.",
            "tamper_detection_test_passed": all(neg_tests.values()),
            "security_negative_tests": neg_tests,
            "algorithm_benchmarks": results,
            "migration_policy_epochs": policy_sim,
            "scientific_limitations": [
                "Local experimental testbed does not execute Byzantine consensus across distributed WAN nodes.",
                "EVM gas figures are analytical calldata estimates (21,000 + 16*bytes); native PQC precompiles are excluded.",
                "PQCGovernanceRegistry.sol is an unaudited reference contract; policy registration does not make an ECDSA/BLS chain quantum-safe.",
                "SLH-DSA-SHA2-128f uses n=20 transactions due to ~4ms signing latency; RSA-2048 uses n=30 due to ~35ms keygen latency.",
            ],
        }
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"[Blockchain] Saved real measurements to {OUT_PATH}")
        return out


if __name__ == "__main__":
    tb = PQCBlockchainTestbed()
    res = tb.run_migration_experiment()
    print("All negative security tests passed:", res["tamper_detection_test_passed"])
    for r in res["algorithm_benchmarks"]:
        print(f"  {r['algorithm']:24s} n={r['tx_count']:3d} sig={r['signature_bytes']:6d}B ({r['sig_size_ratio_vs_ecdsa']:5.1f}x) | ver={r['mean_verify_us']:7.1f}us (p95={r['verify_stats']['p95_us']:6.1f}) | TPS~{r['verify_only_tps_single_core']:8.1f}")
    for mode, d in res["migration_policy_epochs"].items():
        print(f"  Epoch {mode:18s}: accepted={d['accepted']}/6 rejected={d['rejected']}/6")
