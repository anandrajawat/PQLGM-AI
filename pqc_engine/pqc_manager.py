"""Post-Quantum & Classical Live Cryptographic Operations Manager.

Strictly delegates all cryptographic operations to maintained libraries:
- pqcrypto (PQClean C implementations for FIPS 203 ML-KEM, FIPS 204 ML-DSA, FIPS 205 SLH-DSA)
- cryptography (OpenSSL-backed RSA, ECDSA, Ed25519, AES-GCM, SHA-256, SHA3-256)

Never implements cryptographic primitives from scratch and never stores private keys.
"""
from __future__ import annotations

import hashlib
import importlib
import os
import time
from typing import Any, Dict

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, padding, rsa
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from pqcrypto import InvalidSignatureError

# pqcrypto 1.0.0 registers kem/sign submodules dynamically at runtime via C bindings.
ml_kem_512: Any = importlib.import_module("pqcrypto.kem.ml_kem_512")
ml_kem_768: Any = importlib.import_module("pqcrypto.kem.ml_kem_768")
ml_kem_1024: Any = importlib.import_module("pqcrypto.kem.ml_kem_1024")
ml_dsa_44: Any = importlib.import_module("pqcrypto.sign.ml_dsa_44")
ml_dsa_65: Any = importlib.import_module("pqcrypto.sign.ml_dsa_65")
ml_dsa_87: Any = importlib.import_module("pqcrypto.sign.ml_dsa_87")
slh_sha2_128f: Any = importlib.import_module("pqcrypto.sign.slh_dsa_sha2_128f")
slh_shake_128f: Any = importlib.import_module("pqcrypto.sign.slh_dsa_shake_128f")

KEM_MODULES = {
    "ML-KEM-512": ml_kem_512,
    "ML-KEM-768": ml_kem_768,
    "ML-KEM-1024": ml_kem_1024,
}

PQC_SIGN_MODULES = {
    "ML-DSA-44": ml_dsa_44,
    "ML-DSA-65": ml_dsa_65,
    "ML-DSA-87": ml_dsa_87,
    "SLH-DSA-SHA2-128f": slh_sha2_128f,
    "SLH-DSA-SHAKE-128f": slh_shake_128f,
}


class PQCManager:
    """Executes verified ephemeral cryptographic operations for benchmarking and demos."""

    def benchmark_pqcrypto_kem(self, algorithm: str, iterations: int = 25) -> Dict[str, Any]:
        if algorithm not in KEM_MODULES:
            raise ValueError(f"Unsupported pqcrypto KEM: {algorithm}")
        mod = KEM_MODULES[algorithm]
        kg_us, enc_us, dec_us = [], [], []
        pub_sz = priv_sz = ct_sz = ss_sz = 0
        all_ok = True

        for _ in range(iterations):
            t0 = time.perf_counter_ns()
            pk, sk = mod.keygen()
            t1 = time.perf_counter_ns()
            ct, ss1 = mod.encaps(pk)
            t2 = time.perf_counter_ns()
            ss2 = mod.decaps(sk, ct)
            t3 = time.perf_counter_ns()

            if ss1 != ss2:
                all_ok = False
            kg_us.append((t1 - t0) / 1e3)
            enc_us.append((t2 - t1) / 1e3)
            dec_us.append((t3 - t2) / 1e3)
            pub_sz, priv_sz, ct_sz, ss_sz = len(pk), len(sk), len(ct), len(ss1)
            del sk, ss1, ss2  # discard ephemeral secrets immediately

        return {
            "algorithm": algorithm,
            "backend": "pqcrypto (PQClean C)",
            "iterations": iterations,
            "verified": all_ok,
            "pub_key_bytes": pub_sz,
            "priv_key_bytes": priv_sz,
            "ciphertext_bytes": ct_sz,
            "shared_secret_bytes": ss_sz,
            "keygen_mean_us": round(sum(kg_us) / len(kg_us), 3),
            "encap_mean_us": round(sum(enc_us) / len(enc_us), 3),
            "decap_mean_us": round(sum(dec_us) / len(dec_us), 3),
        }

    def sign_and_verify_ephemeral(self, algorithm: str, message: bytes) -> Dict[str, Any]:
        """Signs and verifies a message using ephemeral keys (never persists private key)."""
        t0 = time.perf_counter_ns()
        if algorithm in PQC_SIGN_MODULES:
            mod = PQC_SIGN_MODULES[algorithm]
            pk, sk = mod.keygen()
            t1 = time.perf_counter_ns()
            sig = mod.sign(sk, message)
            t2 = time.perf_counter_ns()
            try:
                mod.verify(pk, message, sig)
                verified = True
            except InvalidSignatureError:
                verified = False
            t3 = time.perf_counter_ns()
            res = {
                "algorithm": algorithm,
                "backend": "pqcrypto (PQClean C)",
                "is_pqc": True,
                "pub_key_bytes": len(pk),
                "priv_key_bytes": len(sk),
                "signature_bytes": len(sig),
                "verified": bool(verified),
                "keygen_us": round((t1 - t0) / 1e3, 3),
                "sign_us": round((t2 - t1) / 1e3, 3),
                "verify_us": round((t3 - t2) / 1e3, 3),
                "message_sha256": hashlib.sha256(message).hexdigest(),
            }
            del sk
            return res

        if algorithm == "Ed25519":
            sk = ed25519.Ed25519PrivateKey.generate()
            pk = sk.public_key()
            t1 = time.perf_counter_ns()
            sig = sk.sign(message)
            t2 = time.perf_counter_ns()
            pk.verify(sig, message)
            t3 = time.perf_counter_ns()
            return {
                "algorithm": algorithm,
                "backend": "cryptography (OpenSSL)",
                "is_pqc": False,
                "pub_key_bytes": len(pk.public_bytes_raw()),
                "priv_key_bytes": 32,
                "signature_bytes": len(sig),
                "verified": True,
                "keygen_us": round((t1 - t0) / 1e3, 3),
                "sign_us": round((t2 - t1) / 1e3, 3),
                "verify_us": round((t3 - t2) / 1e3, 3),
                "message_sha256": hashlib.sha256(message).hexdigest(),
            }

        if algorithm in ("ECDSA-P256", "ECDSA-secp256k1"):
            curve = ec.SECP256R1() if algorithm == "ECDSA-P256" else ec.SECP256K1()
            sk = ec.generate_private_key(curve)
            pk = sk.public_key()
            t1 = time.perf_counter_ns()
            sig = sk.sign(message, ec.ECDSA(hashes.SHA256()))
            t2 = time.perf_counter_ns()
            pk.verify(sig, message, ec.ECDSA(hashes.SHA256()))
            t3 = time.perf_counter_ns()
            return {
                "algorithm": algorithm,
                "backend": "cryptography (OpenSSL)",
                "is_pqc": False,
                "pub_key_bytes": 65,
                "priv_key_bytes": 32,
                "signature_bytes": len(sig),
                "verified": True,
                "keygen_us": round((t1 - t0) / 1e3, 3),
                "sign_us": round((t2 - t1) / 1e3, 3),
                "verify_us": round((t3 - t2) / 1e3, 3),
                "message_sha256": hashlib.sha256(message).hexdigest(),
            }

        if algorithm == "RSA-2048":
            sk = rsa.generate_private_key(public_exponent=65537, key_size=2048)
            pk = sk.public_key()
            t1 = time.perf_counter_ns()
            sig = sk.sign(
                message,
                padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.MAX_LENGTH),
                hashes.SHA256(),
            )
            t2 = time.perf_counter_ns()
            pk.verify(
                sig,
                message,
                padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.MAX_LENGTH),
                hashes.SHA256(),
            )
            t3 = time.perf_counter_ns()
            return {
                "algorithm": algorithm,
                "backend": "cryptography (OpenSSL)",
                "is_pqc": False,
                "pub_key_bytes": 294,
                "priv_key_bytes": 1218,
                "signature_bytes": len(sig),
                "verified": True,
                "keygen_us": round((t1 - t0) / 1e3, 3),
                "sign_us": round((t2 - t1) / 1e3, 3),
                "verify_us": round((t3 - t2) / 1e3, 3),
                "message_sha256": hashlib.sha256(message).hexdigest(),
            }

        raise ValueError(f"Unsupported signing algorithm: {algorithm}")

    def hybrid_sign_and_verify(
        self, classical_alg: str, pqc_alg: str, message: bytes
    ) -> Dict[str, Any]:
        """Concatenated dual-signature demonstration (requires both signatures to verify).

        Security assumption: EUF-CMA security holds under the non-separable combiner
        requirement when at least one component signature scheme remains unforgeable
        and both bind the exact domain-separated message digest.
        """
        domain_tag = f"PQLGM-AI-HYBRID-V1|{classical_alg}|{pqc_alg}|".encode("utf-8")
        tagged_msg = domain_tag + hashlib.sha256(message).digest()
        c_res = self.sign_and_verify_ephemeral(classical_alg, tagged_msg)
        p_res = self.sign_and_verify_ephemeral(pqc_alg, tagged_msg)
        return {
            "mode": "composite_domain_separated_dual_signature",
            "classical_component": classical_alg,
            "pqc_component": pqc_alg,
            "verified": bool(c_res["verified"] and p_res["verified"]),
            "combined_pub_key_bytes": c_res["pub_key_bytes"] + p_res["pub_key_bytes"],
            "combined_signature_bytes": c_res["signature_bytes"] + p_res["signature_bytes"],
            "total_keygen_us": round(c_res["keygen_us"] + p_res["keygen_us"], 3),
            "total_sign_us": round(c_res["sign_us"] + p_res["sign_us"], 3),
            "total_verify_us": round(c_res["verify_us"] + p_res["verify_us"], 3),
            "protocol_compatibility_note": (
                "Composite signatures increase payload sizes and require verifiers "
                "to enforce BOTH checks (logical AND) with domain separation. Merely "
                "attaching two algorithms without binding the message context does not "
                "automatically guarantee hybrid security."
            ),
        }

    def hybrid_kem_aead_roundtrip(self, payload: bytes) -> Dict[str, Any]:
        """Demonstrates ephemeral ML-KEM-768 + AES-256-GCM hybrid encryption."""
        t0 = time.perf_counter_ns()
        pk, sk = ml_kem_768.keygen()
        ct_kem, ss_enc = ml_kem_768.encaps(pk)
        nonce = os.urandom(12)
        aead_ct = AESGCM(ss_enc).encrypt(nonce, payload, b"PQLGM-AI-MLKEM768-AES256GCM")
        ss_dec = ml_kem_768.decaps(sk, ct_kem)
        recovered = AESGCM(ss_dec).decrypt(nonce, aead_ct, b"PQLGM-AI-MLKEM768-AES256GCM")
        t1 = time.perf_counter_ns()
        ok = recovered == payload
        del sk, ss_enc, ss_dec
        return {
            "scheme": "ML-KEM-768 + AES-256-GCM",
            "verified": ok,
            "kem_ciphertext_bytes": len(ct_kem),
            "aead_ciphertext_bytes": len(aead_ct),
            "total_roundtrip_us": round((t1 - t0) / 1e3, 3),
        }
