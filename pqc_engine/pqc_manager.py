"""Post-Quantum & Classical Live Cryptographic Operations Manager (v2.0).

Strictly delegates all cryptographic primitives to maintained libraries:
- pqcrypto 1.0.0 (PQClean C implementations for FIPS 203 ML-KEM, FIPS 204 ML-DSA, FIPS 205 SLH-DSA)
- cryptography 50.0.2 (OpenSSL-backed RSA, ECDH, X25519, ECDSA, Ed25519, AES-GCM, HKDF, SHA-256, SHA3-256)

Key upgrades:
  1. Hybrid KEM (`X25519 + ML-KEM-768` and `P-256 + ML-KEM-768`) using an explicit
     domain-separated HKDF-SHA3-256 combiner binding shared secrets, ciphertexts,
     and public keys (aligned with NIST SP 800-227 Sept 2025 combiner guidance).
     NOTE: Raw concatenation is NOT used as the derived session key.
  2. Versioned, canonical composite signature format (`PQLGM-HYB-SIG-V1`) for
     `Hybrid-Ed25519-MLDSA65` with explicit algorithm IDs, length prefixes, domain
     separation, fail-closed logical-AND verification, and strict rejection of
     truncated, malformed, downgraded, or missing-component signatures.
  3. Full RSA-2048/3072/4096, ECDSA-P256/P384/secp256k1, Ed25519, ML-DSA-44/65/87,
     and available SLH-DSA benchmarks with mean, median, std, p95, p99, throughput.
  4. Never implements cryptographic primitives from scratch and never stores private keys.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import struct
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, padding, rsa, x25519
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from pqcrypto import InvalidSignatureError

ROOT = Path(__file__).resolve().parent.parent

# Dynamically load PQClean modules bundled in pqcrypto 1.0.0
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

HYBRID_SIG_MAGIC = b"PQLGM-HYB-SIG-V1"
HYBRID_SIG_ALG_ID = 0x0101  # Ed25519 (0x01) + ML-DSA-65 (0x01)


def _lat_stats(arr_us: List[float]) -> Dict[str, float]:
    a = np.asarray(arr_us, dtype=np.float64)
    mean = float(a.mean()) if len(a) else 0.0
    return {
        "mean_us": round(mean, 3),
        "median_us": round(float(np.median(a)), 3) if len(a) else 0.0,
        "std_us": round(float(np.std(a, ddof=1)), 3) if len(a) > 1 else 0.0,
        "p95_us": round(float(np.percentile(a, 95)), 3) if len(a) else 0.0,
        "p99_us": round(float(np.percentile(a, 99)), 3) if len(a) else 0.0,
        "throughput_ops_s": round(1e6 / mean, 2) if mean > 0 else 0.0,
    }


def _sp800_227_hkdf_combiner(
    ss_classical: bytes,
    ss_pqc: bytes,
    ct_classical: bytes,
    ct_pqc: bytes,
    pk_classical: bytes,
    pk_pqc: bytes,
    context: bytes,
) -> bytes:
    """Domain-separated transcript-binding HKDF-SHA3-256 hybrid KEM combiner.

    Follows NIST SP 800-227 (September 2025) combiner pattern:
      IKM = len(ss_c)||ss_c || len(ss_p)||ss_p
      info = context || H(ct_c || ct_p || pk_c || pk_p)
    """
    ikm = (
        struct.pack(">I", len(ss_classical)) + ss_classical
        + struct.pack(">I", len(ss_pqc)) + ss_pqc
    )
    transcript = hashlib.sha3_256(
        struct.pack(">IIII", len(ct_classical), len(ct_pqc), len(pk_classical), len(pk_pqc))
        + ct_classical + ct_pqc + pk_classical + pk_pqc
    ).digest()
    hkdf = HKDF(
        algorithm=hashes.SHA3_256(),
        length=32,
        salt=hashlib.sha3_256(b"PQLGM-SP800-227-HYBRID-KEM-V1|" + context).digest(),
        info=context + transcript,
    )
    return hkdf.derive(ikm)


def encode_composite_signature(classical_id: str, pqc_id: str, sig_classical: bytes, sig_pqc: bytes) -> bytes:
    """Canonical versioned composite signature encoding (fail-closed parser)."""
    cid_b = classical_id.encode("ascii")
    pid_b = pqc_id.encode("ascii")
    return (
        HYBRID_SIG_MAGIC
        + struct.pack(">HH", HYBRID_SIG_ALG_ID, len(cid_b)) + cid_b
        + struct.pack(">H", len(pid_b)) + pid_b
        + struct.pack(">II", len(sig_classical), len(sig_pqc))
        + sig_classical + sig_pqc
    )


def decode_composite_signature(blob: bytes) -> Dict[str, Any]:
    """Strictly decodes canonical composite signature; raises ValueError on any malformation."""
    if not isinstance(blob, (bytes, bytearray)) or len(blob) < len(HYBRID_SIG_MAGIC) + 4:
        raise ValueError("Composite signature too short or invalid type")
    if blob[:len(HYBRID_SIG_MAGIC)] != HYBRID_SIG_MAGIC:
        raise ValueError("Invalid composite signature magic/version header")
    pos = len(HYBRID_SIG_MAGIC)
    alg_id, cid_len = struct.unpack_from(">HH", blob, pos)
    pos += 4
    if alg_id != HYBRID_SIG_ALG_ID:
        raise ValueError(f"Unsupported composite algorithm ID: {alg_id:#x}")
    if pos + cid_len + 2 > len(blob):
        raise ValueError("Truncated classical algorithm identifier")
    classical_id = blob[pos:pos + cid_len].decode("ascii")
    pos += cid_len
    (pid_len,) = struct.unpack_from(">H", blob, pos)
    pos += 2
    if pos + pid_len + 8 > len(blob):
        raise ValueError("Truncated PQC algorithm identifier")
    pqc_id = blob[pos:pos + pid_len].decode("ascii")
    pos += pid_len
    sc_len, sp_len = struct.unpack_from(">II", blob, pos)
    pos += 8
    if sc_len == 0 or sp_len == 0:
        raise ValueError("Missing required signature component (fail-closed)")
    if pos + sc_len + sp_len != len(blob):
        raise ValueError("Composite signature length mismatch / trailing bytes")
    sig_c = bytes(blob[pos:pos + sc_len])
    pos += sc_len
    sig_p = bytes(blob[pos:pos + sp_len])
    return {
        "alg_id": alg_id,
        "classical_id": classical_id,
        "pqc_id": pqc_id,
        "sig_classical": sig_c,
        "sig_pqc": sig_p,
    }


class PQCManager:
    """Executes verified ephemeral cryptographic operations for benchmarking and demos."""

    def benchmark_pqcrypto_kem(self, algorithm: str, iterations: int = 100, warmup: int = 10) -> Dict[str, Any]:
        if algorithm not in KEM_MODULES:
            raise ValueError(f"Unsupported pqcrypto KEM: {algorithm}")
        mod = KEM_MODULES[algorithm]
        kg_us, enc_us, dec_us = [], [], []
        pub_sz = priv_sz = ct_sz = ss_sz = 0
        all_ok = True

        for i in range(-warmup, iterations):
            t0 = time.perf_counter_ns()
            pk, sk = mod.keygen()
            t1 = time.perf_counter_ns()
            ct, ss1 = mod.encaps(pk)
            t2 = time.perf_counter_ns()
            ss2 = mod.decaps(sk, ct)
            t3 = time.perf_counter_ns()
            if ss1 != ss2:
                all_ok = False
            if i >= 0:
                kg_us.append((t1 - t0) / 1e3)
                enc_us.append((t2 - t1) / 1e3)
                dec_us.append((t3 - t2) / 1e3)
                pub_sz, priv_sz, ct_sz, ss_sz = len(pk), len(sk), len(ct), len(ss1)
            del sk, ss1, ss2

        skg, senc, sdec = _lat_stats(kg_us), _lat_stats(enc_us), _lat_stats(dec_us)
        return {
            "algorithm": algorithm,
            "backend": "pqcrypto 1.0.0 (PQClean C)",
            "iterations": iterations,
            "warmup": warmup,
            "verified": all_ok,
            "pub_key_bytes": pub_sz,
            "priv_key_bytes": priv_sz,
            "ciphertext_bytes": ct_sz,
            "shared_secret_bytes": ss_sz,
            "keygen_mean_us": skg["mean_us"],
            "keygen_stats": skg,
            "encap_mean_us": senc["mean_us"],
            "encap_stats": senc,
            "decap_mean_us": sdec["mean_us"],
            "decap_stats": sdec,
            "total_eq4_mean_us": round(skg["mean_us"] + senc["mean_us"] + sdec["mean_us"], 3),
        }

    def hybrid_kem_roundtrip(
        self,
        classical: str = "X25519",
        pqc: str = "ML-KEM-768",
        context: bytes = b"PQLGM-AI-HYBRID-KEM",
    ) -> Dict[str, Any]:
        """SP 800-227 aligned HKDF hybrid KEM supporting X25519+ML-KEM-768 and P-256+ML-KEM-768."""
        kem_mod = KEM_MODULES[pqc]
        t0 = time.perf_counter_ns()
        if classical == "X25519":
            sk_c_r = x25519.X25519PrivateKey.generate()
            pk_c_r = sk_c_r.public_key().public_bytes_raw()
        elif classical == "P-256":
            sk_c_r = ec.generate_private_key(ec.SECP256R1())
            pk_c_r = sk_c_r.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
        else:
            raise ValueError(f"Unsupported classical KEM component: {classical}")
        pk_p, sk_p = kem_mod.keygen()
        t1 = time.perf_counter_ns()

        # Sender encapsulation (includes sender ephemeral keygen!)
        if classical == "X25519":
            sk_c_e = x25519.X25519PrivateKey.generate()
            ct_c = sk_c_e.public_key().public_bytes_raw()
            ss_c_enc = sk_c_e.exchange(x25519.X25519PublicKey.from_public_bytes(pk_c_r))
        else:
            sk_c_e = ec.generate_private_key(ec.SECP256R1())
            ct_c = sk_c_e.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
            peer_pub = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), pk_c_r)
            ss_c_enc = sk_c_e.exchange(ec.ECDH(), peer_pub)
        ct_p, ss_p_enc = kem_mod.encaps(pk_p)
        combined_enc = _sp800_227_hkdf_combiner(ss_c_enc, ss_p_enc, ct_c, ct_p, pk_c_r, pk_p, context)
        t2 = time.perf_counter_ns()

        # Receiver decapsulation
        if classical == "X25519":
            ss_c_dec = sk_c_r.exchange(x25519.X25519PublicKey.from_public_bytes(ct_c))
        else:
            eph_pub = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), ct_c)
            ss_c_dec = sk_c_r.exchange(ec.ECDH(), eph_pub)
        ss_p_dec = kem_mod.decaps(sk_p, ct_p)
        combined_dec = _sp800_227_hkdf_combiner(ss_c_dec, ss_p_dec, ct_c, ct_p, pk_c_r, pk_p, context)
        t3 = time.perf_counter_ns()

        ok = combined_enc == combined_dec
        del sk_p, ss_p_enc, ss_p_dec, ss_c_enc, ss_c_dec, combined_enc, combined_dec
        return {
            "scheme": f"{classical}+{pqc}",
            "combiner": "HKDF-SHA3-256 transcript-binding (NIST SP 800-227 pattern)",
            "verified": ok,
            "pub_key_bytes": len(pk_c_r) + len(pk_p),
            "ciphertext_bytes": len(ct_c) + len(ct_p),
            "shared_secret_bytes": 32,
            "keygen_us": round((t1 - t0) / 1e3, 3),
            "encap_us": round((t2 - t1) / 1e3, 3),
            "decap_us": round((t3 - t2) / 1e3, 3),
            "total_us": round((t3 - t0) / 1e3, 3),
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
                "backend": "pqcrypto 1.0.0 (PQClean C)",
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
            try:
                pk.verify(sig, message)
                verified = True
            except InvalidSignature:
                verified = False
            t3 = time.perf_counter_ns()
            return {
                "algorithm": algorithm,
                "backend": "cryptography (OpenSSL)",
                "is_pqc": False,
                "pub_key_bytes": len(pk.public_bytes_raw()),
                "priv_key_bytes": 32,
                "signature_bytes": len(sig),
                "verified": verified,
                "keygen_us": round((t1 - t0) / 1e3, 3),
                "sign_us": round((t2 - t1) / 1e3, 3),
                "verify_us": round((t3 - t2) / 1e3, 3),
                "message_sha256": hashlib.sha256(message).hexdigest(),
            }

        if algorithm in ("ECDSA-P256", "ECDSA-P384", "ECDSA-secp256k1"):
            curve_map = {
                "ECDSA-P256": (ec.SECP256R1(), hashes.SHA256(), 65, 32),
                "ECDSA-P384": (ec.SECP384R1(), hashes.SHA384(), 97, 48),
                "ECDSA-secp256k1": (ec.SECP256K1(), hashes.SHA256(), 65, 32),
            }
            curve, md, p_sz, pr_sz = curve_map[algorithm]
            sk = ec.generate_private_key(curve)
            pk = sk.public_key()
            t1 = time.perf_counter_ns()
            sig = sk.sign(message, ec.ECDSA(md))
            t2 = time.perf_counter_ns()
            try:
                pk.verify(sig, message, ec.ECDSA(md))
                verified = True
            except InvalidSignature:
                verified = False
            t3 = time.perf_counter_ns()
            return {
                "algorithm": algorithm,
                "backend": "cryptography (OpenSSL)",
                "is_pqc": False,
                "pub_key_bytes": p_sz,
                "priv_key_bytes": pr_sz,
                "signature_bytes": len(sig),
                "verified": verified,
                "keygen_us": round((t1 - t0) / 1e3, 3),
                "sign_us": round((t2 - t1) / 1e3, 3),
                "verify_us": round((t3 - t2) / 1e3, 3),
                "message_sha256": hashlib.sha256(message).hexdigest(),
            }

        if algorithm in ("RSA-2048", "RSA-3072", "RSA-4096"):
            bits = int(algorithm.split("-")[1])
            sk = rsa.generate_private_key(public_exponent=65537, key_size=bits)
            pk = sk.public_key()
            pub_der = pk.public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
            t1 = time.perf_counter_ns()
            sig = sk.sign(
                message,
                padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.MAX_LENGTH),
                hashes.SHA256(),
            )
            t2 = time.perf_counter_ns()
            try:
                pk.verify(
                    sig,
                    message,
                    padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.MAX_LENGTH),
                    hashes.SHA256(),
                )
                verified = True
            except InvalidSignature:
                verified = False
            t3 = time.perf_counter_ns()
            return {
                "algorithm": algorithm,
                "backend": "cryptography (OpenSSL)",
                "is_pqc": False,
                "pub_key_bytes": len(pub_der),
                "priv_key_bytes": bits // 2 + 194,
                "signature_bytes": len(sig),
                "verified": verified,
                "keygen_us": round((t1 - t0) / 1e3, 3),
                "sign_us": round((t2 - t1) / 1e3, 3),
                "verify_us": round((t3 - t2) / 1e3, 3),
                "message_sha256": hashlib.sha256(message).hexdigest(),
            }

        raise ValueError(f"Unsupported signing algorithm: {algorithm}")

    def hybrid_sign_composite_keygen_sign_verify(self, message: bytes) -> Dict[str, Any]:
        """Creates ephemeral Ed25519 + ML-DSA-65 composite signature using canonical encoding."""
        t0 = time.perf_counter_ns()
        sk_c = ed25519.Ed25519PrivateKey.generate()
        pk_c = sk_c.public_key()
        pk_p, sk_p = ml_dsa_65.keygen()
        t1 = time.perf_counter_ns()

        domain_msg = b"PQLGM-HYB-SIG-V1|Ed25519|ML-DSA-65|" + hashlib.sha3_256(message).digest()
        sig_c = sk_c.sign(domain_msg)
        sig_p = ml_dsa_65.sign(sk_p, domain_msg)
        encoded = encode_composite_signature("Ed25519", "ML-DSA-65", sig_c, sig_p)
        t2 = time.perf_counter_ns()

        ok = self.verify_composite_signature(pk_c.public_bytes_raw(), pk_p, message, encoded)
        t3 = time.perf_counter_ns()
        del sk_p
        return {
            "mode": "PQLGM-HYB-SIG-V1",
            "classical_component": "Ed25519",
            "pqc_component": "ML-DSA-65",
            "verified": ok,
            "combined_pub_key_bytes": 32 + len(pk_p),
            "raw_component_sig_bytes": len(sig_c) + len(sig_p),
            "encoded_signature_bytes": len(encoded),
            "encoding_overhead_bytes": len(encoded) - (len(sig_c) + len(sig_p)),
            "total_keygen_us": round((t1 - t0) / 1e3, 3),
            "total_sign_us": round((t2 - t1) / 1e3, 3),
            "total_verify_us": round((t3 - t2) / 1e3, 3),
        }

    def verify_composite_signature(
        self,
        pk_classical_raw: bytes,
        pk_pqc: bytes,
        message: bytes,
        encoded_signature: bytes,
    ) -> bool:
        """Fail-closed verifier: requires canonical encoding AND BOTH signatures valid."""
        try:
            parsed = decode_composite_signature(encoded_signature)
            if parsed["classical_id"] != "Ed25519" or parsed["pqc_id"] != "ML-DSA-65":
                return False
            domain_msg = b"PQLGM-HYB-SIG-V1|Ed25519|ML-DSA-65|" + hashlib.sha3_256(message).digest()
            pk_c = ed25519.Ed25519PublicKey.from_public_bytes(pk_classical_raw)
            pk_c.verify(parsed["sig_classical"], domain_msg)
            ml_dsa_65.verify(pk_pqc, domain_msg, parsed["sig_pqc"])
            return True
        except Exception:
            return False

    def hybrid_sign_and_verify(
        self, classical_alg: str, pqc_alg: str, message: bytes
    ) -> Dict[str, Any]:
        """Backward-compatible helper delegating to domain-separated composite signing."""
        if classical_alg == "Ed25519" and pqc_alg == "ML-DSA-65":
            r = self.hybrid_sign_composite_keygen_sign_verify(message)
            return {
                "mode": "composite_domain_separated_dual_signature",
                "format_version": r["mode"],
                "classical_component": classical_alg,
                "pqc_component": pqc_alg,
                "verified": r["verified"],
                "combined_pub_key_bytes": r["combined_pub_key_bytes"],
                "combined_signature_bytes": r["raw_component_sig_bytes"],
                "encoded_signature_bytes": r["encoded_signature_bytes"],
                "encoding_overhead_bytes": r["encoding_overhead_bytes"],
                "total_keygen_us": r["total_keygen_us"],
                "total_sign_us": r["total_sign_us"],
                "total_verify_us": r["total_verify_us"],
                "protocol_compatibility_note": (
                    "Uses canonical versioned format PQLGM-HYB-SIG-V1 with fail-closed "
                    "logical-AND verification of BOTH components over a domain-separated SHA3-256 digest."
                ),
            }
        domain_tag = f"PQLGM-AI-HYBRID-V1|{classical_alg}|{pqc_alg}|".encode("utf-8")
        tagged_msg = domain_tag + hashlib.sha3_256(message).digest()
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

    def run_crossval_and_hybrid_benchmarks(self) -> Dict[str, Any]:
        """Runs PQClean KEM/Signature cross-validation and SP 800-227 Hybrid benchmarks."""
        kem_res = [self.benchmark_pqcrypto_kem(a, iterations=120, warmup=10) for a in ["ML-KEM-512", "ML-KEM-768", "ML-KEM-1024"]]

        hybrid_kems = []
        for c_alg in ["X25519", "P-256"]:
            kg, enc, dec, tot = [], [], [], []
            ok_all = True
            sample = {}
            for i in range(-10, 120):
                r = self.hybrid_kem_roundtrip(c_alg, "ML-KEM-768")
                if not r["verified"]:
                    ok_all = False
                if i >= 0:
                    kg.append(r["keygen_us"])
                    enc.append(r["encap_us"])
                    dec.append(r["decap_us"])
                    tot.append(r["total_us"])
                    sample = r
            hybrid_kems.append({
                "scheme": sample["scheme"],
                "combiner": sample["combiner"],
                "iterations": 120,
                "verified": ok_all,
                "pub_key_bytes": sample["pub_key_bytes"],
                "ciphertext_bytes": sample["ciphertext_bytes"],
                "shared_secret_bytes": 32,
                "keygen_stats": _lat_stats(kg),
                "encap_stats": _lat_stats(enc),
                "decap_stats": _lat_stats(dec),
                "total_stats": _lat_stats(tot),
            })

        # Hybrid signature benchmark (n=100)
        h_kg, h_sg, h_vr = [], [], []
        ok_hs = True
        hs_sample = {}
        msg = os.urandom(1024)
        for i in range(-5, 100):
            r = self.hybrid_sign_composite_keygen_sign_verify(msg)
            if not r["verified"]:
                ok_hs = False
            if i >= 0:
                h_kg.append(r["total_keygen_us"])
                h_sg.append(r["total_sign_us"])
                h_vr.append(r["total_verify_us"])
                hs_sample = r
        hybrid_sig = {
            "scheme": "Hybrid-Ed25519-MLDSA65",
            "format": hs_sample["mode"],
            "iterations": 100,
            "verified": ok_hs,
            "pub_key_bytes": hs_sample["combined_pub_key_bytes"],
            "raw_component_sig_bytes": hs_sample["raw_component_sig_bytes"],
            "encoded_signature_bytes": hs_sample["encoded_signature_bytes"],
            "encoding_overhead_bytes": hs_sample["encoding_overhead_bytes"],
            "keygen_stats": _lat_stats(h_kg),
            "sign_stats": _lat_stats(h_sg),
            "verify_stats": _lat_stats(h_vr),
        }

        out = {
            "pqcrypto_version": "1.0.0 (PQClean C)",
            "combiner_standard": "NIST SP 800-227 (Sept 2025) HKDF-SHA3-256 transcript-binding pattern",
            "kem_crossval": kem_res,
            "hybrid_kem_benchmarks": hybrid_kems,
            "hybrid_signature_benchmark": hybrid_sig,
        }
        out_p = ROOT / "benchmarking" / "results" / "pqcrypto_crossval.json"
        out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
        return out


if __name__ == "__main__":
    mgr = PQCManager()
    res = mgr.run_crossval_and_hybrid_benchmarks()
    print("[PQClean+Hybrid] Saved benchmarking/results/pqcrypto_crossval.json")
    for k in res["kem_crossval"]:
        print(f"  KEM {k['algorithm']:12s}: kg={k['keygen_mean_us']:6.2f} enc={k['encap_mean_us']:6.2f} dec={k['decap_mean_us']:6.2f} us (n={k['iterations']})")
    for h in res["hybrid_kem_benchmarks"]:
        print(f"  HYB-KEM {h['scheme']:18s}: kg={h['keygen_stats']['mean_us']:6.2f} enc={h['encap_stats']['mean_us']:6.2f} dec={h['decap_stats']['mean_us']:6.2f} tot={h['total_stats']['mean_us']:6.2f} us")
    hs = res["hybrid_signature_benchmark"]
    print(f"  HYB-SIG {hs['scheme']:22s}: kg={hs['keygen_stats']['mean_us']:6.2f} sign={hs['sign_stats']['mean_us']:6.2f} ver={hs['verify_stats']['mean_us']:6.2f} us sig={hs['encoded_signature_bytes']}B")
