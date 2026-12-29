# PQLGM-AI Final Experimental Report (EXP-01 through EXP-10)

**Environment:** Apple M2 (arm64, 16 GB RAM), macOS Darwin 27.3.0, Python 3.14.7, OpenSSL 4.1.0 (23 Oct 2026), `pqcrypto 1.0.0` (PQClean C), PyTorch 2.14.0 (MPS), XGBoost 3.4.1, LightGBM 4.7.0, SHAP 0.52.0.

---

## EXP-01: Classical vs Post-Quantum Cryptographic Performance
- **Hypothesis:** Lattice-based PQC schemes (ML-KEM, ML-DSA) offer competitive or superior CPU latency compared to RSA/ECC at the cost of larger key, ciphertext, and signature payloads; stateless hash-based SLH-DSA exhibits substantial signature-size and signing-latency overhead.
- **Setup:** Native C OpenSSL 4.1.0 EVP benchmark harness (`cryptographic_engine/openssl_bench.c`), warmup iterations excluded, exact DER/raw byte lengths recorded, zero private keys stored.
- **Key Measured Results (37/37 verified):**
  - `RSA-2048` (KEM): pub `294 B`, ct `256 B`, keygen `37,994.2 µs`, encap `22.5 µs`, decap `734.8 µs`
  - `ML-KEM-768` (FIPS 203): pub `1,184 B`, ct `1,088 B`, keygen `31.7 µs`, encap `20.9 µs`, decap `32.5 µs`
  - `X25519MLKEM768` (Hybrid): pub `1,216 B`, ct `1,120 B`, keygen `60.6 µs`, encap `77.0 µs`, decap `61.5 µs`
  - `ECDSA-secp256k1`: pub `65 B`, sig `70 B`, sign `193.3 µs`, verify `174.1 µs`
  - `Ed25519`: pub `32 B`, sig `64 B`, sign `28.8 µs`, verify `79.5 µs`
  - `ML-DSA-44` (FIPS 204): pub `1,312 B`, sig `2,420 B`, sign `252.6 µs`, verify `59.1 µs`
  - `ML-DSA-65` (FIPS 204): pub `1,952 B`, sig `3,309 B`, sign `419.4 µs`, verify `91.3 µs`
  - `ML-DSA-87` (FIPS 204): pub `2,592 B`, sig `4,627 B`, sign `612.1 µs`, verify `148.9 µs`
  - `SLH-DSA-SHA2-128f` (FIPS 205): pub `32 B`, sig `17,088 B`, sign `3,985.6 µs`, verify `246.4 µs`
  - `SLH-DSA-SHAKE-128f` (FIPS 205): pub `32 B`, sig `17,088 B`, sign `22,923.0 µs`, verify `1,385.8 µs` (SHA-2 hardware acceleration makes SHA2 variants ~5–6× faster on Apple M2).
- **Artifact:** `benchmarking/results/openssl_benchmarks_summary.csv`, `benchmarking/results/pqcrypto_crossval.json`.

---

## EXP-02 & EXP-03: Vulnerability Classification — Baselines vs Proposed QACIN
- **Split:** Strictly grouped by `system_id` (70% train / 15% val / 15% independent test, `seed=1337`, zero overlap).
- **Results (Independent Held-Out Test Set):**

| Model | Accuracy | Macro F1 | ROC-AUC (OVR) | ECE (Calibration) |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.7920 | 0.6719 | 0.9432 | 0.0095 |
| Decision Tree | 0.7877 | 0.6581 | 0.9245 | 0.0428 |
| Random Forest | 0.8109 | 0.7016 | 0.9498 | 0.0387 |
| LightGBM | 0.8081 | 0.6973 | 0.9500 | 0.0114 |
| SVM (LinearSVC+Cal.) | 0.7995 | 0.5550 | 0.9356 | 0.0492 |
| MLP | 0.8266 | 0.7164 | 0.9544 | 0.0089 |
| XGBoost | **0.8298** | 0.7165 | 0.9559 | 0.0058 |
| **QACIN (Proposed, seed=42)** | 0.8266 | **0.7243** | **0.9560** | **0.0020** |

- **Multi-Seed Stability (QACIN, seeds 42/1337/2025):** Vuln Accuracy `0.82664 ± 0.00027`, Macro F1 `0.72405 ± 0.00021`, Anomaly F1 `0.99943 ± 0.00016`.
- **Paired McNemar Tests (Raw Accuracy):** QACIN significantly outperforms Logistic Regression (`χ²=416.1, p<1e-6`), Random Forest (`χ²=133.6, p<1e-6`), and LightGBM (`χ²=183.1, p<1e-6`). Against XGBoost, XGBoost leads slightly in raw accuracy (`p=0.0028`), whereas QACIN leads in **Macro F1 (`+0.0078`)**, **ECE calibration (`0.00195` vs `0.0058`)**, and **multi-task throughput** (6 simultaneous heads). Against MLP, raw accuracy is tied (`p=0.982`) with QACIN ahead on Macro F1 and ECE.
- **Compliance Mapping Head Note (Head F):** Single-label 15-class compliance accuracy is `0.5030` (Macro F1 `0.2599`) because multiple regulatory frameworks legitimately co-apply to a single cryptographic finding — confirming why source-grounded multi-document RAG is preferred over single-class ML for legal mapping.

---

## EXP-04: Anomaly Detection (Temporal Sequence & Multi-Task)
- **LSTM (sequence baseline, MPS):** F1 = `0.9953`, ROC-AUC = `0.9997`, FAR = `0.0000`
- **Autoencoder (unsupervised, normal-only training):** F1 = `0.8633`, ROC-AUC = `0.9857`, FAR = `0.0469`
- **QACIN Head B (multi-task):** F1 = `0.9993`, ROC-AUC = `0.99997`, FAR = `0.00012`
- **Limitation:** High F1 reflects clean synthetic burst distributions in PQCTID; real-world adversarial production telemetry is expected to exhibit lower separation.

---

## EXP-05: Quantum Exposure & Migration Prioritization (QACIN Heads C, D, E)
- **Quantum Exposure (Head C):** Accuracy `0.9979`, Macro F1 `0.9969`
- **Migration Prioritization (Head D):** `P@100 = 0.9800`, `P@500 = 0.9840`, `NDCG@100 = 0.8493`, `NDCG@500 = 0.9254`, `Spearman ρ = 0.9341`
- **Security Risk Regression (Head E):** `MAE = 0.0528`, `RMSE = 0.0695`, `R² = 0.8916`

---

## EXP-06: Global SHAP Explainability
- **Top 8 global mean |SHAP| contributors (XGBoost, n=1,200 test rows):**
  1. `quantum_security_bits_theory` (`1.7156`)
  2. `data_lifetime_years` (`0.4805`)
  3. `sig_failure_rate` (`0.3106`)
  4. `hsm_backed` (`0.2778`)
  5. `nist_pqc_level` (`0.2655`)
  6. `adversarial_score` (`0.2270`)
  7. `key_age_ratio` (`0.2267`)
  8. `migration_status_completed` (`0.1602`)

---

## EXP-07 & EXP-08: Blockchain Verification & Hybrid Migration Overhead
| Algorithm | Sig Bytes | Ratio vs ECDSA | Verify (µs) | Verify TPS (1-core) | Est. EVM Calldata Gas* |
|---|---:|---:|---:|---:|---:|
| ECDSA-secp256k1 | 71 | 1.0× | 204.0 | 4,902 | 24,936 |
| Ed25519 | 64 | 0.9× | 82.2 | 12,166 | 24,296 |
| RSA-2048 | 256 | 3.6× | 45.6 | 21,932 | 31,560 |
| ML-DSA-44 | 2,420 | 34.1× | **65.2** | **15,349** | 82,472 |
| ML-DSA-65 | 3,309 | 46.6× | 103.9 | 9,622 | 106,936 |
| ML-DSA-87 | 4,627 | 65.2× | 163.5 | 6,117 | 138,264 |
| Hybrid Ed25519+ML-DSA-65 | 3,373 | 47.5× | 185.0 | 5,406 | 108,472 |
| SLH-DSA-SHA2-128f | 17,088 | 240.7× | 439.7 | 2,274 | 296,680 |

*\*Analytical calldata estimate (`21,000 + 16*bytes`); excludes custom PQC verifier precompile execution cost.*

---

## EXP-09: Legal RAG Provision Mapping Accuracy
- `vector_backend = faiss_tfidf_cosine`, 15 authoritative provisions, 12 curated technical-legal benchmark queries:
- **Recall@1 = `1.0000` | Recall@3 = `1.0000` | MRR = `1.0000`.**

---

## EXP-10: QACIN Ablation Study (Identical Splits & Hyperparameters)
| Variant | Vuln Acc | Macro F1 | Anom F1 | Q-Exp F1 | Risk R² |
|---|---:|---:|---:|---:|---:|
| Full QACIN (seed 42) | 0.8266 | 0.7243 | 0.9993 | 0.9969 | 0.8916 |
| w/o Crypto Encoder | 0.8084 | 0.6891 | 0.9995 | 0.9969 | 0.8644 |
| w/o Temporal Encoder | 0.7853 | 0.5801 | **0.1200** | 0.9943 | 0.8068 |
| w/o Quantum Encoder | 0.7735 | 0.6486 | 0.9993 | **0.2539** | 0.8274 |
| w/o Attention Fusion (Concat) | **0.8267** | **0.7258** | 0.9993 | 0.9968 | **0.8919** |

**Scientific Conclusion on Attention:** All three domain-specific branches are indispensable. However, self-attention across 3 static branch tokens did **not** outperform concatenation fusion (`0.7243` vs `0.7258` Macro F1). Accordingly, concatenation fusion is preferred for lightweight deployment until multi-step cross-event attention sequences are evaluated.

---

## Reproducibility
Run `python3 experiments/run_all_experiments.py` from `PQLGM-AI/`.
