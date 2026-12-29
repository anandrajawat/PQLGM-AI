# Scientific Integrity Policy & Research Limitations

## Mandatory Integrity Guarantees Enforced
1. **No fabricated benchmark measurements:** Every cryptographic timing, byte count, throughput, memory figure, and blockchain verification latency originates from real executions against **OpenSSL 4.1.0** (`cryptographic_engine/openssl_bench.c`) or **pqcrypto 1.0.0** (PQClean C bindings) on Apple M2 arm64 hardware.
2. **No custom cryptographic primitives:** Zero cryptographic algorithms were written from scratch.
3. **No private key persistence:** All ephemeral keys used in benchmarks and live demos are discarded immediately after measurement.
4. **No hardcoded or fabricated ML metrics:** All metrics are computed directly from independent held-out test-set predictions using a leakage-free `system_id`-grouped 70/15/15 split.
5. **Explicit theoretical vs observed distinction:** Every row in `quantum_threats.csv` and `integrated_pqctid.parquet` explicitly sets `observed_real_world_quantum_attack = False`. Shor, Grover, and Mosca HNDL scores reflect theoretical exposure assumptions only.
6. **Explicit dataset provenance:** Synthetic operational metadata, event sequences, and compliance assessment statuses carry `is_synthetic = True` and explicit `provenance` / `source_ref` tags.
7. **Source-grounded legal citations:** All 15 regulatory/standards provisions in `legal_intelligence/knowledge_base/provisions.json` reference verified official publications (NIST FIPS 203/204/205, NIST CSF 2.0, EU AI Act Reg. 2024/1689, GDPR Reg. 2016/679, FATF 2021 VA/VASP Guidance, India DPDP Act 2023 & Rules 2025, India IT Act 2000 & CERT-In Directions 2022).

## Honest Limitations
- **Hardware Specificity:** OpenSSL 4.1.0 benchmarks were collected on a single Apple M2 (arm64) workstation. SHA2-based SLH-DSA benefits disproportionately from Apple Silicon SHA-2 hardware acceleration relative to SHAKE variants; cross-platform cloud/server/IoT benchmarks remain future work.
- **Synthetic Operational Context:** While cryptographic sizes and timing distributions are grounded in real OpenSSL 4.1.0 measurements, deployment metadata (`key_age_ratio`, `environment`), blockchain/AI event sequences, and organizational legal statuses are synthetically generated. Notably, synthetic anomaly bursts yield higher LSTM separation than noisy production mainnet logs.
- **Blockchain Prototype Scope:** The experimental blockchain testbed measures single-node CPU verification overhead and analytical EVM calldata gas estimates (`21,000 + 16*bytes`). It does not execute Byzantine consensus over a wide-area network or claim production blockchain quantum safety.
- **Legal RAG Evaluation Scope:** Experiment 9 tests canonical retrieval precision across 12 curated technical-legal queries against 15 indexed authoritative provisions. It does not substitute for evaluation against full statutory corpora or qualified legal counsel.
- **ML ≠ Cryptographic Proof:** Calibrated model probabilities and SHAP feature attributions quantify statistical correlations learned from PQCTID, never mathematical security guarantees.
