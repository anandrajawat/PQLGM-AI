# Proofreading Issue Resolution Matrix (v2.0)

**Date:** 2027-01-02  
**Sources:** `PQLGM-AI_proofreading_report.docx` and `QACIN_proofreading_report.docx`

Statuses: **Resolved with evidence** | **Partially resolved** (documented limitation / external task) | **Manuscript-only** (not code; noted for paper draft).

---

## 1. PQLGM-AI Proofreading Report — Major Issues (A1–A17)

| ID | Summary | Status | Code / Artifact Evidence |
|---|---|---|---|
| A1 | Policy epoch acceptance counts (6/6, 5/6, 3/6) | **Resolved with evidence** | `blockchain_engine/pqc_chain.py`, `benchmarking/results/blockchain_experiment_results.json`, `tests/test_pqlgm_ai.py::test_blockchain_policy_epochs` |
| A2 | `Hybrid-Ed25519-MLDSA65` missing from catalog | **Resolved with evidence** | Added to `configs/crypto_catalog.json` (v2.0.0); rerun in `evaluation/results/governance_sensitivity.json` (`G=84.50` for both ML-DSA-65 & Hybrid Ed25519+ML-DSA-65) |
| A3 | Unsourced Ethereum weight claim | **Resolved with evidence** | Replaced with explicit neutral equal-weight assumption (`0.25` each) in `governance_engine/framework.py::weight_rationale` & `pages/11_Governance_Assessment.py` |
| A4 | Empirical validation pilot claim | **Resolved with evidence** | Documented as NOT performed in `documentation/LIMITATIONS_AND_INTEGRITY.md` and `governance_sensitivity.json` |
| A5 | "15 legally verified levels of assurance" | **Resolved with evidence** | Updated to "17 provisions mapped from 11 official sources" in `provisions.json`, `rag_engine.py`, `pages/10_Legal_Compliance.py`, `pages/01_Executive_Dashboard.py` |
| A6 | Tensions claimed as "emerged automatically" | **Resolved with evidence** | Marked manually encoded with `selection_basis` & jurisdiction filtering in `provisions.json` & `rag_engine.py::_filter_tensions()` |
| A7 | "24-hour GDPR erasure" / "6-hour deviation" | **Resolved with evidence** | Corrected to **6 hours (CERT-In)** and **72 hours (GDPR Art. 33; DPDP Rule 7 detailed report)** in `provisions.json` |
| A8 | HNDL applied to digital signatures | **Resolved with evidence** | Separated into 3 models in `quantum_threat_engine/threat_model.py` (`confidentiality_hndl`, `signature_forgery_authenticity`, `symmetric_hash_grover`), tested in `test_quantum_threat_model_separated_risks`, redrawn in `fig12_mcnemar_and_quantum_mosca.png` |
| A9 | Inconsistent quantum-bit scale (Grover vs NIST Cat.) | **Resolved with evidence** | Separated `grover_security_bits` (symmetric/hash) from `nist_pqc_level` (1–5) in `configs/crypto_catalog.json`, `analyzer.py`, `threat_model.py`, `framework.py` |
| A10 | Missing X25519 ephemeral keygen & Eq. 4 totals | **Resolved with evidence** | Updated `cryptographic_engine/openssl_bench.c` to measure sender `ephemeral_keygen_mean_us` and `eq4_total_mean_us`: X25519 `109.83 µs`, ECDH-P256 `93.31 µs`, ML-KEM-768 `84.75 µs`, X25519MLKEM768 `198.46 µs` (`n=200` each) |
| A11 | Missing DPIA still reached Level 4 | **Resolved with evidence** | Implemented mandatory-control maturity caps in `governance_engine/framework.py`; `P(L4_capped) = 0.00` for both Hybrid archetypes (2,000 Monte Carlo draws) |
| A12 | No evaluation / sensitivity analysis | **Resolved with evidence** | Added 2,000-draw weight/threshold/cap sensitivity analysis (`evaluation/results/governance_sensitivity.json`, `fig14_robustness_and_governance.png`). Real enterprise CBOM pilots remain future work |
| A13 | Undefined ML/QACIN/SHAP/RAG references | **Resolved with evidence** | Full updated v2.0 metrics, TreeSHAP + Integrated Gradients, and 36-query RAG results exported to `reports/FINAL_EXPERIMENT_REPORT.md` |
| A14 | 37 suites vs 34 distinct algs; missing sig tables; low `n` | **Resolved with evidence** | Re-benchmarked all 37 suites (34 distinct algs; noted RSA-2048/3072/4096 dual roles); `n=100–300` for RSA-2048, ECC, X25519, ML-KEM, Hybrid-KEM, ML-DSA, AES, SHA, SLH-DSA-SHA2-128f; added p95/p99 & PQClean cross-validation; regenerated `fig02` & `fig03` |
| A15 | EU AI Act high-risk scope & Reg. (EU) 2026/1744 dates | **Resolved with evidence** | Updated `provisions.json` Arts. 12, 13/14, 15 with `high-risk only` and application dates `2 Dec 2027` (Annex III) / `2 Aug 2028` (Annex I) |
| A16 | India DPDP, CERT-In, IT Act s.43A dates | **Resolved with evidence** | Updated `provisions.json` (CERT-In effective `27 June 2022` / `25 Sept 2022` MSMEs; DPDP Sec. 8(5)/Rules 6–7 May 2027 with Gazette verify note; IT Act s.43A omitted May 2027 by s.44(2)) |
| A17 | Bracketed placeholders / internal notes in PDF | **Manuscript-only** | Code & docs contain zero placeholders; final manuscript declarations require author completion |

**Key PQLGM B/C items also resolved:**
- **B6** (NIST SP 800-227 Sept 2025): cited and implemented HKDF-SHA3-256 transcript-binding combiner in `pqc_engine/pqc_manager.py`.
- **B7** (binding vs voluntary/guidance): `binding_status` field added across all 17 provisions.
- **B8** (NIST IR 8547 final Oct 2026): updated in `crypto_catalog.json`, `analyzer.py`, `threat_model.py`, `provisions.json`.
- **B10–B13** (CONF-01/02/03 types, EDPB 02/2025 v2.0, GDPR Arts. 17 & 35 added): updated in `provisions.json` (17 provisions from 11 instruments).
- **B14** (SHA3-256 commitment scope): full canonical record hashed with `verify_report_commitment()` tamper tests in `framework.py` & `test_pqlgm_ai.py`.
- **B15** (Solidity parity & `keccak256` vs `SHA3-256`): updated `PQCGovernanceRegistry.sol` with `evaluateAlgorithmPolicy()` matching Python exactly, deprecation checks, and explicit `0x01` vs `0x06` padding notice.
- **B16** (`s_kem` hybrid score): fixed to `28.0` (hybrid PQC) vs `30.0` (pure PQC).
- **B17** (`138.5 µs` omitted keygen): `eq4_total_mean_us` explicitly reports full `198.46 µs` for `X25519MLKEM768` (OpenSSL 4.1.0, `n=200`).
- **C6/C8/C9/C10**: ECDH/X25519 notes, Grover horizon-independence tested, declarative checklist wording, full archetype inputs published.
- **Partially resolved / external:** B20 (Zenodo DOI deposit requires author account upload), B9 (Gidney 2025 paper citation for manuscript text), C1–C3/C11–C14 (manuscript typesetting).

---

## 2. QACIN Proofreading Report — Major Issues (A1–A17)

| ID | Summary | Status | Code / Artifact Evidence |
|---|---|---|---|
| A1 | Critical recall swapped in Abstract | **Resolved with evidence** | Verified exact figures reported in `reports/FINAL_EXPERIMENT_REPORT.md` (`QACIN-Concat 5-seed`: `63.1% ± 1.5%` recall at `53.3% ± 0.7%` precision; `XGBoost unweighted`: `43.1%` recall at `70.7%` precision) |
| A2 | Claimed best Critical recall over all baselines | **Resolved with evidence** | Dropped claim; full Critical-class table reported (`LR Balanced 82.25%`, `XGB Balanced 80.76%`, `LGBM Balanced 79.27%`, `QACIN-Concat Balanced 85.50%`, `XGB Dampened Tuned 60.98%` / `0.5825` F1) |
| A3 | Undisclosed label-generation formula | **Resolved with evidence** | Exact formula, weights, thresholds, noise SD=0.08, and noiseless ceiling (`Acc=0.83426`, `R²=0.89174`, `NDCG@100=0.93749`) disclosed in `documentation/DATA_LEAKAGE_AUDIT.md` & `baseline_evaluation.json` |
| A4 | Head C exact rule & synthetic anomaly separation | **Resolved with evidence** | Disclosed 100% deterministic rule ceiling for Head C and 2.43×–12.93× anomaly separation ratios in `DATA_LEAKAGE_AUDIT.md` & `qacin_evaluation.json` |
| A5 | Head F random compliance labels | **Resolved with evidence** | Explicitly excluded from predictive claims & flagged `diagnostic only` in `model.py`, `train_qacin.py`, `qacin_evaluation.json`, and `pages/05_QACIN_Model_Laboratory.py` |
| A6 | 90K measured vs 160K simulated byte/latency fields | **Resolved with evidence** | Audited and disclosed in `DATA_LEAKAGE_AUDIT.md` (original dataset preserved unmodified for v1.0 comparability) |
| A7 | Synthetic bursts called "real world" | **Resolved with evidence** | Every row verified `is_synthetic=True`; labeled synthetic throughout docs, dashboard, and `baseline_evaluation.json` |
| A8 | Missing migration-ranking baselines | **Resolved with evidence** | Implemented 10-method benchmark (`EXP-06`) in `ai_models/train_ranking_and_calibration.py` (`CatBoost Reg 0.93678`, `XGB Reg 0.93356`, `QACIN-Concat 0.93164`, `LGBM Reg 0.93145`, `RF Reg 0.92831`, `Ridge 0.91610`, `LGBM LambdaMART 0.91193`, `XGB LambdaMART 0.87981`) |
| A9 | Uneven baseline training sizes & class weights | **Resolved with evidence** | ALL 20 tabular baseline configs trained on **FULL 174,924-row fold** with unweighted, dampened (`p=0.4`), and balanced protocols + Optuna validation tuning (`ai_models/train_baselines.py`) |
| A10 | "Outperformed all others in accuracy" | **Resolved with evidence** | Dropped; exact comparison reported (`QACIN-Concat Loss=none`: `0.83201`; `CatBoost`: `0.83062`; `XGBoost`: `0.82980`; `QACIN-Concat Dampened`: `0.82667 ± 0.00089`) |
| A11 | LSTM/Autoencoder compared directly with Head B | **Resolved with evidence** | Explicitly separated test units (`1,196 10-step sequences` vs `37,644 tabular rows`) + added non-temporal single-step baseline in `baseline_evaluation.json` & `pages/05_QACIN_Model_Laboratory.py` |
| A12 | Unused LSTM counted in parameter total | **Resolved with evidence** | **Removed** dead `nn.LSTM` from tabular `QACIN` (`qacin_architecture/model.py`): `QACIN-Concat` = **`146,043`**, `QACIN-Attention` = **`183,483`** (exact `39,552` drop); verified by `test_qacin_v2_no_dead_lstm_and_variants` |
| A13 | Missing single-task & shared-encoder ablations | **Resolved with evidence** | Added 6 independent `SingleTaskNet` models (`EXP-07`, `83,547` total params) and `SharedEncoderMTL` (`111,195` params) — honestly finding both match or exceed branched QACIN on this synthetic dataset |
| A14 | ECE 3× claim based on seed 42 only | **Resolved with evidence** | **5 independent seeds** `[42, 1337, 2025, 7, 99]` reported with `mean ± SD` and `95% CI` for EVERY headline metric including raw & temp-scaled ECE |
| A15 | Attention ablation misdescribed as null | **Resolved with evidence** | Upgraded default recommended model to **`QACIN-Concat v2.0`** (20.4% smaller, 1.76× faster, stronger Macro F1, ECE, Critical F1, NDCG@100, and Risk R² across 5 seeds) |
| A16 | Nonsensical paraphrasing ("Zip-in-the-Zip", etc.) | **Manuscript-only** | Zero occurrences in codebase or v2.0 reports |
| A17 | Bracketed placeholders / internal target notes | **Manuscript-only** | Zero placeholders in codebase or v2.0 reports |

**Key QACIN B/C items also resolved:**
- **B8** (`p = 0.0` & Holm): fixed with `p_value_raw_fmt`, `p_value_holm_fmt` (`< 0.001`), and odds-ratio effect sizes.
- **B9** (SHAP model box): explicitly labeled `XGBoost Tuned Model — TreeSHAP` in `fig10` & `pages/09_Explainable_AI.py`, separate from `QACIN Integrated Gradients`.
- **B10** (ROC curves ending early): `_downsample_keep_ends()` guarantees every curve terminates at `(1.0, 1.0)` (verified by pytest!).
- **B11/B13/B20**: Weighted F1, FPR/FNR, P@K/R@K, Critical precision+recall together, and exact hyperparameters exported in JSON & tables.
- **C4/C5/C9/C10**: P@K top-15% definition & Brier OvR mean documented; bar charts start at 0; equal 12-epoch budget for all ablations.
- **Partially resolved / external:** B19 (Zenodo full-dataset DOI upload requires author account).
