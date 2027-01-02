# PQLGM-AI & QACIN v2.0 — Final Research Improvement & Experiment Report

**Generated:** 2027-01-02  
**Hardware:** Apple M2 (arm64, 8 cores, 16 GB RAM, MPS acceleration)  
**Software:** Python 3.14.7 · OpenSSL 4.1.0 · `pqcrypto` 1.0.0 (PQClean C) · `cryptography` 50.0.2 · PyTorch 2.14.0 · XGBoost 3.4.1 · LightGBM 4.7.0 · CatBoost 1.2.10 · Optuna 5.0.0 · SHAP 0.52.0 · scikit-learn 1.9.1  
**Dataset:** PQCTID v1.0.0 (250,000 synthetic records, 6,500 `system_id` entities, grouped split **4,550 train / 975 val / 975 test** → **174,924 / 37,432 / 37,644 rows**, zero overlap, seed `1337`).

> **Scientific Integrity Disclosure:** All PQCTID labels derive from a documented synthetic scoring formula plus `N(0, 0.08)` Gaussian noise (see `documentation/DATA_LEAKAGE_AUDIT.md`). Model results measure recovery of that formula under noise — **not** observed real-world cryptographic vulnerability discovery or mathematical proof of security.

---

## 1. Before vs After Headline Comparison (`QACIN v1.0` → `v2.0`)

| Metric | QACIN v1.0 (Attention, 3 seeds) | QACIN v2.0 (Concat, 5 seeds ± SD) | Change | Notes |
|---|---:|---:|---:|---|
| Active Parameters | 223,035 (incl. 39,552 dead LSTM) | **146,043** (0 dead params) | **−34.5%** | Dead LSTM removed (`QACIN-Attention v2.0` = 183,483) |
| Vuln Accuracy (dampened `p=0.4`) | 0.82664 ± 0.00027 | **0.82667 ± 0.00089** | +0.00003 | Unweighted `Loss=none`: **0.83201** (ceiling 0.83426) |
| Vuln Macro F1 (dampened `p=0.4`) | 0.72405 ± 0.00021 | **0.72502 ± 0.00106** | **+0.00097** | CI95 [0.72409, 0.72595] |
| ROC-AUC (Macro OvR) | 0.95598 (seed 42) | **0.95599 ± 0.00017** | +0.00001 | Equal to tuned GBDTs within 0.0005 |
| ECE (Raw / Val Temp-Scaled) | 0.00310 ± 0.0010 (3 seeds) | **0.00352 ± 0.00036** / **0.00326 ± 0.00024** | More stable SD | Vector/Platt Brier **0.05822**, NLL **0.37748** |
| Critical Recall / Prec / F1 | 0.6409 / 0.5256 / 0.5775 (s42) | **0.6312 ± 0.0153** / **0.5334 ± 0.0071** / **0.5780 ± 0.0048** | Balanced | `focal_g2`: F1 **0.5783**; `balanced`: R **0.8550** (P 0.3382) |
| Migration Ranking `NDCG@100` | 0.84934 (s42 Attn) / 0.88997 (s42 Cat) | **0.92117 ± 0.01559** (up to **0.93531**) | **+0.0718** | Huber (`SmoothL1Loss`) + weight 1.0 |
| Risk Regression `R²` | 0.89156 (s42) | **0.89193 ± 0.00023** | **+0.00037** | Formula ceiling: **0.89174** |
| Inference Latency (ms / 1k rows) | 1.802–1.833 (Attn) | **1.048 ± 0.190** (Concat) | **1.76× faster** | vs `QACIN-Attention v2.0` 1.846 ± 0.074 ms/1k |

---

## 2. Fair Full-Fold Baseline Comparison (ALL Models: 174,924 Train Rows)

| Model | Weighting | Accuracy | Macro F1 | ROC-AUC | ECE | Crit Recall | Crit Prec | Crit F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| *Deterministic Formula Ceiling (noiseless)* | *reference* | *0.83426* | *0.72213* | — | — | — | — | — |
| CatBoost | none | **0.83062** | 0.71639 | **0.95655** | 0.00819 | 0.4268 | 0.7063 | 0.5321 |
| LightGBM | none | 0.82983 | 0.71458 | 0.95558 | 0.00749 | 0.4228 | 0.6980 | 0.5266 |
| XGBoost | none | 0.82980 | 0.71645 | 0.95590 | 0.00580 | 0.4309 | 0.7067 | 0.5353 |
| MLP (full 174,924 rows) | none | 0.82977 | 0.71669 | 0.95605 | 0.00938 | 0.4444 | 0.7039 | 0.5448 |
| QACIN-Concat `[Loss=none]` | none | **0.83201** | 0.72147 | — | — | 0.4404 | 0.7287 | 0.5490 |
| **XGBoost (Dampened, Optuna Tuned)** | dampened `p=0.4` | 0.82648 | **0.72609** | 0.95526 | 0.00880 | 0.6098 | 0.5576 | **0.5825** |
| LightGBM (Dampened, Optuna Tuned) | dampened `p=0.4` | 0.82574 | 0.72385 | 0.95519 | 0.00924 | 0.6070 | 0.5490 | 0.5766 |
| CatBoost (Dampened) | dampened `p=0.4` | 0.82659 | 0.72369 | 0.95550 | 0.00572 | 0.6003 | 0.5456 | 0.5716 |
| Random Forest (Dampened) | dampened `p=0.4` | 0.82523 | 0.72050 | 0.95365 | 0.03766 | 0.5556 | 0.5849 | 0.5698 |
| QACIN-Concat v2.0 (5-seed mean) | dampened `p=0.4` | 0.82667 | 0.72502 | 0.95599 | **0.00352** | 0.6312 | 0.5334 | 0.5780 |
| Logistic Regression (Balanced) | balanced | 0.79195 | 0.67191 | 0.94323 | 0.00951 | 0.8225 | 0.3439 | 0.4850 |
| XGBoost (Balanced) | balanced | 0.80669 | 0.69329 | 0.94975 | 0.01043 | 0.8076 | 0.3772 | 0.5142 |
| LightGBM (Balanced) | balanced | 0.80807 | 0.69728 | 0.95002 | 0.01138 | 0.7927 | 0.3929 | 0.5254 |
| QACIN-Concat `[Loss=balanced]` | balanced | 0.80164 | 0.67985 | — | — | **0.8550** | 0.3382 | 0.4846 |

### Paired McNemar Tests (Edwards-Corrected + Holm-Bonferroni)
| Comparison (vs `QACIN-Concat` seed 42) | `n10` | `n01` | χ² | Raw `p` | Holm `p` | Odds Ratio | Significant (α=0.05) |
|---|---:|---:|---:|---:|---:|---:|:---:|
| vs Logistic Regression (Dampened) | 1,632 | 1,206 | 63.65 | `< 0.001` | `< 0.001` | 1.353 | Yes |
| vs Random Forest (Dampened) | 906 | 839 | 2.50 | 0.1141 | 0.4565 | 1.080 | No |
| vs XGBoost (unweighted) | 766 | 871 | 6.61 | 0.0102 | 0.0609 | 0.880 | No |
| vs XGBoost (Dampened, Tuned) | 639 | 619 | 0.29 | 0.5922 | 1.0000 | 1.032 | No |
| vs LightGBM (Dampened, Tuned) | 670 | 622 | 1.71 | 0.1910 | 0.5731 | 1.077 | No |
| vs CatBoost (Dampened) | 599 | 583 | 0.19 | 0.6626 | 1.0000 | 1.027 | No |
| vs MLP (unweighted) | 1,010 | 1,114 | 4.99 | 0.0254 | 0.1271 | 0.907 | No |

---

## 3. Architecture Ablations & Honest Multi-Task vs Single-Task Finding (`EXP-07`, `EXP-08`)

Equal 12-epoch budget, seed `42`:
- **`SharedEncoderMTL` (`111,195` params)** achieved the highest neural Accuracy (`0.82794`) and Macro F1 (`0.72748`), outperforming both `QACIN-Concat` (`0.72416`) and `QACIN-Attention` (`0.72548`).
- **6 Independent `SingleTaskNet` models (`83,547` total params)** matched or beat multi-task learning (`vuln_4class`: Acc `0.82704`, Macro F1 `0.72600`, CritF1 `0.58117`; `risk_score_reg`: R² **`0.89244`**; `migration_priority_reg`: `NDCG@100` `0.92889`).
- **`QACIN-Lightweight (d=48)` (`56,107` params)** achieved Acc `0.82664`, Macro F1 `0.72475`, `NDCG@100` `0.92377`.
- **`QACIN-Residual` (`183,035` params)** achieved `NDCG@100` **`0.93552`**.
- **Conclusion:** On tabular PQCTID data, neither cross-branch self-attention nor multi-task parameter sharing yields a consistent accuracy advantage over simpler shared-encoder, single-task, or tuned GBDT models.

---

## 4. Migration Priority Ranking (`EXP-06`) & Calibration (`EXP-05`)

- **Top Rankers (`NDCG@100` / `R²`):** `CatBoost Regressor` (**`0.93678`** / **`0.93925`**) > `XGBoost Regressor` (`0.93356` / `0.93899`) > `QACIN-Concat Head D` (**`0.93164`**) > `LightGBM Regressor` (`0.93145`) > `Random Forest Regressor` (`0.92831`) > `Ridge` (`0.91610`) > `LightGBM LambdaMART` (`0.91193`) > `XGBoost LambdaMART` (`0.87981`). Noiseless ceiling = `0.93749`.
- **Calibration (`EXP-05`, val-only fitting):** `QACIN-Concat Raw` achieved lowest ECE (**`0.00316`**); `QACIN-Concat Vector/Platt` achieved lowest Brier (**`0.05822`**) & NLL (**`0.37748`**); `CatBoost (Dampened)` achieved lowest Adaptive ECE (**`0.00419`**).

---

## 5. Explainability Stability (`EXP-12`) & Robustness (`EXP-11`)

- **TreeSHAP (XGBoost Tuned):** noise stability Spearman ρ = **`0.99694`**. Top drivers: `quantum_security_bits_theory` (1.820), `data_lifetime_years` (0.461), `sig_failure_rate` (0.295), `hsm_backed` (0.276).
- **Integrated Gradients (QACIN-Concat v2.0):** noise stability Spearman ρ = **`0.98537`**. Branch shares: Crypto `54.7%`, Quantum `41.1%`, Telemetry `4.3%`.
- **Robustness (EXP-11):** Mild telemetry noise (`σ=0.25`) leaves Macro F1 virtually unchanged (`0.72390` vs `0.72416`); severe missingness (`25%`) reduces Macro F1 to `0.65418`; dropping the entire telemetry branch collapses Critical F1 to `0.0951`; flipping `Q-bits` sign reduces Macro F1 to `0.64359`.

---

## 6. Post-Quantum Cryptography, Blockchain & Governance Results

### 6.1 OpenSSL 4.1.0 Key Establishment (Apple M2, Fair Ephemeral Cost, `eq4 = kg + enc + dec`)
- `ML-KEM-512` (`n=200`): `56.93 µs` | **`ML-KEM-768` (`n=200`): `84.75 µs`** (faster than `ECDH-P256` **`93.31 µs`** & `X25519` **`109.83 µs`** once sender ephemeral keygen is included!) | `ML-KEM-1024` (`n=200`): `121.12 µs`
- `X25519MLKEM768` (`n=200`): **`198.46 µs`** (2.34× ML-KEM-768 Eq. 4 total) | `SecP256r1MLKEM768` (`n=200`): **`192.41 µs`**
- `RSA-2048` (`n=100`): `45,913.39 µs` | `RSA-3072` (`n=25`): `151,566.28 µs` | `RSA-4096` (`n=15`): `377,692.00 µs`

### 6.2 PQClean Cross-Validation & Hybrid Constructions (`pqcrypto 1.0.0`)
- SP 800-227 HKDF-SHA3-256 Hybrid KEM: `X25519+ML-KEM-768` total **`254.18 µs`** (`n=120`, verified); `P-256+ML-KEM-768` total **`266.79 µs`** (`n=120`, verified).
- Canonical Hybrid Composite Signature `PQLGM-HYB-SIG-V1` (`Ed25519 + ML-DSA-65`, `3,419 B`): `n=100`, verify **`181.86 µs`** (blockchain testbed: **`183.3 µs`**, `~5,455` single-core TPS, `48.1×` ECDSA sig size).

### 6.3 Blockchain Policy Epochs & Negative Security Tests (`EXP-16`)
- **9/9 fail-closed negative security tests PASSED** (tamper, wrong pubkey, truncated hybrid, missing component, single-bitflip, replay nonce, downgrade, unknown algorithm).
- **Python ↔ Solidity parity (Epoch 2027):** `legacy_classical` **6/6**, `hybrid_transition` **5/6** (RSA-2048 rejected; ECDSA/Ed25519 warned), `pqc_only` **3/6**.

### 6.4 Governance Sensitivity (`2,000` Weight Draws) & Legal RAG (`EXP-19`)
- **Legacy Baseline:** `G=40.00`, Level 1, `P(L4)=0.00`
- **Hybrid Transition (`ML-DSA-65` OR `Hybrid-Ed25519-MLDSA65`):** `G=84.50`, **Level 3** (mandatory caps block Level 4: `P(L4_uncapped)=0.31`, **`P(L4_capped)=0.00`**)
- **Target PQC-Governed:** `G=100.00`, Level 4, `P(L4)=1.00`
- **Legal RAG (`EXP-19`, 17 provisions / 11 instruments, 36 curated queries):** Recall@1 = `1.00`, Recall@3 = `1.00`, MRR = `1.00`, Out-of-scope flagged = `1.00` (distinctive statutory vocabulary; not a substitute for full corpus testing).
