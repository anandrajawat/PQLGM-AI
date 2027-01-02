# PQCTID Dataset Quality, Provenance & Target-Leakage Audit

**Audit Date:** 2027-01-02  
**Dataset:** `datasets/integrated_pqctid.parquet` (v1.0.0, master generation seed `20261229`)  
**Scope:** 250,000 rows × 33 columns · 6,500 unique `system_id` entities · 0 duplicate `record_id` · 0 missing cells · `observed_quantum_attack = False` for all 250,000 rows · `is_synthetic = True` for all 250,000 rows.

---

## 1. Grouped Train / Validation / Test Split (Zero Entity Overlap)

| Split | `system_id` Entities | Records | Share |
|---|---:|---:|---:|
| Train | 4,550 | 174,924 | 70.0% |
| Validation | 975 | 37,432 | 15.0% |
| Test (untouched) | 975 | 37,644 | 15.0% |
| **Total** | **6,500** | **250,000** | **100.0%** |

All scalers, one-hot encoders, Optuna hyperparameter searches, temperature scaling calibrators, and decision thresholds are fitted **strictly on Train/Validation**. Zero `system_id` overlap exists across partitions.

---

## 2. Explicit Disclosure of Target-Generation Formulas (QACIN A3, A4, A5)

All ML experiments on PQCTID measure **Task A (noisy synthetic formula reconstruction)** — NOT independently observed real-world cryptographic vulnerability discovery.

### 2.1 `risk_score` and `target_vulnerability_class` (Heads A & E)
In `data_generation/generate_pqctid.py`:
```
mosca_margin = crqc_horizon_years - (data_lifetime_years + migration_time_years)
raw_risk =
    0.38 * I(quantum_security_bits_theory == 0)
  + 0.14 * I(0 < quantum_security_bits_theory < 112)
  + 0.18 * clip(-mosca_margin / 12.0, 0, 1)
  + 0.16 * is_anomaly
  + 0.12 * clip(key_age_ratio - 0.5, 0, 1)
  + 0.08 * sig_failure_rate
  + 0.07 * adversarial_score
  - 0.07 * hsm_backed
  - 0.08 * I(migration_status == "completed")
  + Normal(0, 0.08)
risk_score = clip(raw_risk, 0, 1)
```
Thresholds for `target_vulnerability_class`: `0.22` (Low/Medium), `0.44` (Medium/High), `0.68` (High/Critical).

### 2.2 `target_migration_priority` (Head D)
```
target_migration_priority = clip(risk_score * 80.0 + 20.0 * I(is_pqc == 0) + Normal(0, 3.0), 0, 100)
```
Because both `risk_score` and `target_migration_priority` depend on the same latent input features, ranking evaluation measures recovery of this synthetic priority formula.

### 2.3 `target_quantum_exposure` (Head C)
Exact deterministic rule over `quantum_security_bits_theory` and `mosca_margin` (thresholds `-2.0`, `2.0`, `4.0`). **Applying the rule achieves 100.00% accuracy and 1.00000 Macro F1.** High neural accuracy on Head C reflects rule copying, not independent predictive skill.

### 2.4 `is_anomaly` (Head B)
Telemetry features for anomalous rows are sampled from well-separated synthetic distributions (`normal` vs `anomaly`):

| Feature | Normal Mean | Anomalous Mean | Ratio |
|---|---:|---:|---:|
| `sig_failure_rate` | 0.0333 | 0.4305 | **12.93×** |
| `auth_failure_count` | 0.4273 | 4.2584 | **9.97×** |
| `adversarial_score` | 0.0580 | 0.4436 | **7.65×** |
| `integrity_drift` | 0.0935 | 0.4924 | **5.26×** |
| `event_frequency_per_min` | 47.9259 | 116.3984 | **2.43×** |

High anomaly detection F1 (>0.99) reflects synthetic distribution separation and **cannot be extrapolated to noisy production mainnets**.

### 2.5 `target_compliance_control` (Head F)
In non-legal domains, compliance labels are drawn randomly from subsets of 3, 4, or 15 provisions. Head F is therefore retained **strictly for diagnostic comparison** and is **removed from claimed legal-compliance predictive intelligence**.

---

## 3. Deterministic Formula Reference Ceiling (Test Fold, n = 37,644)

| Reference Rule | Vuln Acc | Vuln Macro F1 | Risk R² | Risk MAE | Risk RMSE | Priority NDCG@100 | Priority NDCG@500 | Q-Exp Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Noiseless Formula (with `is_anomaly`) | **0.83426** | **0.72213** | **0.89174** | **0.05015** | **0.06942** | **0.93749** | **0.94491** | — |
| Noiseless Formula (without `is_anomaly`) | — | — | 0.83553 | — | — | — | — | — |
| Exact Quantum-Exposure Rule | — | — | — | — | — | — | — | **1.00000** |
| Majority-Class Compliance Baseline | — | — | — | — | — | — | — | 0.19769 (15-class overall test) |

*Note:* Any model that exceeds the unweighted formula's Macro F1 (0.72213) achieves that gain via class weighting or threshold shifting — trading overall accuracy and Critical-class precision for higher Critical-class recall.

---

## 4. Measurement Provenance Audit (QACIN A6, A7)

| Domain | Records | Provenance Tag | Real OpenSSL Data? |
|---|---:|---|---|
| `classical_crypto` | 50,000 | `measured_openssl_resampled_with_synthetic_deployment` | Sizes & base latency distributions from OpenSSL 4.1.0 + log-normal jitter |
| `pqc_benchmarks` | 40,000 | `measured_openssl_resampled_with_jitter` | Sizes & base latency distributions from OpenSSL 4.1.0 + log-normal jitter |
| `quantum_threats` | 45,000 | `deterministic_mosca_shor_grover_model` | **No** (simulated `pub_key_bytes` & `op_latency_us`) |
| `blockchain_events` | 45,000 | `synthetic_blockchain_temporal_scenario` | **No** (simulated bursts; sig size/latency lookup only) |
| `ai_security_events` | 35,000 | `synthetic_ai_security_temporal_scenario` | **No** (simulated bursts & telemetry) |
| `legal_compliance` | 35,000 | `authoritative_provision_with_synthetic_assessment` | **No** (simulated `pub_key_bytes` & `op_latency_us`) |

Only the `classical_crypto` and `pqc_benchmarks` domains (**90,000 / 250,000 rows, 36%**) embed measured OpenSSL 4.1.0 key/payload sizes and resampled latencies. The remaining **160,000 rows (64%)** contain synthetically generated byte sizes unrelated to the algorithm (and **115,000 rows, 46%** contain log-normal simulated latency in non-benchmark/non-blockchain domains).

**All dataset records are preserved unmodified to maintain exact reproducibility with published v1.0.0 baselines.** Real, unjittered OpenSSL 4.1.0 and PQClean C measurements are maintained separately in `benchmarking/results/`.
