# PQLGM-AI
## Post-Quantum Legal Governance of AI-Driven Blockchain Ecosystems: An AI-Driven Cryptographic Intelligence and Quantum-Resilient Security Framework

A **Python-first, Streamlit-powered**, reproducible research platform uniting **native OpenSSL 4.1.0 & PQClean post-quantum cryptography**, a custom multi-task deep learning architecture (**QACIN**), **SHAP explainability**, **quantum threat modelling (Shor/Grover/Mosca)**, **PQC blockchain verification**, **source-grounded Legal RAG**, and a **four-dimension governance assessment model**.

> **Zero Node.js / npm / React / Vite required.** Launch directly with: `streamlit run app.py`

---

## 1. Research Motivation & Objectives
AI-driven blockchain ecosystems depend heavily on classical asymmetric cryptography (`RSA`, `ECDSA`, `Ed25519`, `ECDH`) vulnerable in theory to Shor's algorithm on future cryptographically relevant quantum computers (CRQCs). PQLGM-AI provides a measurable, reproducible framework that:
1. Benchmarks standardized classical, hybrid, and NIST post-quantum algorithms (FIPS 203/204/205).
2. Classifies cryptographic vulnerability, detects temporal anomalies, and ranks PQC migration priorities.
3. Explains model predictions via SHAP and clearly separates ML probabilities from deterministic security rules.
4. Evaluates blockchain signature verification and hybrid migration overhead.
5. Maps technical findings to verified regulatory frameworks (EU AI Act, GDPR, NIST, FATF, India DPDP/IT Act/CERT-In).

## 2. Verified Experimental Results (v2.0 — Apple M2, OpenSSL 4.1.0, PQClean, PQCTID 250K)
> **Disclosure:** PQCTID labels derive from a documented synthetic formula plus `N(0, 0.08)` noise (noiseless ceiling: Acc `0.83426`, Risk `R²=0.89174`, `NDCG@100=0.93749`). See [DATA_LEAKAGE_AUDIT.md](documentation/DATA_LEAKAGE_AUDIT.md) and [FINAL_EXPERIMENT_REPORT.md](reports/FINAL_EXPERIMENT_REPORT.md).

- **OpenSSL 4.1.0 Benchmarks (37 suites / 34 distinct algorithms, fair ephemeral keygen included):**
  - `ML-KEM-768` (`n=200`): Eq. 4 total **`84.75 µs`** vs `ECDH-P256` **`93.31 µs`**, `X25519` **`109.83 µs`**, and `RSA-2048` **`45,913.39 µs`**.
  - `X25519MLKEM768` (`n=200`): Eq. 4 total **`198.46 µs`** (2.34× ML-KEM-768); `SecP256r1MLKEM768` **`192.41 µs`**.
  - `ML-DSA-44` (`n=200`): verify `61.49 µs` vs `ECDSA-secp256k1` `184.18 µs` and `Ed25519` `83.65 µs`.
- **PQClean Hybrid Constructions (`pqcrypto 1.0.0`):**
  - SP 800-227 HKDF-SHA3-256 Hybrid KEM: `X25519+ML-KEM-768` total `254.18 µs`, `P-256+ML-KEM-768` total `266.79 µs` (`n=120`, verified).
  - Canonical Hybrid Signature `PQLGM-HYB-SIG-V1` (`Ed25519 + ML-DSA-65`, `3,419 B`): verify `181.86 µs` (`n=100`, fail-closed).
- **Fair Full-Fold Vulnerability Classification (`n_train = 174,924`, grouped `system_id` 4,550/975/975):**
  - *Unweighted:* `QACIN-Concat [Loss=none]` Acc **`0.83201`** | `CatBoost` **`0.83062`** (AUC **`0.95655`**) | `LightGBM` `0.82983` | `XGBoost` `0.82980` | `MLP` `0.82977`.
  - *Dampened (`p=0.4`):* Optuna-tuned `XGBoost` Macro F1 **`0.72609`** (CritF1 **`0.5825`**) | `QACIN-Concat v2.0` (5 seeds, **146,043 params, zero dead LSTM**) Acc `0.82667 ± 0.00089`, Macro F1 **`0.72502 ± 0.00106`**, ECE **`0.00352 ± 0.00036`** (temp-scaled **`0.00326`**), CritR `0.6312` / CritP `0.5334` / CritF1 `0.5780`, `NDCG@100` **`0.92117 ± 0.01559`**, Risk `R²=0.89193`.
  - *Balanced Critical recall:* `QACIN-Concat [balanced]` `85.50%` (P `33.82%`), `LR [balanced]` `82.25%` (P `34.39%`), `XGB [balanced]` `80.76%` (P `37.72%`).
- **Honest MTL vs STL & Architecture Ablations (equal 12 epochs):** `SharedEncoderMTL` (`111,195` params) achieved highest neural Macro F1 (`0.72748`); 6 independent `SingleTaskNet` models (`83,547` total params) reached Risk `R²=0.89244` and `Vuln Macro F1=0.72600`.
- **EXP-06 Migration Ranking (`NDCG@100`):** `CatBoost Reg` **`0.93678`** > `XGBoost Reg` `0.93356` > `QACIN-Concat Head D` **`0.93164`** > `LightGBM Reg` `0.93145` > `RF Reg` `0.92831` > `Ridge` `0.91610` > `LGBM LambdaMART` `0.91193` > `XGB LambdaMART` `0.87981`.
- **EXP-05 Calibration (val-only):** `QACIN-Concat Raw` ECE **`0.00316`**; Vector/Platt Brier **`0.05822`**, NLL **`0.37748`**; `CatBoost Dampened` AECE **`0.00419`**.
- **EXP-12 Explainability Stability (σ=0.05):** TreeSHAP (XGBoost) ρ = **`0.99694`**; Integrated Gradients (QACIN-Concat) ρ = **`0.98537`**.
- **EXP-16 Blockchain Testbed:** **9/9** fail-closed negative security tests passed; Python↔Solidity policy epoch parity verified (`legacy_classical` **6/6**, `hybrid_transition` **5/6**, `pqc_only` **3/6**).
- **EXP-19 Legal RAG (17 provisions from 11 instruments, 36 curated queries):** Recall@1/3/5 = `1.00`, MRR = `1.00`, OOS flagged = `1.00`.
- **Governance Sensitivity (2,000 weight draws):** Both Hybrid archetypes (`ML-DSA-65` and `Hybrid-Ed25519-MLDSA65`) score `G=84.50`, capped at **Level 3** under mandatory-control rules (`P(L4_capped)=0.00`).

## 3. Repository Structure
```text
PQLGM-AI/
├── app.py                          # Main Streamlit entry point
├── pages/                          # 14 modular research dashboard pages
├── core/                           # Config, theme, cached data/model loaders, validation
├── .streamlit/config.toml          # Dark navy/cyan headless Streamlit theme
├── cryptographic_engine/           # OpenSSL 4.1.0 C harness + algorithm analyzer
├── pqc_engine/                     # pqcrypto (PQClean C) & OpenSSL ephemeral ops
├── quantum_threat_engine/          # Shor, Grover & Mosca HNDL risk engine
├── blockchain_engine/              # PQC signature testbed + PQCGovernanceRegistry.sol
├── ai_models/                      # Grouped splitters + 9 baseline models
├── qacin_architecture/             # Custom QACIN multi-branch multi-task network
├── explainable_ai/                 # Global & local SHAP TreeExplainer
├── legal_intelligence/             # Source-grounded Legal RAG + verified provisions.json
├── governance_engine/              # 4-dimension maturity model + SHA3-256 commitment
├── data_generation/ & data_validation/
├── datasets/sample/                # Compact GitHub/Cloud sample (full 250K gitignored)
├── models/manifests/               # SHA-256 model metadata manifests
├── benchmarking/results/ & evaluation/results/
├── visualizations/                 # 12 publication-grade 300-DPI PNG graphs
├── reports/                        # PDF generator + FINAL_EXPERIMENT_REPORT.md
├── tests/                          # Automated pytest suite
├── Dockerfile & docker-compose.yml
└── requirements.txt & runtime.txt
```

## 4. Installation & Execution

### Local Development
```bash
git clone <your-repo-url>
cd PQLGM-AI
python3 -m pip install -r requirements.txt

# Launch the 14-page Streamlit research platform
streamlit run app.py
```

### Reproduce Full Dataset, Benchmarks, Models, Rankings, Governance & Graphs
```bash
python3 data_generation/generate_pqctid.py
python3 data_validation/validate_pqctid.py
python3 pqc_engine/pqc_manager.py
python3 blockchain_engine/pqc_chain.py
python3 governance_engine/framework.py
python3 legal_intelligence/rag_engine.py
python3 ai_models/train_baselines.py
python3 qacin_architecture/train_qacin.py
python3 ai_models/train_ranking_and_calibration.py
python3 explainable_ai/shap_explainer.py
python3 visualizations/generate_visualizations.py
python3 -m pytest tests/test_pqlgm_ai.py -v
```

### Docker Deployment
```bash
docker compose up --build
# With optional Qdrant & MLflow:
docker compose --profile full up --build
```
Access Streamlit at `http://localhost:8501`.

### Streamlit Community Cloud
Connect the GitHub repository with entry point **`app.py`** and Python version from `runtime.txt` (`python-3.12`). Because the full PQCTID dataset files and 82 MB Random Forest checkpoint are excluded from GitHub, cloud mode automatically falls back to `datasets/sample/` and precomputed real OpenSSL/QACIN/SHAP artifacts (note: native C binary compilation of `openssl_bench` requires local/Docker deployment).

## 5. Key Visualizations
All **14** publication-grade data graphs (300 DPI PNG) are stored in `visualizations/`:
- `fig01_pqctid_composition_and_balance.png` through `fig14_robustness_and_governance.png` (including `fig13_calibration_and_ranking.png` and `fig14_robustness_and_governance.png`)
- Regenerate via `python3 visualizations/generate_visualizations.py`.

## 6. Scientific Integrity & Limitations
- No fabricated metrics, benchmark measurements, or legal citations.
- Theoretical quantum exposure (`Shor`/`Grover`/`HNDL`) is never reported as an observed real-world attack.
- ML probabilities and SHAP attributions do not constitute mathematical proof of cryptographic security.
- Legal RAG outputs are source-grounded research aids, not legal advice or automatic compliance certification.
- See [PROJECT_AUDIT.md](documentation/audits/PROJECT_AUDIT.md), [FINAL_MIGRATION_REPORT.md](documentation/audits/FINAL_MIGRATION_REPORT.md), [UI_AUDIT.md](documentation/audits/UI_AUDIT.md), [PROOFREADING_RESOLUTION_MATRIX.md](documentation/PROOFREADING_RESOLUTION_MATRIX.md), and [LIMITATIONS_AND_INTEGRITY.md](documentation/LIMITATIONS_AND_INTEGRITY.md).

## 7. Citation & License
Released under the [MIT License](LICENSE). Cite as:
```bibtex
@software{pqlgm_ai_2026,
  title  = {PQLGM-AI: Post-Quantum Legal Governance of AI-Driven Blockchain Ecosystems},
  year   = {2026},
  version = {2.0.0}
}
```
