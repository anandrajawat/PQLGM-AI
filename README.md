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

## 2. Verified Experimental Results (Apple M2, OpenSSL 4.1.0, PQCTID 250K)
- **EXP-01 OpenSSL 4.1.0 Benchmarks:** `37/37` verified (`ML-KEM-768` keygen `31.7 µs` vs `RSA-2048` `37,994 µs`; `ML-DSA-44` verify `59.1 µs` vs `ECDSA-secp256k1` `174.1 µs`; SHA2-based SLH-DSA is ~5–6× faster than SHAKE on Apple Silicon).
- **EXP-02 & EXP-03 Vulnerability Classification (grouped `system_id` 70/15/15 split):**
  - `XGBoost`: Acc `0.8298` | Macro F1 `0.7165` | ROC-AUC `0.9559` | ECE `0.0058`
  - **Proposed `QACIN` (3 seeds: 42, 1337, 2025):** Vuln Acc `0.8266 ± 0.0003` | **Macro F1 `0.7241 ± 0.0002`** | **ROC-AUC `0.9560`** | **ECE `0.0020`** | Anomaly F1 `0.9994` | Risk `R²=0.8916` | `NDCG@100=0.8493` (`P@100=0.980`, `ρ=0.9341`)
- **EXP-04 Anomaly Detection:** `LSTM` F1 `0.9953` (FAR `0.0000`), `Autoencoder` F1 `0.8633` (FAR `0.0469`), `QACIN Head B` F1 `0.9993` (FAR `0.00012`).
- **EXP-06 SHAP Top Features:** `quantum_security_bits_theory` (`1.716`), `data_lifetime_years` (`0.480`), `sig_failure_rate` (`0.311`), `hsm_backed` (`0.278`).
- **EXP-07/08 Blockchain Testbed:** `ML-DSA-44` verifies in `65.2 µs` (~15,349 TPS single-core) vs `ECDSA-secp256k1` `204.0 µs` (~4,902 TPS) at `34.1×` signature size (`2,420 B`). Tamper rejection: `PASSED`.
- **EXP-09 Legal RAG:** `Recall@1 = 1.0`, `Recall@3 = 1.0`, `MRR = 1.0` across 12 canonical queries over 15 authoritative provisions.
- **EXP-10 Ablation Study:** Removing any of the 3 encoders sharply degrades performance (`Anom F1` collapses to `0.120` without Temporal; `Q-Exp F1` collapses to `0.254` without Quantum). On static 3-token fusion, concatenation (`0.7258`) slightly beats self-attention (`0.7243`).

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

### Reproduce Full Dataset, Benchmarks, Models & Graphs
```bash
python3 data_generation/generate_pqctid.py
python3 data_validation/validate_pqctid.py
python3 ai_models/train_baselines.py
python3 qacin_architecture/train_qacin.py
python3 explainable_ai/shap_explainer.py
python3 blockchain_engine/pqc_chain.py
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
Connect the GitHub repository with entry point **`app.py`** and Python version from `runtime.txt` (`python-3.12`). Because the full 96 MB dataset and 41 MB Random Forest checkpoint are excluded from GitHub, cloud mode automatically falls back to `datasets/sample/` and precomputed real OpenSSL/QACIN/SHAP artifacts (note: native C binary compilation of `openssl_bench` requires local/Docker deployment).

## 5. Key Visualizations
All 12 publication-grade data graphs (300 DPI PNG) are stored in `visualizations/`:
- `fig01_pqctid_composition_and_balance.png` through `fig12_mcnemar_and_quantum_mosca.png`
- Regenerate via `python3 visualizations/generate_visualizations.py`.

## 6. Scientific Integrity & Limitations
- No fabricated metrics, benchmark measurements, or legal citations.
- Theoretical quantum exposure (`Shor`/`Grover`/`HNDL`) is never reported as an observed real-world attack.
- ML probabilities and SHAP attributions do not constitute mathematical proof of cryptographic security.
- Legal RAG outputs are source-grounded research aids, not legal advice or automatic compliance certification.
- See [PROJECT_AUDIT.md](PROJECT_AUDIT.md), [FINAL_MIGRATION_REPORT.md](FINAL_MIGRATION_REPORT.md), and [LIMITATIONS_AND_INTEGRITY.md](documentation/LIMITATIONS_AND_INTEGRITY.md).

## 7. Citation & License
Released under the [MIT License](LICENSE). Cite as:
```bibtex
@software{pqlgm_ai_2026,
  title  = {PQLGM-AI: Post-Quantum Legal Governance of AI-Driven Blockchain Ecosystems},
  year   = {2026},
  version = {1.0.0}
}
```
