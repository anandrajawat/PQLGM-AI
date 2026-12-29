# PQLGM-AI System Architecture

**Post-Quantum Legal Governance of AI-Driven Blockchain Ecosystems: An AI-Driven Cryptographic Intelligence and Quantum-Resilient Security Framework**

```mermaid
flowchart LR
  subgraph Data["1. Data & Benchmarking Layer"]
    OSSL["OpenSSL 4.1.0 C Harness<br/>(37 Benchmarks, Apple M2)"]
    PQC["pqcrypto (PQClean C)<br/>ML-KEM / ML-DSA / SLH-DSA"]
    PQCTID["PQCTID Dataset<br/>250,000 Records (CSV + Parquet)"]
  end

  subgraph AI["2. Cryptographic Intelligence Engine"]
    BASE["9 Baselines<br/>(LR, DT, RF, XGB, LGBM, SVM, MLP, LSTM, AE)"]
    QACIN["QACIN Multi-Branch Network<br/>(Crypto + Temporal + Quantum + Attention)"]
    SHAP["SHAP TreeExplainer<br/>(Global & Local XAI)"]
  end

  subgraph Domain["3. Domain & Governance Engines"]
    QTM["Quantum Threat Engine<br/>(Mosca / Shor / Grover)"]
    BC["PQC Blockchain Testbed<br/>(Hybrid + Policy Epochs + .sol)"]
    RAG["Source-Grounded Legal RAG<br/>(FAISS / Qdrant-ready)"]
    GOV["4-Dimension Governance<br/>(Crypto · AI · Blockchain · Legal)"]
  end

  subgraph App["4. Delivery Layer"]
    API["FastAPI Backend<br/>(REST + PDF/CSV Exports)"]
    UI["React + TypeScript + Tailwind<br/>+ Plotly Dashboard (12 Views)"]
  end

  OSSL --> PQCTID
  PQC --> BC
  PQCTID --> BASE
  PQCTID --> QACIN
  BASE --> SHAP
  QACIN --> API
  BASE --> API
  SHAP --> API
  QTM --> API
  BC --> API
  RAG --> GOV
  GOV --> API
  API --> UI
```

## QACIN Multi-Task Architecture

```mermaid
flowchart TD
  XC["Branch 1: Cryptographic Config Encoder<br/>(Residual MLP + LayerNorm)"]
  XT["Branch 2: Temporal Threat Encoder<br/>(LSTM / Gated Residual)"]
  XQ["Branch 3: Quantum Exposure Encoder<br/>(Residual MLP over Mosca/Shor/Grover)"]
  ATT["Branch 4: Multi-Head Cross-Branch<br/>Self-Attention Fusion (Ablatable)"]
  FUS["Shared Fusion Representation (128-d)"]

  XC --> ATT
  XT --> ATT
  XQ --> ATT
  ATT --> FUS

  FUS --> HA["Head A: Vulnerability Class (4-class)"]
  FUS --> HB["Head B: Anomaly Detection (binary)"]
  FUS --> HC["Head C: Quantum Exposure (4-class)"]
  FUS --> HD["Head D: Migration Priority (0–100)"]
  FUS --> HE["Head E: Risk Score (0–1)"]
  FUS --> HF["Head F: Compliance Control (15-class)"]
```

## Leakage-Free Validation Strategy
All baseline models, QACIN multi-seed runs (`42, 1337, 2025`), and ablation variants share the exact same deterministic **grouped 70/15/15 split by `system_id`** (6,500 unique entities, zero entity overlap between training, validation, and independent test sets).
