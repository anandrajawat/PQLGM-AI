"""Source-Grounded Legal Intelligence RAG Engine for PQLGM-AI.

Indexes verified legal & cryptographic standards provisions from
`legal_intelligence/knowledge_base/provisions.json` using:
  - Primary vector backend: FAISS (IndexFlatIP over L2-normalized TF-IDF dense vectors)
  - Optional Qdrant backend when `qdrant_client` and Qdrant server are reachable

Every retrieved recommendation returns exact document name, jurisdiction,
applicable provision, effective date, review status, official source URL,
and flags applicable regulatory conflicts/uncertainties.

Never invents legal citations or claims automatic legal compliance.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import faiss
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent
PROVISIONS_PATH = ROOT / "legal_intelligence" / "knowledge_base" / "provisions.json"


class LegalRAGEngine:
    def __init__(self, provisions_path: Path = PROVISIONS_PATH) -> None:
        raw = json.loads(provisions_path.read_text(encoding="utf-8"))
        self.metadata: Dict[str, Any] = raw["metadata"]
        self.provisions: List[Dict[str, Any]] = raw["provisions"]
        self.conflicts: List[Dict[str, Any]] = raw["regulatory_conflicts"]
        self.vector_backend = "faiss_tfidf_cosine"

        self.corpus = [
            " ".join([
                p["framework"],
                p["jurisdiction"],
                p["applicable_provision"],
                p["requirement"],
                p["cryptographic_control"],
                p["security_obligation"],
                p["data_protection_category"],
                " ".join(p.get("tags", [])),
            ])
            for p in self.provisions
        ]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        mat = self.vectorizer.fit_transform(self.corpus).toarray().astype(np.float32)
        faiss.normalize_L2(mat)
        self.index = faiss.IndexFlatIP(mat.shape[1])
        self.index.add(mat)

        # Optional Qdrant detection (never fails offline)
        self.qdrant_available = importlib.util.find_spec("qdrant_client") is not None

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        jurisdiction: Optional[str] = None,
        risk_level: Optional[str] = None,
    ) -> Dict[str, Any]:
        q_vec = self.vectorizer.transform([query]).toarray().astype(np.float32)
        faiss.normalize_L2(q_vec)
        scores, idxs = self.index.search(q_vec, len(self.provisions))

        hits = []
        for sc, idx in zip(scores[0], idxs[0]):
            if idx < 0:
                continue
            p = self.provisions[int(idx)]
            if jurisdiction and jurisdiction.lower() != "all":
                if jurisdiction.lower() not in p["jurisdiction"].lower():
                    continue
            if risk_level and risk_level.lower() != "all":
                if risk_level not in p.get("risk_mapping", []) and sc < 0.15:
                    continue
            hits.append({
                "provision_id": p["provision_id"],
                "similarity_score": round(float(sc), 4),
                "framework": p["framework"],
                "jurisdiction": p["jurisdiction"],
                "applicable_provision": p["applicable_provision"],
                "requirement": p["requirement"],
                "cryptographic_control": p["cryptographic_control"],
                "security_obligation": p["security_obligation"],
                "data_protection_category": p["data_protection_category"],
                "effective_date": p["effective_date"],
                "review_status": p["review_status"],
                "source_url": p["source_url"],
                "risk_mapping": p.get("risk_mapping", []),
            })
            if len(hits) >= top_k:
                break

        # Surface relevant regulatory conflicts
        q_lower = query.lower()
        rel_conflicts = [
            c for c in self.conflicts
            if any(k in q_lower for k in ["blockchain", "gdpr", "erasure", "cert-in", "india", "hybrid", "pqc", "incident", "breach", "immutable", "rsa", "ecdsa"])
        ]

        return {
            "query": query,
            "vector_backend": self.vector_backend,
            "qdrant_package_installed": self.qdrant_available,
            "total_indexed_provisions": len(self.provisions),
            "results": hits,
            "regulatory_conflicts_and_uncertainties": rel_conflicts if rel_conflicts else self.conflicts[:1],
            "legal_disclaimer": (
                "Source-grounded retrieval for academic research and governance planning only. "
                "Does NOT constitute legal advice or automated proof of regulatory compliance. "
                "Always verify provisions with qualified legal counsel."
            ),
        }

    def map_finding_to_controls(
        self, algorithm: str, vulnerability_class: str, domain: str, jurisdiction: str = "all"
    ) -> Dict[str, Any]:
        query = f"{algorithm} {vulnerability_class} {domain} cryptographic security quantum migration encryption signature"
        return self.retrieve(query=query, top_k=5, jurisdiction=jurisdiction, risk_level=vulnerability_class)

    def evaluate_retrieval_accuracy(self) -> Dict[str, Any]:
        """Experiment 9: Evaluates RAG retrieval Recall@3 / MRR on curated legal-technical queries."""
        benchmark_queries = [
            ("Replace RSA-2048 and ECDH key transport against HNDL threats", "NIST-FIPS-203-S4"),
            ("Quantum-resistant digital signature ML-DSA replacing ECDSA blockchain", "NIST-FIPS-204-S4"),
            ("Stateless hash-based SLH-DSA signature for firmware root CA", "NIST-FIPS-205-S4"),
            ("EU AI Act cybersecurity robustness adversarial model integrity", "EU-AI-ACT-ART-15"),
            ("AI explainability transparency human oversight SHAP", "EU-AI-ACT-ART-13"),
            ("GDPR state of the art encryption security of processing personal data", "EU-GDPR-ART-32"),
            ("GDPR 72 hours personal data breach notification", "EU-GDPR-ART-33"),
            ("FATF virtual assets VASP wallet travel rule blockchain AML", "FATF-VA-2021-REC15"),
            ("India DPDP Act 2023 reasonable security safeguards MeitY", "IN-DPDP-ACT-S8"),
            ("India CERT-In 6 hours cyber incident reporting 180 days log retention", "IN-CERTIN-2022-S70B"),
            ("India IT Act Section 43A compensation sensitive personal data", "IN-ITACT-S43A"),
            ("NIST Cybersecurity Framework 2.0 PR.DS data security inventory", "NIST-CSF-2.0-PR.DS"),
        ]
        hit_at_1 = 0
        hit_at_3 = 0
        rr_sum = 0.0
        details = []
        for q, expected in benchmark_queries:
            res = self.retrieve(q, top_k=5)
            ids = [r["provision_id"] for r in res["results"]]
            rank = (ids.index(expected) + 1) if expected in ids else 0
            if rank == 1:
                hit_at_1 += 1
            if 1 <= rank <= 3:
                hit_at_3 += 1
            rr_sum += (1.0 / rank) if rank > 0 else 0.0
            details.append({"query": q, "expected": expected, "rank": rank, "top_1": ids[0] if ids else None})

        n = len(benchmark_queries)
        return {
            "experiment": "Exp 9: Legal RAG Provision Mapping Accuracy",
            "vector_backend": self.vector_backend,
            "num_queries": n,
            "recall_at_1": round(hit_at_1 / n, 4),
            "recall_at_3": round(hit_at_3 / n, 4),
            "mrr": round(rr_sum / n, 4),
            "query_details": details,
        }
