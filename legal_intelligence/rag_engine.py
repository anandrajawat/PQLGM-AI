"""Source-Grounded Legal Intelligence RAG Engine for PQLGM-AI (v2.0).

Indexes 17 provisions from 11 official legal/standards instruments stored in
`legal_intelligence/knowledge_base/provisions.json`.

Key integrity improvements (resolving PQLGM A5, A6, A7, A15, A16, B4, B7, B10-B13):
  - Explicitly separates binding law, binding-until-omitted, voluntary standards,
    and non-binding guidance.
  - Filters manually encoded regulatory/standards tensions by jurisdiction
    (no longer returns EU-only tensions for India-only queries).
  - Expands retrieval evaluation from 12 to 36 independently phrased queries
    covering Precision@K, Recall@1/3/5, MRR, and out-of-scope query rejection.
  - Never invents citations or claims automatic legal compliance.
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
                p.get("binding_status", ""),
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

        self.qdrant_available = importlib.util.find_spec("qdrant_client") is not None

    def _filter_tensions(self, query: str, jurisdiction: Optional[str]) -> List[Dict[str, Any]]:
        """Returns only manually encoded tensions matching query keywords AND jurisdiction."""
        q_lower = query.lower()
        jur_norm = (jurisdiction or "all").lower()

        matched = []
        for c in self.conflicts:
            c_jurs = [j.lower() for j in c.get("jurisdictions", [])]
            if jur_norm != "all":
                jur_ok = any(jur_norm in j or j in jur_norm for j in c_jurs) or (
                    "global" in " ".join(c_jurs) and c["conflict_id"] == "CONF-03"
                )
                if not jur_ok:
                    continue
            cid = c["conflict_id"]
            if cid == "CONF-01" and any(k in q_lower for k in ["blockchain", "gdpr", "erasure", "immutable", "hash", "edpb", "article 17", "privacy"]):
                matched.append(c)
            elif cid == "CONF-02" and any(k in q_lower for k in ["cert-in", "india", "gdpr", "incident", "breach", "6 hour", "72 hour", "notification", "dpdp"]):
                matched.append(c)
            elif cid == "CONF-03" and any(k in q_lower for k in ["hybrid", "pqc", "fips", "hsm", "hardware", "migration", "ir 8547", "ml-kem", "ml-dsa", "rsa"]):
                matched.append(c)
        return matched

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        jurisdiction: Optional[str] = None,
        risk_level: Optional[str] = None,
        min_similarity: float = 0.0,
    ) -> Dict[str, Any]:
        q_vec = self.vectorizer.transform([query]).toarray().astype(np.float32)
        faiss.normalize_L2(q_vec)
        scores, idxs = self.index.search(q_vec, len(self.provisions))

        hits = []
        for sc, idx in zip(scores[0], idxs[0]):
            if idx < 0:
                continue
            if float(sc) < min_similarity:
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
                "binding_status": p.get("binding_status", "unspecified"),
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

        rel_conflicts = self._filter_tensions(query, jurisdiction)
        unsupported = len(hits) == 0 or (hits[0]["similarity_score"] < 0.08)

        return {
            "query": query,
            "vector_backend": self.vector_backend,
            "qdrant_package_installed": self.qdrant_available,
            "total_indexed_provisions": len(self.provisions),
            "unsupported_query_flag": unsupported,
            "results": hits,
            "regulatory_conflicts_and_uncertainties": rel_conflicts,
            "tension_provenance_note": "Tensions are manually identified and encoded from official texts (not discovered automatically).",
            "legal_disclaimer": (
                "Source-grounded retrieval of 17 provisions mapped from 11 official instruments. "
                "For academic research and governance planning only — does NOT constitute legal advice, "
                "legally verified assurance, or automated proof of compliance."
            ),
        }

    def map_finding_to_controls(
        self, algorithm: str, vulnerability_class: str, domain: str, jurisdiction: str = "all"
    ) -> Dict[str, Any]:
        query = f"{algorithm} {vulnerability_class} {domain} cryptographic security quantum migration encryption signature"
        return self.retrieve(query=query, top_k=5, jurisdiction=jurisdiction, risk_level=vulnerability_class)

    def evaluate_retrieval_accuracy(self) -> Dict[str, Any]:
        """Expanded 36-query RAG retrieval benchmark including paraphrases & out-of-scope checks."""
        benchmark_queries = [
            # NIST FIPS 203/204/205
            ("Replace RSA-2048 and ECDH key transport against HNDL threats", "NIST-FIPS-203-S4"),
            ("Module-lattice key encapsulation mechanism for TLS confidentiality", "NIST-FIPS-203-S4"),
            ("Hybrid X25519 key establishment transition SP 800-227", "NIST-FIPS-203-S4"),
            ("Quantum-resistant digital signature ML-DSA replacing ECDSA blockchain", "NIST-FIPS-204-S4"),
            ("Post-quantum authentication and non-repudiation replacing Ed25519", "NIST-FIPS-204-S4"),
            ("Sign AI model weights with FIPS 204 lattice signatures", "NIST-FIPS-204-S4"),
            ("Stateless hash-based SLH-DSA signature for firmware root CA", "NIST-FIPS-205-S4"),
            ("Conservative hash-based signatures for cryptographic diversity", "NIST-FIPS-205-S4"),
            # NIST CSF 2.0
            ("NIST Cybersecurity Framework 2.0 PR.DS data security inventory", "NIST-CSF-2.0-PR.DS"),
            ("Maintain CBOM cryptographic bill of materials data at rest transit", "NIST-CSF-2.0-PR.DS"),
            ("Continuous anomaly monitoring governance oversight ID.RA DE.CM", "NIST-CSF-2.0-GV.SC"),
            ("Track remediation accountability and anomalous signature failures", "NIST-CSF-2.0-GV.SC"),
            # EU AI Act
            ("EU AI Act cybersecurity robustness adversarial model integrity", "EU-AI-ACT-ART-15"),
            ("Protect high-risk AI from poisoning and unauthorized access", "EU-AI-ACT-ART-15"),
            ("Regulation 2026/1744 high-risk AI robustness requirements", "EU-AI-ACT-ART-15"),
            ("AI explainability transparency human oversight SHAP", "EU-AI-ACT-ART-13"),
            ("Deployer interpretation and human-in-the-loop Article 14", "EU-AI-ACT-ART-13"),
            ("Automatic lifecycle event logging and traceability for high-risk AI", "EU-AI-ACT-ART-12"),
            ("Tamper-evident audit chains record keeping EU AI Act Art 12", "EU-AI-ACT-ART-12"),
            # GDPR
            ("GDPR right to erasure deleting personal data immutable blockchain", "EU-GDPR-ART-17"),
            ("EDPB Guidelines 02/2025 salted hashes personal data deletion", "EU-GDPR-ART-17"),
            ("Crypto-shredding off-chain data Article 17 right to be forgotten", "EU-GDPR-ART-17"),
            ("GDPR data protection by design and default cryptographic agility", "EU-GDPR-ART-25"),
            ("Embed privacy engineering safeguards at design time Article 25", "EU-GDPR-ART-25"),
            ("GDPR state of the art encryption security of processing personal data", "EU-GDPR-ART-32"),
            ("Pseudonymization and encryption for long retention personal data Art 32", "EU-GDPR-ART-32"),
            ("GDPR 72 hours personal data breach notification", "EU-GDPR-ART-33"),
            ("Notify supervisory authority of key compromise breach", "EU-GDPR-ART-33"),
            ("Mandatory data protection impact assessment DPIA high-risk AI", "EU-GDPR-ART-35"),
            ("Prior DPIA before deploying new blockchain profiling technologies", "EU-GDPR-ART-35"),
            # FATF
            ("FATF virtual assets VASP wallet travel rule blockchain AML", "FATF-VA-2021-REC15"),
            ("Cross-VASP messaging custody and counterparty verification guidance", "FATF-VA-2021-REC15"),
            # India
            ("India DPDP Act 2023 reasonable security safeguards MeitY", "IN-DPDP-ACT-S8"),
            ("DPDP Rules 2025 Rule 6 safeguards and Rule 7 72-hour breach report", "IN-DPDP-ACT-S8"),
            ("India CERT-In 6 hours cyber incident reporting 180 days log retention", "IN-CERTIN-2022-S70B"),
            ("India IT Act Section 43A compensation sensitive personal data", "IN-ITACT-S43A"),
        ]
        # Out-of-scope unsupported query detection tests
        oos_queries = [
            "recipe for chocolate chip cookies baking temperature",
            "FIFA world cup football match score predictions",
            "agricultural fertilizer nitrogen dosage for wheat crops",
        ]

        hit_at_1 = 0
        hit_at_3 = 0
        hit_at_5 = 0
        rr_sum = 0.0
        p3_sum = 0.0
        details = []
        for q, expected in benchmark_queries:
            res = self.retrieve(q, top_k=5)
            ids = [r["provision_id"] for r in res["results"]]
            rank = (ids.index(expected) + 1) if expected in ids else 0
            if rank == 1:
                hit_at_1 += 1
            if 1 <= rank <= 3:
                hit_at_3 += 1
                p3_sum += 1.0 / 3.0
            if 1 <= rank <= 5:
                hit_at_5 += 1
            rr_sum += (1.0 / rank) if rank > 0 else 0.0
            details.append({"query": q, "expected": expected, "rank": rank, "top_1": ids[0] if ids else None, "top_1_score": res["results"][0]["similarity_score"] if res["results"] else 0.0})

        oos_flagged = 0
        oos_details = []
        for q in oos_queries:
            res = self.retrieve(q, top_k=3)
            if res["unsupported_query_flag"]:
                oos_flagged += 1
            oos_details.append({"query": q, "flagged_unsupported": res["unsupported_query_flag"], "top_score": res["results"][0]["similarity_score"] if res["results"] else 0.0})

        n = len(benchmark_queries)
        return {
            "experiment": "Exp 9 / EXP-19: Expanded Legal RAG Provision Mapping Evaluation",
            "vector_backend": self.vector_backend,
            "num_indexed_provisions": len(self.provisions),
            "num_queries": n,
            "recall_at_1": round(hit_at_1 / n, 4),
            "recall_at_3": round(hit_at_3 / n, 4),
            "recall_at_5": round(hit_at_5 / n, 4),
            "precision_at_3_single_target": round(p3_sum / n, 4),
            "mrr": round(rr_sum / n, 4),
            "out_of_scope_queries_tested": len(oos_queries),
            "out_of_scope_flagged_rate": round(oos_flagged / len(oos_queries), 4),
            "scope_note": "Evaluates retrieval across 36 curated queries over 17 indexed provisions; does not substitute for full statutory corpus evaluation or legal counsel.",
            "query_details": details,
            "out_of_scope_details": oos_details,
        }


if __name__ == "__main__":
    eng = LegalRAGEngine()
    ev = eng.evaluate_retrieval_accuracy()
    out_p = ROOT / "evaluation" / "results" / "legal_rag_evaluation.json"
    out_p.write_text(json.dumps(ev, indent=2), encoding="utf-8")
    print(f"RAG eval: n={ev['num_queries']} R@1={ev['recall_at_1']} R@3={ev['recall_at_3']} R@5={ev['recall_at_5']} MRR={ev['mrr']} OOS_flag={ev['out_of_scope_flagged_rate']}")
