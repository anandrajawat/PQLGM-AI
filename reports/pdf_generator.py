"""ReportLab PDF & CSV Research Report Generator for PQLGM-AI."""
from __future__ import annotations

import datetime as dt
import io
import json
from pathlib import Path
from typing import Any, Dict

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent.parent


def _load_json(rel: str) -> Dict[str, Any]:
    p = ROOT / rel
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def build_executive_pdf() -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40)
    styles = getSampleStyleSheet()
    title_s = ParagraphStyle("TitleCustom", parent=styles["Heading1"], fontSize=16, textColor=colors.HexColor("#0f172a"), spaceAfter=6)
    h2_s = ParagraphStyle("H2Custom", parent=styles["Heading2"], fontSize=12, textColor=colors.HexColor("#1e3a8a"), spaceBefore=12, spaceAfter=6)
    body_s = ParagraphStyle("BodyCustom", parent=styles["BodyText"], fontSize=9.2, leading=13, textColor=colors.HexColor("#1e293b"))
    note_s = ParagraphStyle("NoteCustom", parent=styles["BodyText"], fontSize=8, leading=11, textColor=colors.HexColor("#475569"))

    story = []
    story.append(Paragraph("PQLGM-AI: Post-Quantum Cryptographic Intelligence & Governance Report", title_s))
    story.append(Paragraph(f"Generated UTC: {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')} | Platform v2.0.0", note_s))
    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "This report consolidates experimentally measured OpenSSL 4.1.0 cryptographic benchmarks, "
        "PQClean PQC blockchain transaction verification results, leakage-free baseline ML and QACIN "
        "multi-task evaluations on the 250,000-record PQCTID dataset, and source-grounded legal mappings.",
        body_s,
    ))

    # Dataset Summary
    manifest = _load_json("datasets/dataset_manifest.json")
    if manifest:
        story.append(Paragraph("1. PQCTID Dataset Summary", h2_s))
        rows = [["Domain", "Records"]]
        for k, v in manifest.get("domain_counts", {}).items():
            rows.append([k, f"{v:,}"])
        rows.append(["TOTAL INTEGRATED", f"{manifest.get('total_records', 0):,}"])
        t = Table(rows, colWidths=[3.5 * inch, 1.5 * inch])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#e2e8f0")),
            ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
        ]))
        story.append(t)

    # Model Evaluation Summary
    base_eval = _load_json("evaluation/results/baseline_evaluation.json")
    qacin_eval = _load_json("evaluation/results/qacin_evaluation.json")
    if base_eval or qacin_eval:
        story.append(Paragraph("2. Vulnerability Classification (Held-Out Independent Test Set)", h2_s))
        rows = [["Model", "Accuracy", "Macro F1", "ROC-AUC", "ECE"]]
        for m in base_eval.get("tabular_baselines", {}).get("models", []):
            rows.append([m["model"], f"{m['accuracy']:.4f}", f"{m['macro_f1']:.4f}", f"{m['roc_auc_ovr_macro']:.4f}", f"{m['ece']:.4f}"])
        if qacin_eval.get("full_qacin_seed42"):
            qa = qacin_eval["full_qacin_seed42"]["head_a_vulnerability"]
            rows.append(["QACIN (Proposed, seed=42)", f"{qa['accuracy']:.4f}", f"{qa['macro_f1']:.4f}", f"{qa['roc_auc_ovr_macro']:.4f}", f"{qa['ece']:.4f}"])
        t = Table(rows, colWidths=[2.3 * inch, 0.9 * inch, 0.9 * inch, 0.9 * inch, 0.8 * inch])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ]))
        story.append(t)

    # Blockchain Summary
    bc = _load_json("benchmarking/results/blockchain_experiment_results.json")
    if bc:
        story.append(Paragraph("3. Experimental PQC Blockchain Verification Overhead", h2_s))
        rows = [["Algorithm", "Sig Bytes", "Verify (µs)", "TPS (1-core)", "Est. Gas*"]]
        for r in bc.get("algorithm_benchmarks", []):
            rows.append([r["algorithm"], f"{r['signature_bytes']:,}", f"{r['mean_verify_us']:.1f}", f"{r['verify_only_tps_single_core']:,.0f}", f"{r['estimated_evm_calldata_gas']:,}"])
        t = Table(rows, colWidths=[2.0 * inch, 0.9 * inch, 0.9 * inch, 1.0 * inch, 1.0 * inch])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ]))
        story.append(t)
        story.append(Spacer(1, 4))
        story.append(Paragraph("*EVM calldata gas is an analytical estimate (21,000 + 16*bytes), separate from real verification latency.", note_s))

    story.append(Spacer(1, 12))
    story.append(Paragraph("Scientific Integrity & Limitations", h2_s))
    story.append(Paragraph(
        "• Theoretical quantum exposure (Shor/Grover/HNDL) does NOT indicate observed real-world quantum attacks.\n"
        "• Synthetic deployment telemetry and compliance assessments are explicitly tagged in PQCTID.\n"
        "• ML prediction confidence does NOT constitute mathematical proof of cryptographic security.\n"
        "• Legal RAG recommendations are source-grounded research aids, not legal advice or automatic compliance certification.",
        note_s,
    ))
    doc.build(story)
    return buf.getvalue()
