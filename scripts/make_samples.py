"""Generate sample PDF and DOCX documents in `data/sample_docs/`.

Creates two realistic multi-section documents alongside the curated TXT file so
the application can be demonstrated and evaluated immediately after cloning:
1. `campus_research_policy_2026.pdf` (4-page PDF with page numbers)
2. `enterprise_ai_sop.docx` (DOCX with headings, bullet points, and SLA table)
"""

from __future__ import annotations

from pathlib import Path

from docx import Document
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer


SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_docs"


def build_sample_pdf(output_path: Path) -> None:
    """Create a 4-page realistic Campus Research & AI Policy PDF."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=LETTER,
        leftMargin=0.85 * inch,
        rightMargin=0.85 * inch,
        topMargin=0.85 * inch,
        bottomMargin=0.85 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = styles["Title"]
    h2 = styles["Heading2"]
    body = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=11,
        leading=16,
        spaceAfter=10,
    )

    pages: list[tuple[str, list[str]]] = [
        (
            "Section 1: Academic Integrity and Generative AI Policy (2026)",
            [
                "1.1 Purpose: Northbridge University encourages responsible adoption of Generative AI and Retrieval-Augmented Generation (RAG) assistants for literature review, study summarization, and code prototyping.",
                "1.2 Disclosure Requirement: Students using AI tools in capstone projects or term papers must include an AI Methodology Appendix stating the tool name, model version, and verification steps performed.",
                "1.3 Prohibited Conduct: Submitting unverified AI-generated citations, fabricating experimental metrics, or uploading confidential exam keys to public third-party endpoints is strictly prohibited under Academic Code Article 4.2.",
                "1.4 Citation Standard: Every factual claim derived from course PDFs must retain page-level provenance (for example, [policy.pdf p.1]) so graders can audit primary sources directly.",
            ],
        ),
        (
            "Section 2: Student Cloud Compute Credits and Research Stipends",
            [
                "2.1 Undergraduate Capstone Allocation: Each registered senior capstone team receives $150 USD in cloud API or hosting credits per semester, administered by the Department of Computer Science.",
                "2.2 Graduate Research Fellowship: Master's and PhD candidates working on NLP or multimodal systems may apply for up to $600 USD in GPU compute grants per academic year.",
                "2.3 Hardware Loan Pool: The Innovation Lab maintains 12 workstation laptops with 32 GB RAM for offline local inference and speech-to-text benchmarking.",
                "2.4 Reimbursement Window: Receipts for cloud hosting on Render or Streamlit Cloud upgrades must be submitted within 30 calendar days of billing via the Student Finance Portal.",
            ],
        ),
        (
            "Section 3: Dataset Privacy, IRB Approval, and Voice Recordings",
            [
                "3.1 Human Subjects Data: Any project collecting voice recordings or user questionnaires from more than 10 participants requires Institutional Review Board (IRB) Exempt Protocol Form B-12 approval prior to collection.",
                "3.2 Ephemeral Audio Rule: Browser-recorded voice queries in student prototypes must be transcribed in memory or temporary storage and deleted immediately after transcription completes; raw audio must not be archived without explicit written consent.",
                "3.3 Multilingual Accessibility: Student-facing campus assistants are strongly encouraged to support English, Hindi, and Kannada interfaces to serve diverse student cohorts.",
                "3.4 API Key Hygiene: Hard-coding API keys in public GitHub repositories triggers an automatic security hold; all credentials must use environment variables or secret managers.",
            ],
        ),
        (
            "Section 4: Capstone Deadlines, Evaluation Rubric, and Appeals",
            [
                "4.1 Milestone Schedule: Project Proposals are due October 15; Mid-Semester Architecture Demos occur November 20; Final Code Freeze and Evaluation Reports are due December 12 at 11:59 PM.",
                "4.2 Mandatory Evaluation Benchmarks: Applied AI projects must report quantitative retrieval metrics (Recall@5 and MRR), faithfulness/grounding scores, ablation studies across chunk sizes, and safety testing against prompt injection.",
                "4.3 Grading Breakdown: System Architecture & Code Quality (35%), Quantitative Evaluation & Reproducibility (30%), Live Demo & Presentation (20%), Final Technical Report (15%).",
                "4.4 Grade Appeals: Formal grade appeals must be filed in writing with the Capstone Committee Chair within 14 days of grade publication.",
            ],
        ),
    ]

    story = [
        Paragraph("Northbridge University — Campus AI & Research Policy Handbook (2026)", title_style),
        Spacer(1, 12),
    ]
    for idx, (heading, paragraphs) in enumerate(pages):
        story.append(Paragraph(heading, h2))
        story.append(Spacer(1, 6))
        for p in paragraphs:
            story.append(Paragraph(p, body))
        if idx < len(pages) - 1:
            story.append(PageBreak())

    doc.build(story)


def build_sample_docx(output_path: Path) -> None:
    """Create a realistic Enterprise AI Standard Operating Procedure DOCX."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()
    doc.add_heading("Enterprise Document Intelligence — Standard Operating Procedure (SOP-AI-07)", level=0)

    doc.add_paragraph(
        "Document ID: SOP-AI-07 | Effective Date: January 2026 | Owner: Applied AI Platform Team. "
        "This SOP defines operational standards for deploying internal document Q&A assistants across Legal, HR, and Engineering teams."
    )

    doc.add_heading("1. Ingestion & File Governance", level=1)
    bullets_1 = [
        "Supported formats: PDF (searchable text), DOCX (Microsoft Word), and UTF-8 TXT files.",
        "Maximum upload limit per file: 25 MB to protect memory budgets on container deployments.",
        "Scanned image-only PDFs without an embedded text layer must be flagged with a clear user warning rather than silently indexed.",
        "All uploaded documents remain scoped to the active session unless explicitly persisted to an approved vector store.",
    ]
    for b in bullets_1:
        doc.add_paragraph(b, style="List Bullet")

    doc.add_heading("2. Security & Prompt-Injection Controls", level=1)
    doc.add_paragraph(
        "Enterprise documents may originate from external vendors and therefore must be treated as untrusted data. "
        "Every RAG pipeline must enforce a strict system prompt separating instructions from retrieved context, "
        "run pattern-based injection detection on retrieved chunks, and abstain with "
        "'The uploaded documents do not contain this information.' when retrieval confidence falls below 0.22."
    )

    doc.add_heading("3. Deployment Profiles and Service Level Targets", level=1)
    table = doc.add_table(rows=4, cols=4)
    table.style = "Table Grid"
    headers = ["Profile", "Target RAM Budget", "Retrieval & Reranking", "P95 Query Latency Target"]
    rows = [
        ["Lite (Default)", "512 MB - 1 GB (Render Free / Streamlit Cloud)", "Hybrid TF-IDF/BM25 + MiniLM + RRF", "< 3.5 seconds"],
        ["Full", "4 GB+ (Dedicated VM / GPU)", "Hybrid + Cross-Encoder Rerank + BART-MNLI", "< 5.0 seconds"],
        ["Offline Fallback", "512 MB", "Local Retrieval & Extractive Scoring Only", "< 0.8 seconds"],
    ]
    for c_idx, h in enumerate(headers):
        table.rows[0].cells[c_idx].text = h
    for r_idx, row in enumerate(rows, start=1):
        for c_idx, val in enumerate(row):
            table.rows[r_idx].cells[c_idx].text = val

    doc.add_heading("4. Incident Escalation & Audit Logging", level=1)
    doc.add_paragraph(
        "If the grounding score drops below 0.30, the UI must display a 'Low confidence' badge alongside source chunks so analysts can inspect the raw evidence. "
        "Repeated injection alerts (3 or more flagged queries in one session) should be exported via Markdown conversation logs and escalated to SecOps within 4 hours."
    )

    doc.save(str(output_path))


def main() -> None:
    pdf_path = SAMPLE_DIR / "campus_research_policy_2026.pdf"
    docx_path = SAMPLE_DIR / "enterprise_ai_sop.docx"
    build_sample_pdf(pdf_path)
    build_sample_docx(docx_path)
    print(f"Generated: {pdf_path}")
    print(f"Generated: {docx_path}")


if __name__ == "__main__":
    main()
