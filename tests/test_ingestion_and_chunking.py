"""Tests for document ingestion, friendly errors, and chunking."""

from __future__ import annotations

import fitz
import pytest

from src.chunking import chunk_documents
from src.config import AppConfig
from src.ingestion import (
    EmptyOrScannedDocumentError,
    OversizeFileError,
    UnsupportedFileError,
    ingest_bytes,
    ingest_file,
)


def test_ingest_sample_documents() -> None:
    cfg = AppConfig.from_env()
    txt_doc = ingest_file(cfg.sample_docs_dir / "intelliassist_study_notes.txt")
    pdf_doc = ingest_file(cfg.sample_docs_dir / "campus_research_policy_2026.pdf")
    docx_doc = ingest_file(cfg.sample_docs_dir / "enterprise_ai_sop.docx")

    assert txt_doc.page_count == 1
    assert "Reciprocal Rank Fusion" in txt_doc.full_text

    assert pdf_doc.page_count == 4
    assert pdf_doc.pages[1].page == 2
    assert "$150 USD" in pdf_doc.pages[1].text

    assert docx_doc.page_count == 1
    # Verify table text was also extracted
    assert "Lite (Default)" in docx_doc.full_text
    assert "< 3.5 seconds" in docx_doc.full_text


def test_friendly_errors_unsupported_oversize_empty() -> None:
    with pytest.raises(UnsupportedFileError, match="Unsupported file type"):
        ingest_bytes("malware.exe", b"binary")

    with pytest.raises(OversizeFileError, match="exceeding the 1 MB limit"):
        ingest_bytes("big.txt", b"a" * (2 * 1024 * 1024), max_file_size_mb=1)

    with pytest.raises(EmptyOrScannedDocumentError, match="0 bytes"):
        ingest_bytes("empty.txt", b"")

    # Create a 1-page blank PDF (simulates scanned image-only PDF with no text layer)
    blank_pdf = fitz.open()
    blank_pdf.new_page()
    pdf_bytes = blank_pdf.tobytes()
    blank_pdf.close()
    with pytest.raises(EmptyOrScannedDocumentError, match="scanned image-only PDF"):
        ingest_bytes("scanned.pdf", pdf_bytes)


def test_chunking_preserves_metadata_and_validates_params() -> None:
    cfg = AppConfig.from_env()
    pdf_doc = ingest_file(cfg.sample_docs_dir / "campus_research_policy_2026.pdf")
    chunks = chunk_documents([pdf_doc], chunk_size=400, chunk_overlap=100)

    assert len(chunks) >= 4
    pages_seen = {c.page for c in chunks}
    assert {1, 2, 3, 4}.issubset(pages_seen)
    assert all(c.filename == "campus_research_policy_2026.pdf" for c in chunks)
    assert all(c.metadata.get("citation") == f"[{c.filename} p.{c.page}]" for c in chunks)

    with pytest.raises(ValueError):
        chunk_documents([pdf_doc], chunk_size=200, chunk_overlap=200)
