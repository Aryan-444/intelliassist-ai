"""Document ingestion and text preprocessing for PDF, TXT, and DOCX files.

Preserves filename and 1-based page metadata for verifiable citations and
raises friendly, user-readable errors for unsupported, oversize, or
empty/scanned files.
"""

from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

import fitz  # PyMuPDF
from docx import Document as DocxDocument
from pypdf import PdfReader

from src.config import SUPPORTED_EXTENSIONS

logger = logging.getLogger(__name__)


class DocumentIngestionError(Exception):
    """Base user-friendly exception for document ingestion failures."""


class UnsupportedFileError(DocumentIngestionError):
    """Raised when an uploaded file has an unsupported extension."""


class OversizeFileError(DocumentIngestionError):
    """Raised when a file exceeds the configured maximum upload size."""


class EmptyOrScannedDocumentError(DocumentIngestionError):
    """Raised when no extractable text is found (e.g., scanned image-only PDF)."""


@dataclass
class DocumentPage:
    """Extracted and normalized text for a single page/section of a document."""

    filename: str
    page: int
    text: str
    file_type: str


@dataclass
class LoadedDocument:
    """Full extracted representation of a single uploaded or local file."""

    filename: str
    file_type: str
    size_bytes: int
    pages: list[DocumentPage] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        """Return concatenated cleaned text across all pages."""
        return "\n\n".join(p.text for p in self.pages if p.text)

    @property
    def page_count(self) -> int:
        """Return the number of non-empty pages extracted."""
        return len(self.pages)


def clean_text(raw: str) -> str:
    """Normalize whitespace, control characters, and line endings in extracted text."""
    if not raw:
        return ""
    text = raw.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    # Collapse excessive spaces/tabs on a line while preserving paragraph breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def _extract_pdf_bytes(data: bytes, filename: str) -> list[DocumentPage]:
    """Extract per-page text from PDF bytes using PyMuPDF with pypdf fallback."""
    pages: list[DocumentPage] = []

    def _unwrap_pdf_lines(raw_text: str) -> str:
        cleaned = clean_text(raw_text)
        if not cleaned:
            return ""
        # Join visual PDF line wraps while preserving paragraph breaks and section lines
        lines = cleaned.split("\n")
        merged: list[str] = []
        for ln in lines:
            if not merged:
                merged.append(ln)
            elif not ln or not merged[-1]:
                merged.append(ln)
            elif merged[-1].endswith((".", ":", "?", "!")):
                merged.append(ln)
            else:
                merged[-1] = f"{merged[-1]} {ln}"
        return "\n".join(merged).strip()

    try:
        with fitz.open(stream=data, filetype="pdf") as pdf_doc:
            for idx, page in enumerate(pdf_doc, start=1):
                cleaned = _unwrap_pdf_lines(page.get_text("text") or "")
                if cleaned:
                    pages.append(
                        DocumentPage(
                            filename=filename,
                            page=idx,
                            text=cleaned,
                            file_type="pdf",
                        )
                    )
    except Exception as exc:
        logger.warning("PyMuPDF failed on %s (%s); falling back to pypdf", filename, exc)
        reader = PdfReader(io.BytesIO(data))
        for idx, page in enumerate(reader.pages, start=1):
            cleaned = _unwrap_pdf_lines(page.extract_text() or "")
            if cleaned:
                pages.append(
                    DocumentPage(
                        filename=filename,
                        page=idx,
                        text=cleaned,
                        file_type="pdf",
                    )
                )

    if not pages:
        raise EmptyOrScannedDocumentError(
            f"'{filename}' appears to be empty or a scanned image-only PDF with no selectable text. "
            "Please upload a searchable PDF or convert it using OCR first."
        )
    return pages


def _extract_txt_bytes(data: bytes, filename: str) -> list[DocumentPage]:
    """Decode TXT bytes with UTF-8/UTF-8-SIG and latin-1 fallback."""
    text = ""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    cleaned = clean_text(text)
    if not cleaned:
        raise EmptyOrScannedDocumentError(
            f"'{filename}' is empty or contains no readable text."
        )
    return [DocumentPage(filename=filename, page=1, text=cleaned, file_type="txt")]


def _extract_docx_bytes(data: bytes, filename: str) -> list[DocumentPage]:
    """Extract paragraphs and table text from a DOCX file."""
    doc = DocxDocument(io.BytesIO(data))
    parts: list[str] = []

    for para in doc.paragraphs:
        t = para.text.strip()
        if t:
            parts.append(t)

    for table in doc.tables:
        for row in table.rows:
            row_cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            row_text = " | ".join(c for c in row_cells if c)
            if row_text:
                parts.append(row_text)

    cleaned = clean_text("\n".join(parts))
    if not cleaned:
        raise EmptyOrScannedDocumentError(
            f"'{filename}' contains no extractable text or tables."
        )
    return [DocumentPage(filename=filename, page=1, text=cleaned, file_type="docx")]


def ingest_bytes(
    filename: str,
    data: bytes,
    max_file_size_mb: int = 25,
) -> LoadedDocument:
    """Validate and extract text from raw file bytes.

    Args:
        filename: Original filename including extension.
        data: File contents as bytes.
        max_file_size_mb: Maximum allowed upload size in megabytes.

    Returns:
        LoadedDocument containing cleaned per-page text.

    Raises:
        UnsupportedFileError: Extension is not `.pdf`, `.txt`, or `.docx`.
        OversizeFileError: File exceeds `max_file_size_mb`.
        EmptyOrScannedDocumentError: File has zero extractable text.
    """
    safe_name = Path(filename).name
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileError(
            f"Unsupported file type '{ext or 'unknown'}' for '{safe_name}'. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
        )

    max_bytes = max_file_size_mb * 1024 * 1024
    if len(data) > max_bytes:
        size_mb = len(data) / (1024 * 1024)
        raise OversizeFileError(
            f"'{safe_name}' is {size_mb:.1f} MB, exceeding the {max_file_size_mb} MB limit."
        )

    if len(data) == 0:
        raise EmptyOrScannedDocumentError(f"'{safe_name}' is 0 bytes (empty file).")

    if ext == ".pdf":
        pages = _extract_pdf_bytes(data, safe_name)
    elif ext == ".txt":
        pages = _extract_txt_bytes(data, safe_name)
    else:
        pages = _extract_docx_bytes(data, safe_name)

    logger.info("Ingested '%s' (%s): %d non-empty page(s)", safe_name, ext, len(pages))
    return LoadedDocument(
        filename=safe_name,
        file_type=ext.lstrip("."),
        size_bytes=len(data),
        pages=pages,
    )


def ingest_file(path: str | Path, max_file_size_mb: int = 25) -> LoadedDocument:
    """Ingest a local file path."""
    file_path = Path(path)
    if not file_path.exists():
        raise DocumentIngestionError(f"File not found: '{file_path}'.")
    return ingest_bytes(
        filename=file_path.name,
        data=file_path.read_bytes(),
        max_file_size_mb=max_file_size_mb,
    )


def ingest_uploaded_file(
    uploaded_file: BinaryIO,
    filename: str | None = None,
    max_file_size_mb: int = 25,
) -> LoadedDocument:
    """Ingest a Streamlit `UploadedFile` or generic binary file-like object."""
    name = filename or getattr(uploaded_file, "name", "uploaded_document.txt")
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)
    data = uploaded_file.read()
    return ingest_bytes(filename=name, data=data, max_file_size_mb=max_file_size_mb)
