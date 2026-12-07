"""Document chunking utilities preserving citation metadata."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.ingestion import LoadedDocument

logger = logging.getLogger(__name__)


@dataclass
class DocumentChunk:
    """A single indexed text chunk with provenance metadata."""

    chunk_id: str
    filename: str
    page: int
    chunk_index: int
    text: str
    file_type: str = "txt"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_langchain_document(self) -> Document:
        """Convert to a LangChain `Document` preserving all metadata."""
        meta = {
            "chunk_id": self.chunk_id,
            "filename": self.filename,
            "page": self.page,
            "chunk_index": self.chunk_index,
            "file_type": self.file_type,
            **self.metadata,
        }
        return Document(page_content=self.text, metadata=meta)


def chunk_documents(
    documents: list[LoadedDocument],
    chunk_size: int = 800,
    chunk_overlap: int = 100,
) -> list[DocumentChunk]:
    """Split loaded documents into overlapping chunks while preserving page citations.

    Args:
        documents: List of `LoadedDocument` objects from ingestion.
        chunk_size: Maximum character length per chunk.
        chunk_overlap: Overlap characters between consecutive chunks.

    Returns:
        Ordered list of `DocumentChunk` items.
    """
    if chunk_size < 50:
        raise ValueError("chunk_size must be at least 50 characters.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[DocumentChunk] = []
    for doc in documents:
        doc_chunk_idx = 0
        for page in doc.pages:
            splits = splitter.split_text(page.text)
            for split_text in splits:
                cleaned = split_text.strip()
                if not cleaned:
                    continue
                chunk_id = f"{doc.filename}::p{page.page}::c{doc_chunk_idx}"
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        filename=doc.filename,
                        page=page.page,
                        chunk_index=doc_chunk_idx,
                        text=cleaned,
                        file_type=doc.file_type,
                        metadata={
                            "char_count": len(cleaned),
                            "citation": f"[{doc.filename} p.{page.page}]",
                        },
                    )
                )
                doc_chunk_idx += 1

    logger.info(
        "Created %d chunks across %d document(s) (size=%d, overlap=%d)",
        len(chunks),
        len(documents),
        chunk_size,
        chunk_overlap,
    )
    return chunks
