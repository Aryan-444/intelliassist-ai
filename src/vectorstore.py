"""Vector store abstraction supporting FAISS (primary) and ChromaDB (selectable).

Controlled via `VECTOR_DB=faiss|chroma` in configuration or UI settings.
Both backends expose identical `add_chunks`, `similarity_search`, `clear`,
and `count` methods and return normalized `ScoredChunk` objects.
"""

from __future__ import annotations

import json
import logging
import shutil
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import faiss
import numpy as np

from src.chunking import DocumentChunk
from src.embeddings import EmbeddingService

logger = logging.getLogger(__name__)


@dataclass
class ScoredChunk:
    """A retrieved chunk accompanied by its similarity/fusion score and retriever tag."""

    chunk: DocumentChunk
    score: float
    retriever: str = "dense"


class VectorStoreBackend(ABC):
    """Abstract interface implemented by FAISS and Chroma vector stores."""

    backend_name: str

    @abstractmethod
    def add_chunks(self, chunks: Sequence[DocumentChunk]) -> int:
        """Embed and index chunks. Returns number of chunks added."""

    @abstractmethod
    def similarity_search(self, query: str, top_k: int = 5) -> list[ScoredChunk]:
        """Return top-k chunks ordered by descending cosine similarity."""

    @abstractmethod
    def clear(self) -> None:
        """Remove all indexed vectors and metadata."""

    @abstractmethod
    def count(self) -> int:
        """Return total number of indexed chunks."""


class FAISSStore(VectorStoreBackend):
    """Primary lightweight vector database using `faiss-cpu` IndexFlatIP."""

    backend_name = "faiss"

    def __init__(
        self,
        embedder: EmbeddingService,
        persist_dir: Path | None = None,
    ) -> None:
        self.embedder = embedder
        self.persist_dir = Path(persist_dir) if persist_dir else None
        self._index: faiss.IndexFlatIP | None = None
        self._chunks: list[DocumentChunk] = []

    def add_chunks(self, chunks: Sequence[DocumentChunk]) -> int:
        if not chunks:
            return 0
        texts = [c.text for c in chunks]
        vectors = self.embedder.embed_texts(texts)
        if vectors.shape[0] == 0:
            return 0
        dim = vectors.shape[1]
        if self._index is None:
            self._index = faiss.IndexFlatIP(dim)
        self._index.add(vectors)
        self._chunks.extend(chunks)
        logger.info("FAISS indexed %d chunks (total=%d)", len(chunks), len(self._chunks))
        return len(chunks)

    def similarity_search(self, query: str, top_k: int = 5) -> list[ScoredChunk]:
        if self._index is None or not self._chunks or top_k <= 0:
            return []
        q_vec = self.embedder.embed_query(query).reshape(1, -1)
        k = min(top_k, len(self._chunks))
        scores, indices = self._index.search(q_vec, k)
        results: list[ScoredChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._chunks):
                continue
            # Clamp cosine similarity to [0, 1] for downstream thresholding
            sim = float(max(0.0, min(1.0, score)))
            results.append(
                ScoredChunk(chunk=self._chunks[idx], score=sim, retriever="dense_faiss")
            )
        return results

    def save(self, directory: Path | None = None) -> None:
        """Persist FAISS index and chunk metadata to disk."""
        target = Path(directory) if directory else self.persist_dir
        if target is None or self._index is None:
            return
        target.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(target / "index.faiss"))
        serialized = [
            {
                "chunk_id": c.chunk_id,
                "filename": c.filename,
                "page": c.page,
                "chunk_index": c.chunk_index,
                "text": c.text,
                "file_type": c.file_type,
                "metadata": c.metadata,
            }
            for c in self._chunks
        ]
        (target / "chunks.json").write_text(
            json.dumps(serialized, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def load(self, directory: Path | None = None) -> bool:
        """Load persisted FAISS index and chunk metadata if present."""
        target = Path(directory) if directory else self.persist_dir
        if target is None:
            return False
        index_file = target / "index.faiss"
        meta_file = target / "chunks.json"
        if not index_file.exists() or not meta_file.exists():
            return False
        self._index = faiss.read_index(str(index_file))
        raw = json.loads(meta_file.read_text(encoding="utf-8"))
        self._chunks = [DocumentChunk(**item) for item in raw]
        return True

    def clear(self) -> None:
        self._index = None
        self._chunks = []
        if self.persist_dir and self.persist_dir.exists():
            shutil.rmtree(self.persist_dir, ignore_errors=True)

    def count(self) -> int:
        return len(self._chunks)


class ChromaStore(VectorStoreBackend):
    """Selectable ChromaDB vector database backend (`VECTOR_DB=chroma`)."""

    backend_name = "chroma"

    def __init__(
        self,
        embedder: EmbeddingService,
        persist_dir: Path | None = None,
        collection_name: str | None = None,
    ) -> None:
        import chromadb  # noqa: PLC0415

        self.embedder = embedder
        self.persist_dir = Path(persist_dir) if persist_dir else None
        self._collection_name = collection_name or f"intelliassist_{uuid.uuid4().hex[:8]}"

        if self.persist_dir is not None:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        else:
            self._client = chromadb.EphemeralClient()

        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: Sequence[DocumentChunk]) -> int:
        if not chunks:
            return 0
        texts = [c.text for c in chunks]
        vectors = self.embedder.embed_texts(texts).tolist()
        ids = [f"{c.chunk_id}::{uuid.uuid4().hex[:6]}" for c in chunks]
        metadatas = [
            {
                "chunk_id": c.chunk_id,
                "filename": c.filename,
                "page": int(c.page),
                "chunk_index": int(c.chunk_index),
                "file_type": c.file_type,
                "citation": c.metadata.get("citation", f"[{c.filename} p.{c.page}]"),
            }
            for c in chunks
        ]
        self._collection.add(
            ids=ids,
            embeddings=vectors,
            documents=texts,
            metadatas=metadatas,
        )
        logger.info("Chroma indexed %d chunks (total=%d)", len(chunks), self.count())
        return len(chunks)

    def similarity_search(self, query: str, top_k: int = 5) -> list[ScoredChunk]:
        total = self.count()
        if total == 0 or top_k <= 0:
            return []
        q_vec = self.embedder.embed_query(query).tolist()
        k = min(top_k, total)
        res = self._collection.query(
            query_embeddings=[q_vec],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        results: list[ScoredChunk] = []
        for text, meta, dist in zip(docs, metas, dists):
            # Chroma cosine distance is 1 - cosine_similarity
            sim = float(max(0.0, min(1.0, 1.0 - float(dist))))
            chunk = DocumentChunk(
                chunk_id=str(meta.get("chunk_id", "")),
                filename=str(meta.get("filename", "unknown")),
                page=int(meta.get("page", 1)),
                chunk_index=int(meta.get("chunk_index", 0)),
                text=str(text),
                file_type=str(meta.get("file_type", "txt")),
                metadata={"citation": meta.get("citation", "")},
            )
            results.append(ScoredChunk(chunk=chunk, score=sim, retriever="dense_chroma"))
        return results

    def clear(self) -> None:
        try:
            self._client.delete_collection(self._collection_name)
        except Exception:
            pass
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return int(self._collection.count())


def create_vector_store(
    backend: str,
    embedder: EmbeddingService,
    persist_dir: Path | None = None,
) -> VectorStoreBackend:
    """Instantiate the requested vector store (`faiss` or `chroma`)."""
    choice = (backend or "faiss").strip().lower()
    if choice == "chroma":
        return ChromaStore(embedder=embedder, persist_dir=persist_dir)
    if choice == "faiss":
        return FAISSStore(embedder=embedder, persist_dir=persist_dir)
    raise ValueError(f"Unsupported VECTOR_DB '{backend}'. Expected 'faiss' or 'chroma'.")
