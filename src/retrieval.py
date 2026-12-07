"""Unified retrieval engine supporting TF-IDF, BM25, Dense, Hybrid RRF, and Cross-Encoder Rerank."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Sequence

from src.chunking import DocumentChunk
from src.embeddings import CrossEncoderReranker, EmbeddingService
from src.sparse import BM25Retriever, TfidfRetriever
from src.vectorstore import ScoredChunk, VectorStoreBackend

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """Output of a retrieval call, including normalized confidence for abstention."""

    mode_requested: str
    mode_used: str
    results: list[ScoredChunk] = field(default_factory=list)
    confidence: float = 0.0
    notes: list[str] = field(default_factory=list)


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[ScoredChunk]],
    k: int = 60,
    top_k: int = 5,
) -> list[ScoredChunk]:
    """Fuse multiple ranked result lists using Reciprocal Rank Fusion (RRF).

    score(d) = sum_i 1 / (k + rank_i(d)), where rank_i(d) is 1-based.
    """
    rrf_scores: dict[str, float] = {}
    best_chunk: dict[str, DocumentChunk] = {}
    best_base_score: dict[str, float] = {}

    for rlist in ranked_lists:
        for rank, item in enumerate(rlist, start=1):
            cid = item.chunk.chunk_id
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank)
            if cid not in best_chunk:
                best_chunk[cid] = item.chunk
            best_base_score[cid] = max(best_base_score.get(cid, 0.0), float(item.score))

    ordered_ids = sorted(rrf_scores.keys(), key=lambda c: rrf_scores[c], reverse=True)
    fused: list[ScoredChunk] = []
    for cid in ordered_ids[:top_k]:
        fused.append(
            ScoredChunk(
                chunk=best_chunk[cid],
                score=float(rrf_scores[cid]),
                retriever="hybrid_rrf",
            )
        )
    return fused


class HybridRetriever:
    """Orchestrates sparse, dense, RRF hybrid, and optional cross-encoder reranking."""

    def __init__(
        self,
        vector_store: VectorStoreBackend,
        embedder: EmbeddingService,
        profile: str = "lite",
        rrf_k: int = 60,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.embedder = embedder
        self.profile = profile
        self.rrf_k = rrf_k
        self.reranker = reranker
        self.tfidf = TfidfRetriever()
        self.bm25 = BM25Retriever()
        self._chunks: list[DocumentChunk] = []

    def index_chunks(self, chunks: Sequence[DocumentChunk]) -> int:
        """Index chunks across dense vector store, TF-IDF, and BM25."""
        self._chunks = list(chunks)
        added = self.vector_store.add_chunks(self._chunks)
        self.tfidf.index(self._chunks)
        self.bm25.index(self._chunks)
        return added

    def clear(self) -> None:
        """Clear all dense and sparse indexes."""
        self.vector_store.clear()
        self.tfidf.clear()
        self.bm25.clear()
        self._chunks = []

    def count(self) -> int:
        return len(self._chunks)

    def retrieve(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: int = 5,
    ) -> RetrievalResult:
        """Retrieve top-k chunks according to the requested retrieval mode.

        Supported modes: `tfidf`, `bm25`, `dense`, `hybrid`, `hybrid_rerank`.
        """
        if not query.strip() or self.count() == 0:
            return RetrievalResult(mode_requested=mode, mode_used=mode, results=[], confidence=0.0)

        mode_norm = (mode or "hybrid").strip().lower()
        notes: list[str] = []

        if mode_norm == "tfidf":
            hits = self.tfidf.search(query, top_k=top_k)
            conf = hits[0].score if hits else 0.0
            return RetrievalResult(
                mode_requested=mode,
                mode_used="tfidf",
                results=hits,
                confidence=float(conf),
            )

        if mode_norm == "bm25":
            hits = self.bm25.search(query, top_k=top_k)
            conf = hits[0].score if hits else 0.0
            return RetrievalResult(
                mode_requested=mode,
                mode_used="bm25",
                results=hits,
                confidence=float(conf),
            )

        if mode_norm == "dense":
            hits = self.vector_store.similarity_search(query, top_k=top_k)
            conf = hits[0].score if hits else 0.0
            return RetrievalResult(
                mode_requested=mode,
                mode_used="dense",
                results=hits,
                confidence=float(conf),
            )

        # Candidate pool for hybrid / hybrid_rerank
        pool_k = max(top_k * 3, 12)
        dense_hits = self.vector_store.similarity_search(query, top_k=pool_k)
        bm25_hits = self.bm25.search(query, top_k=pool_k)
        tfidf_hits = self.tfidf.search(query, top_k=pool_k)

        fused = reciprocal_rank_fusion(
            [dense_hits, bm25_hits, tfidf_hits],
            k=self.rrf_k,
            top_k=pool_k if mode_norm == "hybrid_rerank" else top_k,
        )

        # Calibrated confidence in [0, 1] using best semantic/lexical agreement
        top_dense = dense_hits[0].score if dense_hits else 0.0
        top_tfidf = tfidf_hits[0].score if tfidf_hits else 0.0
        calibrated_conf = float(max(top_dense, top_tfidf * 0.9))

        if mode_norm == "hybrid_rerank":
            if self.profile == "full" and self.reranker is not None and fused:
                passages = [item.chunk.text for item in fused]
                rerank_scores = self.reranker.score_pairs(query, passages)
                reranked = [
                    ScoredChunk(
                        chunk=item.chunk,
                        score=float(rscore),
                        retriever="hybrid_rerank",
                    )
                    for item, rscore in zip(fused, rerank_scores)
                ]
                reranked.sort(key=lambda x: x.score, reverse=True)
                top_rerank = reranked[0].score if reranked else 0.0
                # Cross-encoder relevance probability strongly indicates whether a passage actually answers the query
                conf = float(0.30 * top_dense + 0.70 * top_rerank)
                return RetrievalResult(
                    mode_requested=mode,
                    mode_used="hybrid_rerank",
                    results=reranked[:top_k],
                    confidence=conf,
                    notes=notes,
                )
            notes.append(
                "Cross-encoder reranking requires PROFILE=full; fell back to hybrid RRF."
            )
            return RetrievalResult(
                mode_requested=mode,
                mode_used="hybrid",
                results=fused[:top_k],
                confidence=calibrated_conf,
                notes=notes,
            )

        return RetrievalResult(
            mode_requested=mode,
            mode_used="hybrid",
            results=fused[:top_k],
            confidence=calibrated_conf,
            notes=notes,
        )

    def compare_retrieval_modes(
        self,
        query: str,
        top_k: int = 5,
    ) -> dict[str, RetrievalResult]:
        """Run all retrieval modes side-by-side for comparison."""
        modes = ["tfidf", "bm25", "dense", "hybrid", "hybrid_rerank"]
        return {m: self.retrieve(query, mode=m, top_k=top_k) for m in modes}
