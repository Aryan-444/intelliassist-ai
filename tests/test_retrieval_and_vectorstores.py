"""Tests for TF-IDF, BM25, FAISS, ChromaDB, RRF hybrid retrieval, and mode comparison."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.chunking import chunk_documents
from src.config import AppConfig
from src.embeddings import EmbeddingService
from src.ingestion import ingest_file
from src.retrieval import HybridRetriever, reciprocal_rank_fusion
from src.vectorstore import ChromaStore, FAISSStore, create_vector_store


@pytest.fixture(scope="module")
def sample_chunks():
    cfg = AppConfig.from_env()
    docs = [
        ingest_file(cfg.sample_docs_dir / "intelliassist_study_notes.txt"),
        ingest_file(cfg.sample_docs_dir / "campus_research_policy_2026.pdf"),
        ingest_file(cfg.sample_docs_dir / "enterprise_ai_sop.docx"),
    ]
    return chunk_documents(docs, chunk_size=600, chunk_overlap=100)


@pytest.fixture(scope="module")
def embedder() -> EmbeddingService:
    return EmbeddingService("all-MiniLM-L6-v2")


def test_faiss_and_chroma_backends_work(tmp_path: Path, sample_chunks, embedder: EmbeddingService) -> None:
    faiss_store = create_vector_store("faiss", embedder=embedder, persist_dir=tmp_path / "faiss")
    assert isinstance(faiss_store, FAISSStore)
    assert faiss_store.add_chunks(sample_chunks) == len(sample_chunks)
    assert faiss_store.count() == len(sample_chunks)
    hits_f = faiss_store.similarity_search("graduate research fellowship GPU grant", top_k=3)
    assert hits_f
    assert hits_f[0].chunk.filename == "campus_research_policy_2026.pdf"

    # Persistence check for FAISS
    faiss_store.save()
    reloaded = FAISSStore(embedder=embedder, persist_dir=tmp_path / "faiss")
    assert reloaded.load() is True
    assert reloaded.count() == len(sample_chunks)

    # ChromaDB backend check (ephemeral so Windows file locks don't block cleanup)
    chroma_store = create_vector_store("chroma", embedder=embedder)
    assert isinstance(chroma_store, ChromaStore)
    assert chroma_store.add_chunks(sample_chunks) == len(sample_chunks)
    assert chroma_store.count() == len(sample_chunks)
    hits_c = chroma_store.similarity_search("graduate research fellowship GPU grant", top_k=3)
    assert hits_c
    assert hits_c[0].chunk.filename == "campus_research_policy_2026.pdf"
    chroma_store.clear()
    assert chroma_store.count() == 0


def test_hybrid_retriever_modes_and_comparison(sample_chunks, embedder: EmbeddingService) -> None:
    vstore = FAISSStore(embedder=embedder)
    retriever = HybridRetriever(vector_store=vstore, embedder=embedder, profile="lite", rrf_k=60)
    retriever.index_chunks(sample_chunks)

    for mode in ("tfidf", "bm25", "dense", "hybrid"):
        res = retriever.retrieve("Reciprocal Rank Fusion smoothing constant k", mode=mode, top_k=3)
        assert res.mode_used == mode
        assert len(res.results) >= 1
        assert res.results[0].chunk.filename == "intelliassist_study_notes.txt"

    # Lite profile hybrid_rerank gracefully falls back to hybrid with note
    res_rerank = retriever.retrieve("Reciprocal Rank Fusion", mode="hybrid_rerank", top_k=3)
    assert res_rerank.mode_used == "hybrid"
    assert res_rerank.notes

    cmp_all = retriever.compare_retrieval_modes("undergraduate capstone cloud credits", top_k=3)
    assert set(cmp_all.keys()) == {"tfidf", "bm25", "dense", "hybrid", "hybrid_rerank"}

    fused = reciprocal_rank_fusion([cmp_all["dense"].results, cmp_all["bm25"].results], k=60, top_k=3)
    assert len(fused) <= 3
    assert all(f.retriever == "hybrid_rrf" for f in fused)
