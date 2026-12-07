"""Sparse lexical retrieval implementations: TF-IDF and Okapi BM25."""

from __future__ import annotations

import logging
import re
from typing import Sequence

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.chunking import DocumentChunk
from src.vectorstore import ScoredChunk

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def tokenize(text: str) -> list[str]:
    """Simple lowercase alphanumeric tokenizer for BM25."""
    return _TOKEN_RE.findall(text.lower())


class TfidfRetriever:
    """Real TF-IDF sparse retriever using scikit-learn `TfidfVectorizer`."""

    def __init__(self) -> None:
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None
        self._chunks: list[DocumentChunk] = []

    def index(self, chunks: Sequence[DocumentChunk]) -> int:
        """Fit TF-IDF matrix on document chunks."""
        self._chunks = list(chunks)
        if not self._chunks:
            self._vectorizer = None
            self._matrix = None
            return 0
        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=20000,
        )
        texts = [c.text for c in self._chunks]
        try:
            self._matrix = self._vectorizer.fit_transform(texts)
        except ValueError:
            # Happens if all tokens are stopwords; fallback without stop_words
            self._vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2))
            self._matrix = self._vectorizer.fit_transform(texts)
        logger.info("TF-IDF indexed %d chunks", len(self._chunks))
        return len(self._chunks)

    def search(self, query: str, top_k: int = 5) -> list[ScoredChunk]:
        """Return top-k chunks ranked by TF-IDF cosine similarity."""
        if (
            self._vectorizer is None
            or self._matrix is None
            or not self._chunks
            or not query.strip()
            or top_k <= 0
        ):
            return []
        q_vec = self._vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self._matrix).ravel()
        top_indices = np.argsort(sims)[::-1][: min(top_k, len(self._chunks))]
        results: list[ScoredChunk] = []
        for idx in top_indices:
            score = float(sims[idx])
            if score > 0.0:
                results.append(
                    ScoredChunk(chunk=self._chunks[int(idx)], score=score, retriever="tfidf")
                )
        return results

    def clear(self) -> None:
        self._vectorizer = None
        self._matrix = None
        self._chunks = []


class BM25Retriever:
    """Okapi BM25 lexical retriever using `rank_bm25.BM25Okapi`."""

    def __init__(self) -> None:
        self._bm25: BM25Okapi | None = None
        self._chunks: list[DocumentChunk] = []

    def index(self, chunks: Sequence[DocumentChunk]) -> int:
        """Build BM25 inverted index over tokenized chunks."""
        self._chunks = list(chunks)
        if not self._chunks:
            self._bm25 = None
            return 0
        tokenized_corpus = [tokenize(c.text) for c in self._chunks]
        self._bm25 = BM25Okapi(tokenized_corpus)
        logger.info("BM25 indexed %d chunks", len(self._chunks))
        return len(self._chunks)

    def search(self, query: str, top_k: int = 5) -> list[ScoredChunk]:
        """Return top-k chunks ranked by normalized BM25 score."""
        if self._bm25 is None or not self._chunks or not query.strip() or top_k <= 0:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        raw_scores = np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float32)
        if raw_scores.size == 0:
            return []
        max_raw = float(np.max(raw_scores))
        top_indices = np.argsort(raw_scores)[::-1][: min(top_k, len(self._chunks))]
        results: list[ScoredChunk] = []
        for idx in top_indices:
            raw = float(raw_scores[idx])
            if raw <= 0.0:
                continue
            # Squash positive BM25 scores smoothly to (0, 1) for comparable display
            norm_score = raw / (raw + 5.0) if max_raw > 0 else 0.0
            results.append(
                ScoredChunk(chunk=self._chunks[int(idx)], score=norm_score, retriever="bm25")
            )
        return results

    def clear(self) -> None:
        self._bm25 = None
        self._chunks = []
