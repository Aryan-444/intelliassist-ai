"""Lazy-loaded BERT sentence-transformer embeddings and optional cross-encoder.

Designed for memory-constrained free cloud tiers (512 MB - 1 GB RAM):
- Models are loaded lazily on first use and cached globally.
- `release_models()` allows reclaiming memory when switching profiles or clearing state.
- Vectors are L2-normalized float32 arrays so inner product equals cosine similarity.
"""

from __future__ import annotations

import gc
import logging
import threading
from typing import Sequence

import numpy as np

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_EMBEDDER_CACHE: dict[str, object] = {}
_RERANKER_CACHE: dict[str, object] = {}


class EmbeddingService:
    """Wrapper around Hugging Face `all-MiniLM-L6-v2` sentence-transformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with _LOCK:
            if self.model_name in _EMBEDDER_CACHE:
                self._model = _EMBEDDER_CACHE[self.model_name]
                return
            from sentence_transformers import SentenceTransformer  # noqa: PLC0415

            logger.info("Loading SentenceTransformer model: %s", self.model_name)
            model = SentenceTransformer(self.model_name, device="cpu")
            _EMBEDDER_CACHE[self.model_name] = model
            self._model = model

    def embed_texts(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Encode a sequence of texts into L2-normalized float32 embeddings."""
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        self._ensure_loaded()
        vectors = self._model.encode(  # type: ignore[union-attr]
            list(texts),
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single query string into a 1D L2-normalized float32 vector."""
        mat = self.embed_texts([query])
        return mat[0]


class CrossEncoderReranker:
    """Lazy-loaded cross-encoder reranker for `full` profile."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with _LOCK:
            if self.model_name in _RERANKER_CACHE:
                self._model = _RERANKER_CACHE[self.model_name]
                return
            from sentence_transformers import CrossEncoder  # noqa: PLC0415

            logger.info("Loading CrossEncoder model: %s", self.model_name)
            model = CrossEncoder(self.model_name, device="cpu")
            _RERANKER_CACHE[self.model_name] = model
            self._model = model

    def score_pairs(self, query: str, texts: Sequence[str]) -> list[float]:
        """Score `(query, passage)` pairs; returns sigmoid-scaled scores in [0, 1]."""
        if not texts:
            return []
        self._ensure_loaded()
        pairs = [(query, t) for t in texts]
        raw_scores = self._model.predict(pairs, show_progress_bar=False)  # type: ignore[union-attr]
        arr = np.asarray(raw_scores, dtype=np.float32)
        # Convert logits to [0, 1] probabilities for intuitive display
        probs = 1.0 / (1.0 + np.exp(-arr))
        return [float(x) for x in probs]


def get_embedding_service(model_name: str = "all-MiniLM-L6-v2") -> EmbeddingService:
    """Factory returning an `EmbeddingService` backed by shared model cache."""
    return EmbeddingService(model_name=model_name)


def get_cross_encoder(
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
) -> CrossEncoderReranker:
    """Factory returning a `CrossEncoderReranker` backed by shared model cache."""
    return CrossEncoderReranker(model_name=model_name)


def release_models() -> None:
    """Release cached embedding and reranker models and run garbage collection."""
    with _LOCK:
        _EMBEDDER_CACHE.clear()
        _RERANKER_CACHE.clear()
    gc.collect()
    logger.info("Released cached embedding/reranker models.")
