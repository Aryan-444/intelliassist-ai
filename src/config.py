"""Centralized configuration management for IntelliAssist AI.

Reads configuration from Streamlit `st.secrets` (when running inside Streamlit)
with transparent fallback to environment variables and `.env` files.
Model names are NEVER hard-coded in inference logic: they are always resolved
from `GEMINI_MODEL` or `OPENAI_MODEL` environment/secrets settings.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Load .env once at import time without overwriting already-exported env vars
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

ProfileType = Literal["lite", "full"]
VectorDBType = Literal["faiss", "chroma"]
ProviderType = Literal["gemini", "openai"]
RetrievalModeType = Literal["tfidf", "bm25", "dense", "hybrid", "hybrid_rerank"]

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}
INTENT_LABELS = [
    "factual lookup",
    "summary request",
    "comparison",
    "explanation",
    "opinion",
    "app help",
    "other",
]


def get_secret_or_env(key: str, default: str | None = None) -> str | None:
    """Resolve a setting from `st.secrets` first, then `os.environ`.

    Args:
        key: Configuration key name.
        default: Fallback value if neither source defines the key.

    Returns:
        The resolved string value (stripped) or `default`.
    """
    try:
        import streamlit as st  # noqa: PLC0415

        if hasattr(st, "secrets") and key in st.secrets:
            val = str(st.secrets[key]).strip()
            if val:
                return val
    except Exception:
        # Outside Streamlit runtime or secrets.toml absent
        pass

    env_val = os.getenv(key)
    if env_val is not None and env_val.strip() != "":
        return env_val.strip()
    return default


def _parse_int(key: str, default: int) -> int:
    raw = get_secret_or_env(key)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("Invalid integer for %s=%r; using %d", key, raw, default)
        return default


def _parse_float(key: str, default: float) -> float:
    raw = get_secret_or_env(key)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Invalid float for %s=%r; using %.2f", key, raw, default)
        return default


@dataclass
class AppConfig:
    """Runtime configuration for IntelliAssist AI."""

    profile: ProfileType = "lite"
    vector_db: VectorDBType = "faiss"
    llm_provider: ProviderType = "gemini"
    retrieval_mode: RetrievalModeType = "hybrid"

    google_api_key: str | None = None
    openai_api_key: str | None = None
    gemini_model: str | None = None
    openai_model: str | None = None

    embedding_model: str = "all-MiniLM-L6-v2"
    sentiment_model: str = "distilbert-base-uncased-finetuned-sst-2-english"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    zero_shot_intent_model: str = "facebook/bart-large-mnli"

    chunk_size: int = 800
    chunk_overlap: int = 100
    top_k: int = 5
    rrf_k: int = 60

    abstention_threshold: float = 0.22
    grounding_threshold: float = 0.30
    max_file_size_mb: int = 25

    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    sample_docs_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "sample_docs"
    )
    docs_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "docs")
    results_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "results")
    chroma_persist_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / ".chroma"
    )
    faiss_persist_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / ".faiss_index"
    )

    @classmethod
    def from_env(cls) -> "AppConfig":
        """Build an `AppConfig` instance from secrets and environment variables."""
        profile_raw = (get_secret_or_env("PROFILE", "lite") or "lite").lower()
        profile: ProfileType = "full" if profile_raw == "full" else "lite"

        vdb_raw = (get_secret_or_env("VECTOR_DB", "faiss") or "faiss").lower()
        vector_db: VectorDBType = "chroma" if vdb_raw == "chroma" else "faiss"

        prov_raw = (get_secret_or_env("LLM_PROVIDER", "gemini") or "gemini").lower()
        llm_provider: ProviderType = "openai" if prov_raw == "openai" else "gemini"

        mode_raw = (get_secret_or_env("RETRIEVAL_MODE", "hybrid") or "hybrid").lower()
        valid_modes: set[str] = {"tfidf", "bm25", "dense", "hybrid", "hybrid_rerank"}
        retrieval_mode: RetrievalModeType = (
            mode_raw if mode_raw in valid_modes else "hybrid"  # type: ignore[assignment]
        )

        return cls(
            profile=profile,
            vector_db=vector_db,
            llm_provider=llm_provider,
            retrieval_mode=retrieval_mode,
            google_api_key=get_secret_or_env("GOOGLE_API_KEY"),
            openai_api_key=get_secret_or_env("OPENAI_API_KEY"),
            gemini_model=get_secret_or_env("GEMINI_MODEL"),
            openai_model=get_secret_or_env("OPENAI_MODEL"),
            embedding_model=get_secret_or_env("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
            or "all-MiniLM-L6-v2",
            sentiment_model=get_secret_or_env(
                "SENTIMENT_MODEL",
                "distilbert-base-uncased-finetuned-sst-2-english",
            )
            or "distilbert-base-uncased-finetuned-sst-2-english",
            chunk_size=_parse_int("CHUNK_SIZE", 800),
            chunk_overlap=_parse_int("CHUNK_OVERLAP", 100),
            top_k=_parse_int("TOP_K", 5),
            rrf_k=_parse_int("RRF_K", 60),
            abstention_threshold=_parse_float("ABSTENTION_THRESHOLD", 0.22),
            grounding_threshold=_parse_float("GROUNDING_THRESHOLD", 0.30),
            max_file_size_mb=_parse_int("MAX_FILE_SIZE_MB", 25),
        )

    def active_api_key(self) -> str | None:
        """Return the API key for the active provider, treating placeholders as unset."""
        key = (
            self.google_api_key
            if self.llm_provider == "gemini"
            else self.openai_api_key
        )
        if not key:
            return None
        lowered = key.lower()
        if lowered.startswith("your_") or "api_key_here" in lowered:
            return None
        return key

    def active_model_name(self) -> str | None:
        """Return the model name configured for the active provider."""
        return (
            self.gemini_model
            if self.llm_provider == "gemini"
            else self.openai_model
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a safe serializable dictionary without secret keys."""
        return {
            "profile": self.profile,
            "vector_db": self.vector_db,
            "llm_provider": self.llm_provider,
            "retrieval_mode": self.retrieval_mode,
            "gemini_model": self.gemini_model,
            "openai_model": self.openai_model,
            "embedding_model": self.embedding_model,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "top_k": self.top_k,
            "abstention_threshold": self.abstention_threshold,
            "grounding_threshold": self.grounding_threshold,
        }


def configure_logging(level: int = logging.INFO) -> None:
    """Configure structured root logging if not already configured."""
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
