"""Tiny dedicated index over `docs/APP_HELP.md` for `app help` intent queries.

Kept strictly isolated from user-uploaded document indexes so product help
questions never pollute document retrieval or get blocked when no user docs are uploaded.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from src.config import PROJECT_ROOT
from src.embeddings import EmbeddingService

logger = logging.getLogger(__name__)


class AppHelpIndex:
    """Self-contained mini semantic/lexical index over `docs/APP_HELP.md`."""

    def __init__(
        self,
        embedder: EmbeddingService | None = None,
        help_path: Path | None = None,
    ) -> None:
        self.embedder = embedder
        self.help_path = help_path or (PROJECT_ROOT / "docs" / "APP_HELP.md")
        self._sections: list[tuple[str, str]] = []
        self._vecs: np.ndarray | None = None
        self._load_sections()

    def _load_sections(self) -> None:
        if not self.help_path.exists():
            self._sections = [
                (
                    "IntelliAssist AI Help",
                    "Upload PDF, TXT, or DOCX documents in the sidebar, click Process Documents, "
                    "and ask questions in Chat. Use Semantic Search, Summaries, and Compare Retrieval tabs to explore results.",
                )
            ]
            return
        raw = self.help_path.read_text(encoding="utf-8")
        current_title = "Overview"
        buffer: list[str] = []
        sections: list[tuple[str, str]] = []
        for line in raw.splitlines():
            if line.startswith("## "):
                if buffer:
                    sections.append((current_title, "\n".join(buffer).strip()))
                current_title = line[3:].strip()
                buffer = []
            elif not line.startswith("# "):
                buffer.append(line)
        if buffer:
            sections.append((current_title, "\n".join(buffer).strip()))
        self._sections = [(t, b) for t, b in sections if b]

    def _ensure_embeddings(self) -> np.ndarray | None:
        if self.embedder is None or not self._sections:
            return None
        if self._vecs is None:
            texts = [f"{t}\n{b}" for t, b in self._sections]
            self._vecs = self.embedder.embed_texts(texts)
        return self._vecs

    def answer_help(self, query: str, top_k: int = 2) -> str:
        """Return a grounded help answer directly from `docs/APP_HELP.md`."""
        if not self._sections:
            return "Help documentation is currently unavailable."

        ranked_indices: list[int] = []
        try:
            vecs = self._ensure_embeddings()
            if vecs is not None and self.embedder is not None:
                q_vec = self.embedder.embed_query(query)
                sims = np.dot(vecs, q_vec)
                ranked_indices = [int(i) for i in np.argsort(sims)[::-1][:top_k]]
        except Exception as exc:
            logger.warning("AppHelp embedding lookup failed (%s); using keyword match.", exc)

        if not ranked_indices:
            q_words = set(query.lower().split())
            scored = []
            for idx, (title, body) in enumerate(self._sections):
                text_words = set(f"{title} {body}".lower().split())
                scored.append((len(q_words & text_words), idx))
            scored.sort(reverse=True)
            ranked_indices = [idx for _, idx in scored[:top_k]]

        parts = ["**IntelliAssist AI Help** *(from `docs/APP_HELP.md`)*:\n"]
        for idx in ranked_indices:
            title, body = self._sections[idx]
            parts.append(f"**{title}**\n{body}")
        return "\n\n".join(parts)
