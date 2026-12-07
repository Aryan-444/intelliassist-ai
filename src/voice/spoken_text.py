"""Format RAG answers and source lists into natural, concise spoken text."""

from __future__ import annotations

import re
from typing import Sequence

from src.vectorstore import ScoredChunk

_CITATION_RE = re.compile(r"\[([^\[\]]+?)\s+p\.(\d+)\]")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MARKDOWN_RE = re.compile(r"[`*~#>|]+|(?<!\w)_+|_+(?!\w)")


def clean_for_speech(text: str) -> str:
    """Strip markdown/URLs and rewrite `[file.pdf p.3]` as `page 3 of file.pdf`."""
    if not text:
        return ""
    out = _CITATION_RE.sub(r"page \2 of \1", text)
    out = _URL_RE.sub("", out)
    # Remove markdown link formatting [label](url) -> label
    out = re.sub(r"\[([^\]]+)\]\([^\)]*\)", r"\1", out)
    out = _MARKDOWN_RE.sub(" ", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def to_concise_spoken(text: str, max_words: int = 60) -> str:
    """Create a concise spoken version (~60 words max) suitable for TTS playback."""
    cleaned = clean_for_speech(text)
    if not cleaned:
        return ""
    words = cleaned.split()
    if len(words) <= max_words:
        return cleaned

    # Try cutting at a sentence boundary within max_words
    truncated = " ".join(words[:max_words])
    last_period = max(truncated.rfind("."), truncated.rfind("!"), truncated.rfind("?"))
    if last_period >= int(len(truncated) * 0.45):
        return truncated[: last_period + 1].strip()
    return truncated.rstrip(",;:") + "."


def format_sources_for_speech(sources: Sequence[ScoredChunk], limit: int = 3) -> str:
    """Format top retrieved sources into a short spoken summary."""
    if not sources:
        return "No document sources are attached to the last answer."
    seen: list[str] = []
    for item in sources[:limit]:
        phrase = f"page {item.chunk.page} of {item.chunk.filename}"
        if phrase not in seen:
            seen.append(phrase)
    if len(seen) == 1:
        return f"The answer was grounded in {seen[0]}."
    return "The answer used " + ", ".join(seen[:-1]) + f", and {seen[-1]}."
