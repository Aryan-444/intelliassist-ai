"""Pre-RAG voice command detection and handling."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

VoiceCommandAction = Literal[
    "summarize",
    "read_sources",
    "repeat",
    "speak_slower",
    "speak_faster",
    "stop",
    "clear_chat",
    "capabilities",
    "help",
]


@dataclass
class VoiceCommandMatch:
    """Matched pre-RAG voice command."""

    action: VoiceCommandAction
    raw_text: str


_COMMAND_PATTERNS: list[tuple[VoiceCommandAction, re.Pattern[str]]] = [
    (
        "summarize",
        re.compile(r"^(please\s+)?(summari[sz]e(\s+the\s+documents?|\s+this|\s+all)?|give\s+me\s+a\s+summary)\b", re.IGNORECASE),
    ),
    (
        "read_sources",
        re.compile(r"^(please\s+)?(read(\s+out)?\s+(the\s+)?sources?|what\s+are\s+the\s+sources?)\b", re.IGNORECASE),
    ),
    (
        "repeat",
        re.compile(r"^(please\s+)?(repeat(\s+that|\s+last\s+answer)?|say\s+that\s+again)\b", re.IGNORECASE),
    ),
    (
        "speak_slower",
        re.compile(r"^(please\s+)?(speak\s+slower|slow\s+down|slower)\b", re.IGNORECASE),
    ),
    (
        "speak_faster",
        re.compile(r"^(please\s+)?(speak\s+faster|speed\s+up|faster)\b", re.IGNORECASE),
    ),
    (
        "stop",
        re.compile(r"^(stop|stop\s+speaking|quiet|mute|silence)\b", re.IGNORECASE),
    ),
    (
        "clear_chat",
        re.compile(r"^(please\s+)?(clear\s+(the\s+)?chat|reset\s+chat|new\s+conversation)\b", re.IGNORECASE),
    ),
    (
        "capabilities",
        re.compile(r"^(what\s+can\s+you\s+do|what\s+are\s+your\s+features)\b", re.IGNORECASE),
    ),
    (
        "help",
        re.compile(r"^(help|app\s+help|how\s+do\s+i\s+use\s+this)\b", re.IGNORECASE),
    ),
]


def detect_voice_command(text: str) -> VoiceCommandMatch | None:
    """Return a `VoiceCommandMatch` if `text` matches a built-in voice command."""
    cleaned = re.sub(r"[.!?]+$", "", (text or "").strip())
    if not cleaned:
        return None
    for action, pattern in _COMMAND_PATTERNS:
        if pattern.search(cleaned):
            return VoiceCommandMatch(action=action, raw_text=text)
    return None
