"""Conversation history helpers and Markdown export."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Sequence


def format_history_markdown(messages: Sequence[dict[str, Any]]) -> str:
    """Export chat history (including citations, sentiment, intent, and grounding) as Markdown."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# IntelliAssist AI — Conversation History",
        f"_Exported: {timestamp}_",
        "",
    ]
    if not messages:
        lines.append("_No messages recorded in this session._")
        return "\n".join(lines)

    for idx, msg in enumerate(messages, start=1):
        role = msg.get("role", "user").capitalize()
        content = msg.get("content", "").strip()
        lines.append(f"## {idx}. {role}")

        meta_badges: list[str] = []
        if msg.get("sentiment"):
            meta_badges.append(f"Sentiment: `{msg['sentiment']}`")
        if msg.get("intent"):
            meta_badges.append(f"Intent: `{msg['intent']}`")
        if msg.get("grounding_badge"):
            g_score = msg.get("grounding_score")
            score_txt = f" ({g_score:.2f})" if isinstance(g_score, (int, float)) else ""
            meta_badges.append(f"Grounding: `{msg['grounding_badge']}{score_txt}`")
        if msg.get("retrieval_mode"):
            meta_badges.append(f"Mode: `{msg['retrieval_mode']}`")
        if meta_badges:
            lines.append(" | ".join(meta_badges))
            lines.append("")

        lines.append(content)
        lines.append("")

        sources = msg.get("sources") or []
        if sources:
            lines.append("### Sources")
            for s in sources:
                fname = s.get("filename", "unknown")
                page = s.get("page", 1)
                score = s.get("score", 0.0)
                snippet = str(s.get("text", "")).replace("\n", " ")[:220]
                lines.append(f"- **[{fname} p.{page}]** (score: `{score:.3f}`): {snippet}...")
            lines.append("")

    return "\n".join(lines)
