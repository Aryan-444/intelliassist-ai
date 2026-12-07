"""Plain-language answer explanation and step-by-step onboarding tour."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class TourStep:
    """Single step in the interactive 'Guide me' onboarding tour."""

    step_number: int
    title: str
    description: str
    spoken_script: str


ONBOARDING_TOUR: list[TourStep] = [
    TourStep(
        step_number=1,
        title="1. Upload & Process Documents",
        description=(
            "Start in the left **Sidebar**: upload one or more PDF, TXT, or DOCX files "
            "(or click **Load Sample Docs**), pick FAISS or ChromaDB, and click **Process Documents**."
        ),
        spoken_script=(
            "Step 1: Upload PDF, text, or Word documents in the sidebar, or load the sample documents, "
            "then click Process Documents to build the search index."
        ),
    ),
    TourStep(
        step_number=2,
        title="2. Ask Questions with Grounded Citations",
        description=(
            "Use the **Chat** tab to type or speak questions. Follow-ups are automatically rewritten "
            "into standalone queries, and every answer includes inline citations like `[file p.2]` "
            "plus an expandable **Sources** drawer."
        ),
        spoken_script=(
            "Step 2: Ask questions by typing or using the microphone. Every answer includes inline "
            "page citations and an expandable sources panel."
        ),
    ),
    TourStep(
        step_number=3,
        title="3. Trust, Grounding & Explainability",
        description=(
            "Every response runs prompt-injection filtering, per-sentence cosine grounding, and "
            "abstention gating. Click **Explain this answer** to see exactly why the assistant "
            "answered or abstained."
        ),
        spoken_script=(
            "Step 3: IntelliAssist checks for prompt injection, scores sentence grounding, and lets you "
            "click Explain this answer to inspect confidence and sources."
        ),
    ),
    TourStep(
        step_number=4,
        title="4. Summaries, Sentiment & Retrieval Comparison",
        description=(
            "Explore **Summaries & Insights** for map-reduce document summaries (plus 5 key points "
            "and overall sentiment), **Semantic Search** for MiniLM vs. TF-IDF scores, and "
            "**Compare Retrieval Modes** to inspect all 5 retrieval strategies side by side."
        ),
        spoken_script=(
            "Step 4: Open Summaries and Insights for five-point map-reduce summaries, or use Semantic Search "
            "and Compare Retrieval Modes to inspect ranking scores."
        ),
    ),
    TourStep(
        step_number=5,
        title="5. Voice AI & Commands",
        description=(
            "Record in Auto, English, Hindi, or Kannada, edit the transcript before sending, and "
            "listen to concise spoken replies. Try voice commands like `summarise`, `read the sources`, "
            "`repeat that`, or `clear chat`."
        ),
        spoken_script=(
            "Step 5: Use the voice controls to speak in English, Hindi, or Kannada, and try commands like "
            "summarise, read the sources, or repeat that."
        ),
    ),
]


def build_answer_explanation(message: Mapping[str, Any]) -> str:
    """Generate a plain-language explanation for an assistant chat message."""
    mode_used = message.get("retrieval_mode", "unknown")
    ret_conf = message.get("retrieval_confidence")
    g_score = message.get("grounding_score")
    g_badge = message.get("grounding_badge", "N/A")
    abstained = bool(message.get("abstained", False))
    inj_flagged = bool(message.get("injection_flagged", False))
    inj_patterns = message.get("injection_patterns") or []
    standalone = message.get("standalone_question", "")
    sources = message.get("sources") or []
    notes = message.get("notes") or []

    lines = ["### Why IntelliAssist AI gave this answer", ""]
    if standalone:
        lines.append(f"- **Search Query Used:** `{standalone}`")
    lines.append(f"- **Retrieval Mode:** `{mode_used}`")
    if isinstance(ret_conf, (int, float)):
        lines.append(
            f"- **Top Retrieval Confidence:** `{ret_conf:.3f}` "
            + ("(below abstention threshold, so the system safely refused to guess)" if abstained else "(above abstention threshold)")
        )
    if isinstance(g_score, (int, float)):
        lines.append(f"- **Grounding / Faithfulness Score:** `{g_score:.3f}` -> **{g_badge}**")
    else:
        lines.append(f"- **Grounding Status:** **{g_badge}**")

    if inj_flagged:
        lines.append(
            f"- **Prompt-Injection Filter:** Flagged and sanitized suspicious patterns ({', '.join(inj_patterns)})."
        )
    else:
        lines.append("- **Prompt-Injection Filter:** Clean (0 suspicious instruction patterns detected).")

    if sources:
        lines.append(f"- **Evidence Chunks Used ({len(sources)}):**")
        for idx, src in enumerate(sources[:5], start=1):
            fname = src.get("filename", "unknown")
            page = src.get("page", 1)
            score = src.get("score", 0.0)
            lines.append(f"  {idx}. `{fname}` (page {page}) — retrieval score `{score:.3f}`")
    else:
        lines.append("- **Evidence Chunks Used:** None (app help or direct command).")

    if notes:
        lines.append("- **Pipeline Notes:** " + "; ".join(str(n) for n in notes))

    return "\n".join(lines)
