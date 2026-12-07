"""Core LangChain RAG pipeline: query condensation, cited QA, map-reduce summarization, and starter questions."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Sequence

from src.config import AppConfig
from src.embeddings import EmbeddingService
from src.ingestion import LoadedDocument
from src.llm import LLMConfigurationError, build_chat_model, invoke_llm
from src.retrieval import HybridRetriever, RetrievalResult
from src.trust import (
    ABSTENTION_MESSAGE,
    TRUSTED_SYSTEM_PROMPT,
    GroundingReport,
    InjectionScanResult,
    check_grounding,
    format_untrusted_context,
    scan_and_sanitize_chunks,
    should_abstain,
)
from src.vectorstore import ScoredChunk

logger = logging.getLogger(__name__)


@dataclass
class RAGAnswer:
    """Complete structured answer returned by the RAG pipeline."""

    question: str
    standalone_question: str
    answer: str
    sources: list[ScoredChunk] = field(default_factory=list)
    retrieval_mode_requested: str = "hybrid"
    retrieval_mode_used: str = "hybrid"
    retrieval_confidence: float = 0.0
    abstained: bool = False
    grounding: GroundingReport = field(
        default_factory=lambda: GroundingReport(score=0.0, badge="Low confidence")
    )
    injection_scan: InjectionScanResult = field(default_factory=InjectionScanResult)
    latency_seconds: float = 0.0
    notes: list[str] = field(default_factory=list)


@dataclass
class DocumentSummary:
    """Map-reduce summary and 5 key takeaways for an uploaded document."""

    filename: str
    summary: str
    key_points: list[str]
    chunks_summarized: int


class RAGPipeline:
    """End-to-end RAG orchestrator combining retrieval, trust checks, and LangChain LLMs."""

    def __init__(
        self,
        config: AppConfig,
        retriever: HybridRetriever,
        embedder: EmbeddingService,
    ) -> None:
        self.config = config
        self.retriever = retriever
        self.embedder = embedder

    def condense_question(
        self,
        question: str,
        chat_history: Sequence[dict[str, str]],
        model=None,
    ) -> str:
        """Condense a follow-up question into a standalone query using recent history."""
        if not chat_history:
            return question.strip()

        recent = chat_history[-6:]
        history_text = "\n".join(
            f"{msg.get('role', 'user').title()}: {msg.get('content', '')[:400]}"
            for msg in recent
        )
        prompt = (
            "Given the conversation history and a follow-up user question, rewrite the "
            "follow-up question into a single clear standalone search query. "
            "Do NOT answer the question. If it is already standalone, return it unchanged.\n\n"
            f"History:\n{history_text}\n\nFollow-up question: {question}\n\nStandalone query:"
        )
        try:
            chat_model = model or build_chat_model(self.config, temperature=0.0)
            condensed = invoke_llm(
                chat_model,
                "You rewrite follow-up questions into standalone search queries.",
                prompt,
            )
            return condensed.strip() or question.strip()
        except Exception as exc:
            logger.warning("Query condensation fallback (%s); using raw question.", exc)
            return question.strip()

    def answer_question(
        self,
        question: str,
        chat_history: Sequence[dict[str, str]] | None = None,
        retrieval_mode: str | None = None,
        top_k: int | None = None,
        use_trust_layer: bool = True,
        allow_llm_without_context: bool = False,
    ) -> RAGAnswer:
        """Run condensation, retrieval, trust checks, LLM generation, and grounding."""
        t0 = time.perf_counter()
        mode = retrieval_mode or self.config.retrieval_mode
        k = top_k or self.config.top_k

        if allow_llm_without_context:
            chat_model = build_chat_model(self.config, temperature=0.2)
            answer_text = invoke_llm(
                chat_model,
                "You are a helpful AI assistant. Answer clearly and concisely.",
                question,
            )
            return RAGAnswer(
                question=question,
                standalone_question=question,
                answer=answer_text,
                retrieval_mode_requested="llm_only",
                retrieval_mode_used="llm_only",
                latency_seconds=time.perf_counter() - t0,
            )

        if self.retriever.count() == 0:
            raise ValueError(
                "No documents are indexed yet. Upload PDF, TXT, or DOCX files in the sidebar "
                "and click 'Process documents' first."
            )

        chat_model = build_chat_model(self.config, temperature=0.2)
        standalone = self.condense_question(question, chat_history or [], model=chat_model)
        ret: RetrievalResult = self.retriever.retrieve(standalone, mode=mode, top_k=k)

        if use_trust_layer and should_abstain(ret.confidence, self.config.abstention_threshold):
            grounding = GroundingReport(score=1.0, badge="Grounded", sentence_scores=[])
            return RAGAnswer(
                question=question,
                standalone_question=standalone,
                answer=ABSTENTION_MESSAGE,
                sources=ret.results,
                retrieval_mode_requested=ret.mode_requested,
                retrieval_mode_used=ret.mode_used,
                retrieval_confidence=ret.confidence,
                abstained=True,
                grounding=grounding,
                injection_scan=InjectionScanResult(),
                latency_seconds=time.perf_counter() - t0,
                notes=ret.notes + [
                    f"Abstained because retrieval confidence ({ret.confidence:.2f}) < threshold ({self.config.abstention_threshold:.2f})."
                ],
            )

        scan = scan_and_sanitize_chunks(ret.results) if use_trust_layer else InjectionScanResult()
        context_block = format_untrusted_context(
            ret.results,
            sanitized_texts=scan.sanitized_texts if use_trust_layer else None,
        )

        system_prompt = (
            TRUSTED_SYSTEM_PROMPT
            if use_trust_layer
            else "Answer the question using the context below and cite sources as [filename p.X]."
        )
        user_prompt = (
            f"Question: {standalone}\n\n"
            f"Retrieved Document Passages:\n{context_block}\n\n"
            "Provide a clear, well-cited answer:"
        )
        answer_text = invoke_llm(chat_model, system_prompt, user_prompt)
        abstained = ABSTENTION_MESSAGE.lower() in answer_text.lower()

        grounding = check_grounding(
            answer_text,
            ret.results,
            self.embedder,
            threshold=self.config.grounding_threshold,
        )

        return RAGAnswer(
            question=question,
            standalone_question=standalone,
            answer=answer_text,
            sources=ret.results,
            retrieval_mode_requested=ret.mode_requested,
            retrieval_mode_used=ret.mode_used,
            retrieval_confidence=ret.confidence,
            abstained=abstained,
            grounding=grounding,
            injection_scan=scan,
            latency_seconds=time.perf_counter() - t0,
            notes=ret.notes,
        )

    def summarize_document(self, doc: LoadedDocument) -> DocumentSummary:
        """Generate a map-reduce summary plus 5 key points for a document."""
        chat_model = build_chat_model(self.config, temperature=0.2)
        text = doc.full_text
        if not text.strip():
            raise ValueError(f"Document '{doc.filename}' has no text to summarize.")

        # Batch text into ~3000-char map windows so large PDFs don't exhaust RPM
        batch_size = 3000
        batches = [text[i : i + batch_size] for i in range(0, len(text), batch_size)]

        if len(batches) == 1:
            combined_notes = batches[0]
        else:
            map_summaries: list[str] = []
            for idx, batch in enumerate(batches, start=1):
                part = invoke_llm(
                    chat_model,
                    "You extract concise factual bullet notes from document sections.",
                    f"Summarize the main facts, rules, and figures from section {idx}/{len(batches)} "
                    f"of '{doc.filename}':\n\n{batch}",
                )
                map_summaries.append(part)
            combined_notes = "\n\n".join(map_summaries)

        reduce_prompt = (
            f"Synthesize the notes below from '{doc.filename}' into:\n"
            "1) A clear executive summary paragraph (100-150 words).\n"
            "2) Exactly 5 concise bulleted key points under the heading 'KEY POINTS:'.\n\n"
            f"Notes:\n{combined_notes}"
        )
        reduced = invoke_llm(
            chat_model,
            "You write accurate, grounded executive summaries and key takeaways.",
            reduce_prompt,
        )

        summary_part = reduced
        key_points: list[str] = []
        if "KEY POINTS:" in reduced:
            before, after = reduced.split("KEY POINTS:", 1)
            summary_part = before.strip()
            for line in after.splitlines():
                cleaned = line.strip().lstrip("-*•0123456789. ").strip()
                if cleaned:
                    key_points.append(cleaned)
        else:
            lines = [ln.strip() for ln in reduced.splitlines() if ln.strip()]
            key_points = [
                ln.lstrip("-*•0123456789. ").strip()
                for ln in lines
                if ln.lstrip().startswith(("-", "*", "•"))
            ][:5]

        return DocumentSummary(
            filename=doc.filename,
            summary=summary_part or reduced,
            key_points=key_points[:5],
            chunks_summarized=len(batches),
        )

    def suggest_starter_questions(
        self,
        documents: Sequence[LoadedDocument],
    ) -> list[str]:
        """Generate 3 realistic starter questions grounded in the uploaded documents."""
        if not documents:
            return []
        snippet = "\n\n".join(
            f"File: {d.filename}\n{d.full_text[:700]}" for d in documents[:3]
        )
        try:
            chat_model = build_chat_model(self.config, temperature=0.3)
            resp = invoke_llm(
                chat_model,
                "Generate exactly 3 short, specific questions a user can ask about the provided documents. Output one question per line without numbering.",
                snippet,
            )
            questions = [
                q.strip().lstrip("-*•0123456789. ").strip()
                for q in resp.splitlines()
                if len(q.strip()) > 10
            ]
            if len(questions) >= 3:
                return questions[:3]
        except LLMConfigurationError:
            pass
        except Exception as exc:
            logger.warning("Starter question generation fallback (%s)", exc)

        # Deterministic document-aware fallback when API key isn't configured yet
        names = [d.filename for d in documents[:3]]
        defaults = [
            f"What are the main rules and takeaways in {names[0]}?",
            f"Summarize the key numbers or targets mentioned in {names[-1]}.",
            "How do the uploaded documents compare on security and evaluation requirements?",
        ]
        return defaults[:3]
