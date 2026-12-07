"""Sentiment and Intent Analysis for user queries and uploaded documents.

- Sentiment: Hugging Face `distilbert-base-uncased-finetuned-sst-2-english` (lazy-loaded).
- Intent (`factual lookup`, `summary request`, `comparison`, `explanation`, `opinion`, `app help`, `other`):
  - `lite` profile: embedding cosine similarity to intent prototypes via `all-MiniLM-L6-v2`.
  - `full` profile: zero-shot classification via `facebook/bart-large-mnli`.
"""

from __future__ import annotations

import gc
import logging
import threading
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.config import INTENT_LABELS
from src.embeddings import EmbeddingService
from src.ingestion import LoadedDocument

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_SENTIMENT_CACHE: dict[str, tuple[object, object]] = {}
_ZEROSHOT_CACHE: dict[str, object] = {}

INTENT_DESCRIPTIONS: dict[str, str] = {
    "factual lookup": "What is the exact number, date, deadline, fee, policy rule, person, or specific fact?",
    "summary request": "Summarize, give an overview, list key points, TLDR, or main takeaways of the document.",
    "comparison": "Compare, contrast, show differences or similarities between two methods, policies, or options.",
    "explanation": "Explain how or why something works, clarify a concept, mechanism, or step-by-step process.",
    "opinion": "Should we, is it good or bad, what do you think, evaluate pros and cons or recommend.",
    "app help": "How do I use IntelliAssist AI, upload files, change settings, use voice, or troubleshoot the app?",
    "other": "Greeting, casual chit-chat, or unrelated request.",
}


@dataclass
class SentimentResult:
    """Predicted sentiment label and confidence score."""

    label: str  # POSITIVE | NEGATIVE | NEUTRAL
    score: float


@dataclass
class IntentResult:
    """Predicted intent label and confidence score."""

    label: str
    score: float


class SentimentAnalyzer:
    """Lazy-loaded DistilBERT SST-2 sentiment analyzer."""

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased-finetuned-sst-2-english",
    ) -> None:
        self.model_name = model_name
        self._tokenizer = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        with _LOCK:
            if self.model_name in _SENTIMENT_CACHE:
                self._tokenizer, self._model = _SENTIMENT_CACHE[self.model_name]
                return
            from transformers import (  # noqa: PLC0415
                AutoModelForSequenceClassification,
                AutoTokenizer,
            )

            logger.info("Loading sentiment model: %s", self.model_name)
            tok = AutoTokenizer.from_pretrained(self.model_name)
            mdl = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            mdl.eval()
            _SENTIMENT_CACHE[self.model_name] = (tok, mdl)
            self._tokenizer, self._model = tok, mdl

    def analyze(self, text: str) -> SentimentResult:
        """Classify sentiment of a short query or passage."""
        cleaned = (text or "").strip()
        if not cleaned:
            return SentimentResult(label="NEUTRAL", score=0.5)
        self._ensure_loaded()
        import torch  # noqa: PLC0415

        inputs = self._tokenizer(  # type: ignore[misc]
            cleaned,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = self._model(**inputs).logits  # type: ignore[misc]
            probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        id2label = getattr(self._model.config, "id2label", {0: "NEGATIVE", 1: "POSITIVE"})  # type: ignore[union-attr]
        best_idx = int(np.argmax(probs))
        label = str(id2label.get(best_idx, "POSITIVE")).upper()
        return SentimentResult(label=label, score=float(probs[best_idx]))

    def analyze_document(self, doc: LoadedDocument, max_segments: int = 8) -> SentimentResult:
        """Compute overall document sentiment by sampling evenly across its text."""
        text = doc.full_text.strip()
        if not text:
            return SentimentResult(label="NEUTRAL", score=0.5)
        seg_len = 800
        segments = [text[i : i + seg_len] for i in range(0, len(text), seg_len)]
        if len(segments) > max_segments:
            step = max(1, len(segments) // max_segments)
            segments = segments[::step][:max_segments]

        pos_scores: list[float] = []
        neg_scores: list[float] = []
        for seg in segments:
            res = self.analyze(seg)
            if res.label == "POSITIVE":
                pos_scores.append(res.score)
                neg_scores.append(1.0 - res.score)
            else:
                neg_scores.append(res.score)
                pos_scores.append(1.0 - res.score)

        avg_pos = float(np.mean(pos_scores))
        avg_neg = float(np.mean(neg_scores))
        if abs(avg_pos - avg_neg) < 0.08:
            return SentimentResult(label="NEUTRAL", score=float(max(avg_pos, avg_neg)))
        if avg_pos >= avg_neg:
            return SentimentResult(label="POSITIVE", score=avg_pos)
        return SentimentResult(label="NEGATIVE", score=avg_neg)


class IntentClassifier:
    """Intent classifier supporting `lite` (MiniLM prototype similarity) and `full` (BART-MNLI)."""

    def __init__(
        self,
        embedder: EmbeddingService,
        profile: str = "lite",
        zero_shot_model: str = "facebook/bart-large-mnli",
    ) -> None:
        self.embedder = embedder
        self.profile = profile
        self.zero_shot_model = zero_shot_model
        self._proto_labels: list[str] = list(INTENT_LABELS)
        self._proto_vecs: np.ndarray | None = None
        self._zs_pipeline = None

    def _ensure_proto_vecs(self) -> np.ndarray:
        if self._proto_vecs is None:
            descs = [INTENT_DESCRIPTIONS[lbl] for lbl in self._proto_labels]
            self._proto_vecs = self.embedder.embed_texts(descs)
        return self._proto_vecs

    def _ensure_zero_shot(self):
        if self._zs_pipeline is not None:
            return self._zs_pipeline
        with _LOCK:
            if self.zero_shot_model in _ZEROSHOT_CACHE:
                self._zs_pipeline = _ZEROSHOT_CACHE[self.zero_shot_model]
                return self._zs_pipeline
            from transformers import pipeline  # noqa: PLC0415

            logger.info("Loading zero-shot intent model: %s", self.zero_shot_model)
            clf = pipeline("zero-shot-classification", model=self.zero_shot_model, device=-1)
            _ZEROSHOT_CACHE[self.zero_shot_model] = clf
            self._zs_pipeline = clf
            return clf

    def classify(self, query: str) -> IntentResult:
        """Classify a user query into one of the 7 IntelliAssist intent labels."""
        q = (query or "").strip()
        if not q:
            return IntentResult(label="other", score=1.0)

        lowered = q.lower()
        # High-precision routing hints for app help & explicit summary requests
        if any(
            phrase in lowered
            for phrase in (
                "how do i use",
                "how to upload",
                "how does intelliassist",
                "app help",
                "which button",
                "what can you do",
                "voice command",
                "change vector db",
                "sidebar",
            )
        ):
            return IntentResult(label="app help", score=0.92)

        if self.profile == "full":
            try:
                clf = self._ensure_zero_shot()
                out = clf(q, candidate_labels=INTENT_LABELS)
                return IntentResult(
                    label=str(out["labels"][0]),
                    score=float(out["scores"][0]),
                )
            except Exception as exc:
                logger.warning("Zero-shot intent fallback to lite (%s)", exc)

        # Lite profile: cosine similarity against prototype embeddings + subtle lexical hints
        proto_vecs = self._ensure_proto_vecs()
        q_vec = self.embedder.embed_query(q)
        sims = np.dot(proto_vecs, q_vec).astype(np.float32)

        # Gentle lexical priors to sharpen edge cases
        idx_map = {lbl: i for i, lbl in enumerate(self._proto_labels)}
        if any(w in lowered for w in ("summarize", "summarise", "summary", "key points", "overview", "tldr")):
            sims[idx_map["summary request"]] += 0.25
        elif any(w in lowered for w in ("compare", "difference", "versus", " vs ", "contrast")):
            sims[idx_map["comparison"]] += 0.25
        elif any(w in lowered for w in ("explain", "why ", "how does", "how do ")):
            sims[idx_map["explanation"]] += 0.15
        elif any(w in lowered for w in ("should ", "opinion", "recommend", "better", "think about")):
            sims[idx_map["opinion"]] += 0.18
        elif any(w in lowered for w in ("what is", "when ", "who ", "how much", "how many", "deadline", "limit", "where ")):
            sims[idx_map["factual lookup"]] += 0.18

        best_idx = int(np.argmax(sims))
        best_label = self._proto_labels[best_idx]
        # Map cosine similarity into a clean [0, 1] confidence display
        raw = float(sims[best_idx])
        conf = float(max(0.0, min(1.0, (raw + 0.2) / 1.1)))
        return IntentResult(label=best_label, score=conf)


def aggregate_corpus_sentiment(
    documents: Sequence[LoadedDocument],
    analyzer: SentimentAnalyzer,
) -> dict[str, SentimentResult]:
    """Analyze sentiment for each document and an overall corpus summary."""
    results: dict[str, SentimentResult] = {}
    for doc in documents:
        results[doc.filename] = analyzer.analyze_document(doc)
    return results


def release_analysis_models() -> None:
    """Release cached sentiment and zero-shot models."""
    with _LOCK:
        _SENTIMENT_CACHE.clear()
        _ZEROSHOT_CACHE.clear()
    gc.collect()
