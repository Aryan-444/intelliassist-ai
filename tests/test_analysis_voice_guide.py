"""Tests for sentiment/intent analysis, history export, voice modules, and self-explainability."""

from __future__ import annotations

from unittest.mock import patch

from src.analysis import IntentClassifier, SentimentAnalyzer, aggregate_corpus_sentiment
from src.config import INTENT_LABELS, AppConfig
from src.embeddings import EmbeddingService
from src.guide.app_help import AppHelpIndex
from src.guide.explain import ONBOARDING_TOUR, build_answer_explanation
from src.history import format_history_markdown
from src.ingestion import ingest_file
from src.voice.spoken_text import format_sources_for_speech, to_concise_spoken
from src.voice.stt import transcribe_audio_bytes
from src.voice.tts import build_browser_speech_html, synthesize_speech_mp3
from src.voice.voice_commands import detect_voice_command


def test_sentiment_and_intent_analysis() -> None:
    cfg = AppConfig.from_env()
    embedder = EmbeddingService("all-MiniLM-L6-v2")
    sentiment = SentimentAnalyzer(cfg.sentiment_model)
    intent = IntentClassifier(embedder=embedder, profile="lite")

    pos = sentiment.analyze("This assistant is super helpful and accurate!")
    neg = sentiment.analyze("This is terrible, broken, and frustrating.")
    assert pos.label == "POSITIVE"
    assert neg.label == "NEGATIVE"

    doc = ingest_file(cfg.sample_docs_dir / "intelliassist_study_notes.txt")
    corpus_sent = aggregate_corpus_sentiment([doc], sentiment)
    assert doc.filename in corpus_sent

    assert intent.classify("Summarize this document in 5 key points").label == "summary request"
    assert intent.classify("Compare FAISS and ChromaDB").label == "comparison"
    assert intent.classify("How do I upload a PDF in the sidebar?").label == "app help"
    assert intent.classify("What is the default chunk size?").label in INTENT_LABELS


def test_voice_spoken_text_commands_and_tts_stt() -> None:
    raw = (
        "**Answer:** The stipend is **$150 USD** [campus_research_policy_2026.pdf p.2]. "
        "See https://example.com for more details and read carefully across all sections."
    )
    spoken = to_concise_spoken(raw, max_words=60)
    assert "page 2 of campus_research_policy_2026.pdf" in spoken
    assert "https://" not in spoken
    assert "**" not in spoken
    assert len(spoken.split()) <= 60

    assert detect_voice_command("summarise") is not None
    assert detect_voice_command("read the sources").action == "read_sources"  # type: ignore[union-attr]
    assert detect_voice_command("repeat that").action == "repeat"  # type: ignore[union-attr]
    assert detect_voice_command("speak slower").action == "speak_slower"  # type: ignore[union-attr]
    assert detect_voice_command("speak faster").action == "speak_faster"  # type: ignore[union-attr]
    assert detect_voice_command("stop").action == "stop"  # type: ignore[union-attr]
    assert detect_voice_command("clear chat").action == "clear_chat"  # type: ignore[union-attr]
    assert detect_voice_command("what can you do").action == "capabilities"  # type: ignore[union-attr]
    assert detect_voice_command("help").action == "help"  # type: ignore[union-attr]
    assert detect_voice_command("What is the stipend?") is None

    assert "No document sources" in format_sources_for_speech([])

    html = build_browser_speech_html("Hello world", language_code="hi", rate=0.9)
    assert "speechSynthesis" in html
    assert "hi-IN" in html

    # Missing API key returns friendly STT error
    cfg = AppConfig(profile="lite", google_api_key=None, gemini_model="gemini-3.5-flash-lite")
    stt_err = transcribe_audio_bytes(b"RIFF....WAVEfmt ", cfg, language="English")
    assert stt_err.error is not None

    # Mock gTTS so offline unit tests don't rely on external TTS network calls
    with patch("src.voice.tts.gTTS") as mock_gtts:
        mock_gtts.return_value.write_to_fp.side_effect = lambda buf: buf.write(b"ID3FAKE")
        tts_res = synthesize_speech_mp3("Hello IntelliAssist", language="Kannada")
        assert tts_res.language_code == "kn"
        assert tts_res.audio_bytes == b"ID3FAKE"


def test_history_app_help_and_explainability() -> None:
    md = format_history_markdown(
        [
            {"role": "user", "content": "What is RRF?", "sentiment": "POSITIVE (0.9)", "intent": "factual lookup"},
            {
                "role": "assistant",
                "content": "RRF uses k=60 [notes.txt p.1].",
                "grounding_badge": "Grounded",
                "grounding_score": 0.81,
                "retrieval_mode": "hybrid",
                "sources": [{"filename": "notes.txt", "page": 1, "score": 0.049, "text": "RRF k=60"}],
            },
        ]
    )
    assert "# IntelliAssist AI" in md
    assert "[notes.txt p.1]" in md

    embedder = EmbeddingService("all-MiniLM-L6-v2")
    help_idx = AppHelpIndex(embedder=embedder)
    help_reply = help_idx.answer_help("How do voice commands work?")
    assert "IntelliAssist AI Help" in help_reply

    explain = build_answer_explanation(
        {
            "standalone_question": "What is RRF?",
            "retrieval_mode": "hybrid",
            "retrieval_confidence": 0.78,
            "grounding_score": 0.81,
            "grounding_badge": "Grounded",
            "abstained": False,
            "injection_flagged": False,
            "sources": [{"filename": "notes.txt", "page": 1, "score": 0.049}],
        }
    )
    assert "Grounded" in explain
    assert "notes.txt" in explain
    assert len(ONBOARDING_TOUR) == 5
