"""IntelliAssist AI: Smart Document AI Assistant — Streamlit Application."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from src.analysis import (
    IntentClassifier,
    SentimentAnalyzer,
    SentimentResult,
    aggregate_corpus_sentiment,
    release_analysis_models,
)
from src.chunking import DocumentChunk, chunk_documents
from src.config import AppConfig, configure_logging
from src.embeddings import (
    CrossEncoderReranker,
    EmbeddingService,
    release_models,
)
from src.guide.app_help import AppHelpIndex
from src.guide.explain import ONBOARDING_TOUR, build_answer_explanation
from src.history import format_history_markdown
from src.ingestion import (
    DocumentIngestionError,
    LoadedDocument,
    ingest_file,
    ingest_uploaded_file,
)
from src.llm import LLMConfigurationError
from src.rag import DocumentSummary, RAGPipeline
from src.retrieval import HybridRetriever
from src.vectorstore import create_vector_store
from src.voice.spoken_text import format_sources_for_speech, to_concise_spoken
from src.voice.stt import transcribe_audio_bytes
from src.voice.tts import (
    TTS_LANGUAGE_MAP,
    build_browser_speech_html,
    synthesize_speech_mp3,
)
from src.voice.voice_commands import detect_voice_command

configure_logging()
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="IntelliAssist AI — Smart Document Assistant",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle mobile-friendly styling & badge formatting
st.markdown(
    """
<style>
.badge-row { display:flex; flex-wrap:wrap; gap:6px; margin:4px 0 8px 0; }
.badge {
    display:inline-block; padding:2px 8px; border-radius:999px;
    font-size:12px; font-weight:600; border:1px solid #cbd5e1; background:#f8fafc; color:#0f172a;
}
.badge-green { background:#dcfce7; border-color:#86efac; color:#166534; }
.badge-amber { background:#fef3c7; border-color:#fcd34d; color:#92400e; }
.badge-red   { background:#fee2e2; border-color:#fca5a5; color:#991b1b; }
.badge-blue  { background:#dbeafe; border-color:#93c5fd; color:#1e40af; }
@media (max-width: 768px) {
    .stButton > button { width: 100%; }
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_cached_embedder(model_name: str) -> EmbeddingService:
    return EmbeddingService(model_name=model_name)


@st.cache_resource(show_spinner=False)
def get_cached_sentiment_analyzer(model_name: str) -> SentimentAnalyzer:
    return SentimentAnalyzer(model_name=model_name)


@st.cache_resource(show_spinner=False)
def get_cached_reranker(model_name: str) -> CrossEncoderReranker:
    return CrossEncoderReranker(model_name=model_name)


def _init_session_state() -> None:
    base_cfg = AppConfig.from_env()
    defaults: dict[str, Any] = {
        "config": base_cfg,
        "documents": [],
        "chunks": [],
        "doc_sentiments": {},
        "doc_summaries": {},
        "suggested_questions": [],
        "retriever": None,
        "messages": [],
        "tour_active": False,
        "tour_step": 0,
        "voice_language": "Auto",
        "tts_slow": False,
        "tts_rate": 1.0,
        "tts_muted": False,
        "pending_transcript": "",
        "last_audio_bytes": None,
        "user_interacted": False,
        "active_spoken_text": "",
        "active_spoken_audio": None,
        "active_spoken_lang": "en",
        "show_explain_idx": None,
        "last_voice_hash": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _build_badge_html(items: list[tuple[str, str]]) -> str:
    spans = [f'<span class="badge badge-{color}">{label}</span>' for label, color in items]
    return f'<div class="badge-row">{"".join(spans)}</div>'


def _clear_index() -> None:
    retriever: HybridRetriever | None = st.session_state.get("retriever")
    if retriever is not None:
        retriever.clear()
    st.session_state["retriever"] = None
    st.session_state["documents"] = []
    st.session_state["chunks"] = []
    st.session_state["doc_sentiments"] = {}
    st.session_state["doc_summaries"] = {}
    st.session_state["suggested_questions"] = []
    release_models()
    release_analysis_models()
    st.cache_resource.clear()


def _process_documents(
    loaded_docs: list[LoadedDocument],
    cfg: AppConfig,
    progress_bar: Any,
    status_box: Any,
) -> None:
    if not loaded_docs:
        st.warning("No readable documents to process.")
        return

    status_box.info("Step 1/4: Chunking extracted text...")
    progress_bar.progress(20)
    chunks: list[DocumentChunk] = chunk_documents(
        loaded_docs,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )

    status_box.info(f"Step 2/4: Loading embeddings ({cfg.embedding_model}) & building {cfg.vector_db.upper()} + TF-IDF/BM25 indexes...")
    progress_bar.progress(45)
    embedder = get_cached_embedder(cfg.embedding_model)
    reranker = (
        get_cached_reranker(cfg.reranker_model) if cfg.profile == "full" else None
    )
    vstore = create_vector_store(backend=cfg.vector_db, embedder=embedder)
    retriever = HybridRetriever(
        vector_store=vstore,
        embedder=embedder,
        profile=cfg.profile,
        rrf_k=cfg.rrf_k,
        reranker=reranker,
    )
    retriever.index_chunks(chunks)

    status_box.info("Step 3/4: Analyzing overall document sentiment...")
    progress_bar.progress(75)
    sentiment_analyzer = get_cached_sentiment_analyzer(cfg.sentiment_model)
    doc_sentiments: dict[str, SentimentResult] = aggregate_corpus_sentiment(
        loaded_docs,
        sentiment_analyzer,
    )

    status_box.info("Step 4/4: Generating starter question suggestions...")
    progress_bar.progress(90)
    rag = RAGPipeline(config=cfg, retriever=retriever, embedder=embedder)
    suggestions = rag.suggest_starter_questions(loaded_docs)

    st.session_state["documents"] = loaded_docs
    st.session_state["chunks"] = chunks
    st.session_state["retriever"] = retriever
    st.session_state["doc_sentiments"] = doc_sentiments
    st.session_state["doc_summaries"] = {}
    st.session_state["suggested_questions"] = suggestions

    progress_bar.progress(100)
    status_box.success(
        f"Indexed {len(loaded_docs)} document(s), {len(chunks)} chunks in {cfg.vector_db.upper()} ({cfg.profile} profile)."
    )


def _prepare_speech(text: str, full_read: bool = False) -> None:
    """Generate concise (or full) TTS audio for the current spoken text."""
    if st.session_state.get("tts_muted", False):
        return
    spoken = text if full_read else to_concise_spoken(text, max_words=60)
    lang_label = st.session_state.get("voice_language", "Auto")
    tts_res = synthesize_speech_mp3(
        spoken,
        language=lang_label,
        slow=bool(st.session_state.get("tts_slow", False)),
    )
    st.session_state["active_spoken_text"] = spoken
    st.session_state["active_spoken_audio"] = tts_res.audio_bytes
    st.session_state["active_spoken_lang"] = tts_res.language_code


def _handle_user_query(raw_query: str, cfg: AppConfig) -> None:
    """Process voice commands, app help intent, or full RAG QA for a user query."""
    query = raw_query.strip()
    if not query:
        return

    st.session_state["user_interacted"] = True
    embedder = get_cached_embedder(cfg.embedding_model)
    sentiment_analyzer = get_cached_sentiment_analyzer(cfg.sentiment_model)
    intent_clf = IntentClassifier(
        embedder=embedder,
        profile=cfg.profile,
        zero_shot_model=cfg.zero_shot_intent_model,
    )

    # 1. Pre-RAG Voice Command check
    cmd = detect_voice_command(query)
    if cmd is not None:
        _execute_voice_command(cmd.action, query, cfg)
        return

    # 2. Sentiment & Intent analysis per question
    q_sent = sentiment_analyzer.analyze(query)
    q_intent = intent_clf.classify(query)

    user_msg = {
        "role": "user",
        "content": query,
        "sentiment": f"{q_sent.label} ({q_sent.score:.2f})",
        "intent": q_intent.label,
    }
    st.session_state["messages"].append(user_msg)

    # 3. App Help intent -> dedicated tiny index over docs/APP_HELP.md
    if q_intent.label == "app help":
        help_idx = AppHelpIndex(embedder=embedder)
        help_answer = help_idx.answer_help(query)
        assistant_msg = {
            "role": "assistant",
            "content": help_answer,
            "sources": [],
            "retrieval_mode": "app_help_index",
            "retrieval_confidence": 1.0,
            "grounding_score": 1.0,
            "grounding_badge": "Grounded",
            "abstained": False,
            "injection_flagged": False,
            "injection_patterns": [],
            "standalone_question": query,
            "notes": ["Answered from dedicated docs/APP_HELP.md index (separate from user documents)."],
        }
        st.session_state["messages"].append(assistant_msg)
        _prepare_speech(help_answer)
        return

    # 4. Standard RAG pipeline
    retriever: HybridRetriever | None = st.session_state.get("retriever")
    if retriever is None or retriever.count() == 0:
        err_text = (
            "Please upload and process at least one document in the sidebar (or click "
            "**Load Sample Docs**) before asking document questions."
        )
        st.session_state["messages"].append(
            {
                "role": "assistant",
                "content": err_text,
                "sources": [],
                "retrieval_mode": cfg.retrieval_mode,
                "grounding_badge": "No Index",
            }
        )
        return

    rag = RAGPipeline(config=cfg, retriever=retriever, embedder=embedder)
    try:
        res = rag.answer_question(
            question=query,
            chat_history=st.session_state["messages"][:-1],
            retrieval_mode=cfg.retrieval_mode,
            top_k=cfg.top_k,
        )
        sources_payload = [
            {
                "filename": s.chunk.filename,
                "page": s.chunk.page,
                "score": s.score,
                "retriever": s.retriever,
                "text": s.chunk.text,
            }
            for s in res.sources
        ]
        assistant_msg = {
            "role": "assistant",
            "content": res.answer,
            "sources": sources_payload,
            "retrieval_mode": res.retrieval_mode_used,
            "retrieval_confidence": res.retrieval_confidence,
            "grounding_score": res.grounding.score,
            "grounding_badge": res.grounding.badge,
            "abstained": res.abstained,
            "injection_flagged": res.injection_scan.flagged,
            "injection_patterns": res.injection_scan.matched_patterns,
            "standalone_question": res.standalone_question,
            "notes": res.notes,
        }
        st.session_state["messages"].append(assistant_msg)
        _prepare_speech(res.answer)
    except LLMConfigurationError as exc:
        st.session_state["messages"].append(
            {
                "role": "assistant",
                "content": f"Configuration needed: {exc}",
                "sources": [],
                "retrieval_mode": cfg.retrieval_mode,
                "grounding_badge": "Config Needed",
            }
        )
    except Exception as exc:
        logger.exception("RAG query failed")
        st.session_state["messages"].append(
            {
                "role": "assistant",
                "content": f"Unable to generate answer: {exc}",
                "sources": [],
                "retrieval_mode": cfg.retrieval_mode,
                "grounding_badge": "Error",
            }
        )


def _execute_voice_command(action: str, raw_query: str, cfg: AppConfig) -> None:
    """Handle built-in voice commands before running RAG."""
    if action == "clear_chat":
        st.session_state["messages"] = []
        st.session_state["active_spoken_audio"] = None
        st.session_state["active_spoken_text"] = "Chat history cleared."
        return

    if action == "stop":
        st.session_state["tts_muted"] = True
        st.session_state["active_spoken_audio"] = None
        st.session_state["messages"].append({"role": "user", "content": raw_query, "intent": "voice command"})
        st.session_state["messages"].append(
            {"role": "assistant", "content": "Speech output stopped.", "sources": [], "grounding_badge": "Command"}
        )
        return

    if action == "speak_slower":
        st.session_state["tts_slow"] = True
        st.session_state["tts_rate"] = 0.8
        st.session_state["tts_muted"] = False
        reply = "Speech speed set to slower."
        st.session_state["messages"].extend([
            {"role": "user", "content": raw_query, "intent": "voice command"},
            {"role": "assistant", "content": reply, "sources": [], "grounding_badge": "Command"},
        ])
        _prepare_speech(reply)
        return

    if action == "speak_faster":
        st.session_state["tts_slow"] = False
        st.session_state["tts_rate"] = 1.25
        st.session_state["tts_muted"] = False
        reply = "Speech speed set to normal faster pace."
        st.session_state["messages"].extend([
            {"role": "user", "content": raw_query, "intent": "voice command"},
            {"role": "assistant", "content": reply, "sources": [], "grounding_badge": "Command"},
        ])
        _prepare_speech(reply)
        return

    if action == "repeat":
        st.session_state["tts_muted"] = False
        last_assistant = next(
            (m for m in reversed(st.session_state["messages"]) if m.get("role") == "assistant"),
            None,
        )
        if last_assistant:
            _prepare_speech(last_assistant["content"])
        else:
            _prepare_speech("There is no previous answer to repeat yet.")
        return

    if action == "read_sources":
        st.session_state["tts_muted"] = False
        last_assistant = next(
            (m for m in reversed(st.session_state["messages"]) if m.get("role") == "assistant" and m.get("sources")),
            None,
        )
        if last_assistant:
            names = [f"page {s['page']} of {s['filename']}" for s in last_assistant["sources"][:3]]
            spoken = "Sources used: " + ", ".join(dict.fromkeys(names)) + "."
        else:
            spoken = "No cited sources are attached to the previous answer."
        st.session_state["messages"].extend([
            {"role": "user", "content": raw_query, "intent": "voice command"},
            {"role": "assistant", "content": spoken, "sources": [], "grounding_badge": "Command"},
        ])
        _prepare_speech(spoken, full_read=True)
        return

    if action in ("help", "capabilities"):
        help_idx = AppHelpIndex(embedder=get_cached_embedder(cfg.embedding_model))
        reply = help_idx.answer_help("What can IntelliAssist AI do and how do I use it?")
        st.session_state["messages"].extend([
            {"role": "user", "content": raw_query, "intent": "app help"},
            {"role": "assistant", "content": reply, "sources": [], "grounding_badge": "App Help"},
        ])
        _prepare_speech(reply)
        return

    if action == "summarize":
        docs: list[LoadedDocument] = st.session_state.get("documents", [])
        if not docs:
            reply = "No documents are uploaded yet. Upload a document and process it first."
        else:
            retriever = st.session_state.get("retriever")
            rag = RAGPipeline(
                config=cfg,
                retriever=retriever,
                embedder=get_cached_embedder(cfg.embedding_model),
            )
            try:
                summary = rag.summarize_document(docs[0])
                bullets = "\n".join(f"- {pt}" for pt in summary.key_points)
                reply = f"**Summary of {summary.filename}:**\n{summary.summary}\n\n**Key Points:**\n{bullets}"
            except LLMConfigurationError as exc:
                reply = f"Configuration needed: {exc}"
        st.session_state["messages"].extend([
            {"role": "user", "content": raw_query, "intent": "summary request"},
            {"role": "assistant", "content": reply, "sources": [], "grounding_badge": "Summary"},
        ])
        _prepare_speech(reply)


def _render_sidebar() -> AppConfig:
    cfg: AppConfig = st.session_state["config"]

    with st.sidebar:
        st.title("IntelliAssist AI")
        st.caption("Smart Document AI Assistant (RAG)")

        if st.button("Guide Me (Tour)", use_container_width=True):
            st.session_state["tour_active"] = True
            st.session_state["tour_step"] = 0
            st.session_state["user_interacted"] = True

        st.divider()
        st.subheader("1. Document Upload")
        uploaded_files = st.file_uploader(
            "Upload PDF, TXT, or DOCX",
            type=["pdf", "txt", "docx"],
            accept_multiple_files=True,
        )

        col_proc, col_samp = st.columns(2)
        process_clicked = col_proc.button("Process documents", type="primary", use_container_width=True)
        load_samples_clicked = col_samp.button("Load Sample Docs", use_container_width=True)

        st.divider()
        st.subheader("2. Settings")
        provider = st.selectbox(
            "LLM Provider",
            options=["gemini", "openai"],
            index=0 if cfg.llm_provider == "gemini" else 1,
        )
        cfg.llm_provider = provider  # type: ignore[assignment]

        if provider == "gemini":
            model_val = st.text_input(
                "Gemini Model (from GEMINI_MODEL)",
                value=cfg.gemini_model or "",
                placeholder="e.g. gemini-3.5-flash-lite",
                help="Check https://ai.google.dev/gemini-api/docs/models",
            )
            cfg.gemini_model = model_val.strip() or None
        else:
            model_val = st.text_input(
                "OpenAI Model (from OPENAI_MODEL)",
                value=cfg.openai_model or "",
                placeholder="e.g. gpt-4o-mini",
                help="Check https://platform.openai.com/docs/models",
            )
            cfg.openai_model = model_val.strip() or None

        vector_db = st.selectbox(
            "Vector Database",
            options=["faiss", "chroma"],
            index=0 if cfg.vector_db == "faiss" else 1,
        )
        cfg.vector_db = vector_db  # type: ignore[assignment]

        retrieval_modes = ["hybrid", "dense", "bm25", "tfidf", "hybrid_rerank"]
        r_idx = retrieval_modes.index(cfg.retrieval_mode) if cfg.retrieval_mode in retrieval_modes else 0
        cfg.retrieval_mode = st.selectbox("Retrieval Mode", options=retrieval_modes, index=r_idx)  # type: ignore[assignment]

        cfg.top_k = st.slider("Top-K Chunks", min_value=1, max_value=10, value=int(cfg.top_k))
        cfg.chunk_size = st.slider("Chunk Size (chars)", min_value=200, max_value=1600, step=100, value=int(cfg.chunk_size))
        cfg.chunk_overlap = st.slider("Chunk Overlap (chars)", min_value=0, max_value=min(400, cfg.chunk_size - 50), step=50, value=min(int(cfg.chunk_overlap), cfg.chunk_size - 50))

        profile = st.selectbox("Runtime Profile", options=["lite", "full"], index=0 if cfg.profile == "lite" else 1)
        cfg.profile = profile  # type: ignore[assignment]

        st.divider()
        c1, c2 = st.columns(2)
        if c1.button("Clear chat", use_container_width=True):
            st.session_state["messages"] = []
            st.session_state["active_spoken_audio"] = None
            st.rerun()
        if c2.button("Clear index", use_container_width=True):
            _clear_index()
            st.success("Index cleared & memory released.")
            st.rerun()

        if st.session_state["documents"]:
            st.caption(
                f"Active index: {len(st.session_state['documents'])} doc(s), "
                f"{len(st.session_state['chunks'])} chunk(s)"
            )

        # Handle processing triggers inside sidebar feedback area
        if process_clicked:
            if not uploaded_files:
                st.warning("Please select at least one PDF, TXT, or DOCX file first.")
            else:
                progress = st.progress(0)
                status = st.empty()
                loaded: list[LoadedDocument] = []
                for idx, uf in enumerate(uploaded_files, start=1):
                    try:
                        loaded.append(
                            ingest_uploaded_file(uf, max_file_size_mb=cfg.max_file_size_mb)
                        )
                    except DocumentIngestionError as exc:
                        st.error(str(exc))
                    progress.progress(int(15 * idx / len(uploaded_files)))
                if loaded:
                    _process_documents(loaded, cfg, progress, status)

        if load_samples_clicked:
            sample_files = sorted(cfg.sample_docs_dir.glob("*"))
            loaded_samples: list[LoadedDocument] = []
            progress = st.progress(0)
            status = st.empty()
            for sf in sample_files:
                if sf.suffix.lower() in {".pdf", ".txt", ".docx"}:
                    try:
                        loaded_samples.append(ingest_file(sf, max_file_size_mb=cfg.max_file_size_mb))
                    except DocumentIngestionError as exc:
                        st.error(str(exc))
            if loaded_samples:
                _process_documents(loaded_samples, cfg, progress, status)

    st.session_state["config"] = cfg
    return cfg


def _render_onboarding_tour() -> None:
    if not st.session_state.get("tour_active"):
        return
    step_idx = int(st.session_state.get("tour_step", 0))
    step_idx = max(0, min(len(ONBOARDING_TOUR) - 1, step_idx))
    step = ONBOARDING_TOUR[step_idx]

    with st.container(border=True):
        st.subheader(f"Onboarding Tour — {step.title}")
        st.markdown(step.description)

        # Speak tour step if user already clicked
        if st.session_state.get("user_interacted") and not st.session_state.get("tts_muted"):
            tts_res = synthesize_speech_mp3(
                step.spoken_script,
                language=st.session_state.get("voice_language", "English"),
                slow=bool(st.session_state.get("tts_slow", False)),
            )
            if tts_res.audio_bytes:
                st.audio(tts_res.audio_bytes, format="audio/mp3")

        b1, b2, b3 = st.columns(3)
        if b1.button("Back", disabled=step_idx == 0, key="tour_back"):
            st.session_state["tour_step"] = step_idx - 1
            st.rerun()
        if b2.button("Next" if step_idx < len(ONBOARDING_TOUR) - 1 else "Finish", key="tour_next"):
            if step_idx < len(ONBOARDING_TOUR) - 1:
                st.session_state["tour_step"] = step_idx + 1
            else:
                st.session_state["tour_active"] = False
            st.rerun()
        if b3.button("Skip Tour", key="tour_skip"):
            st.session_state["tour_active"] = False
            st.rerun()


def _render_chat_tab(cfg: AppConfig) -> None:
    _render_onboarding_tour()

    # Friendly API key / model status check
    if not cfg.active_api_key() or not cfg.active_model_name():
        st.info(
            f"Configure `{ 'GOOGLE_API_KEY` + `GEMINI_MODEL' if cfg.llm_provider == 'gemini' else 'OPENAI_API_KEY` + `OPENAI_MODEL' }` "
            "in `.env` or Streamlit Secrets (or enter model name in Sidebar) to enable AI answers. "
            "Semantic Search, TF-IDF, BM25, and Sentiment/Intent analysis still work offline!"
        )

    # Greeting + 3 suggested questions from uploaded documents
    suggestions: list[str] = st.session_state.get("suggested_questions", [])
    if suggestions:
        st.markdown("**Suggested questions from your documents:**")
        cols = st.columns(len(suggestions))
        for idx, (col, q_txt) in enumerate(zip(cols, suggestions)):
            if col.button(q_txt, key=f"sugg_{idx}", use_container_width=True):
                _handle_user_query(q_txt, cfg)
                st.rerun()

    # Voice Input & Playback Controls bar
    with st.expander("Voice Assistant (Record Question & Audio Controls)", expanded=False):
        v1, v2, v3, v4 = st.columns([2, 1, 1, 1])
        lang = v1.selectbox(
            "Voice Language",
            options=["Auto", "English", "Hindi", "Kannada"],
            index=["Auto", "English", "Hindi", "Kannada"].index(st.session_state["voice_language"]),
        )
        st.session_state["voice_language"] = lang
        if v2.button("Slower" if not st.session_state["tts_slow"] else "Normal Speed", use_container_width=True):
            st.session_state["tts_slow"] = not st.session_state["tts_slow"]
            st.session_state["tts_rate"] = 0.8 if st.session_state["tts_slow"] else 1.0
        if v3.button("Replay Last", use_container_width=True):
            st.session_state["tts_muted"] = False
            last_asst = next(
                (m for m in reversed(st.session_state["messages"]) if m.get("role") == "assistant"),
                None,
            )
            if last_asst:
                _prepare_speech(last_asst["content"])
        if v4.button("Stop Audio", use_container_width=True):
            st.session_state["tts_muted"] = True
            st.session_state["active_spoken_audio"] = None

        audio_input = st.audio_input("Record a question or voice command")
        if audio_input is not None:
            raw_bytes = audio_input.read()
            audio_hash = hash(raw_bytes)
            if raw_bytes and audio_hash != st.session_state.get("last_voice_hash"):
                st.session_state["last_voice_hash"] = audio_hash
                with st.spinner("Transcribing audio (deleted immediately after)..."):
                    stt_res = transcribe_audio_bytes(
                        raw_bytes,
                        config=cfg,
                        language=st.session_state["voice_language"],
                        mime_type=getattr(audio_input, "type", "audio/wav") or "audio/wav",
                    )
                if stt_res.error:
                    st.error(stt_res.error)
                else:
                    st.session_state["pending_transcript"] = stt_res.transcript

        edited_transcript = st.text_input(
            "Edit transcript before sending",
            value=st.session_state.get("pending_transcript", ""),
            key="transcript_editor",
        )
        if st.button("Send Voice Query", type="primary"):
            if edited_transcript.strip():
                st.session_state["pending_transcript"] = ""
                _handle_user_query(edited_transcript, cfg)
                st.rerun()

    # Active spoken response player
    if st.session_state.get("active_spoken_text") and not st.session_state.get("tts_muted"):
        if st.session_state.get("active_spoken_audio"):
            st.audio(st.session_state["active_spoken_audio"], format="audio/mp3")
        else:
            components.html(
                build_browser_speech_html(
                    st.session_state["active_spoken_text"],
                    language_code=st.session_state.get("active_spoken_lang", "en"),
                    rate=float(st.session_state.get("tts_rate", 1.0)),
                ),
                height=52,
            )

    # Render chat history
    for idx, msg in enumerate(st.session_state["messages"]):
        role = msg.get("role", "user")
        with st.chat_message(role):
            badges: list[tuple[str, str]] = []
            if role == "user":
                if msg.get("sentiment"):
                    color = "green" if "POSITIVE" in msg["sentiment"] else ("red" if "NEGATIVE" in msg["sentiment"] else "blue")
                    badges.append((f"Sentiment: {msg['sentiment']}", color))
                if msg.get("intent"):
                    badges.append((f"Intent: {msg['intent']}", "blue"))
            else:
                g_badge = msg.get("grounding_badge")
                if g_badge:
                    g_score = msg.get("grounding_score")
                    g_str = f" ({g_score:.2f})" if isinstance(g_score, (int, float)) else ""
                    color = "green" if g_badge == "Grounded" else "amber"
                    badges.append((f"{g_badge}{g_str}", color))
                if msg.get("retrieval_mode"):
                    badges.append((f"Mode: {msg['retrieval_mode']}", "blue"))
                if msg.get("injection_flagged"):
                    badges.append(("Injection Filtered", "red"))

            if badges:
                st.markdown(_build_badge_html(badges), unsafe_allow_html=True)

            st.markdown(msg["content"])

            if role == "assistant":
                sources = msg.get("sources") or []
                if sources:
                    with st.expander(f"Sources ({len(sources)} retrieved chunks)"):
                        for s_idx, src in enumerate(sources, start=1):
                            st.markdown(
                                f"**{s_idx}. [{src['filename']} p.{src['page']}]** "
                                f"— `{src.get('retriever', 'rag')}` score: `{src['score']:.3f}`"
                            )
                            st.caption(src["text"])

                act1, act2 = st.columns([1, 1])
                if act1.button("Explain this answer", key=f"explain_{idx}"):
                    st.session_state["show_explain_idx"] = (
                        None if st.session_state.get("show_explain_idx") == idx else idx
                    )
                if act2.button("Read full answer", key=f"read_full_{idx}"):
                    st.session_state["tts_muted"] = False
                    _prepare_speech(msg["content"], full_read=True)
                    st.rerun()

                if st.session_state.get("show_explain_idx") == idx:
                    st.info(build_answer_explanation(msg))

    # Chat input & Markdown export
    prompt = st.chat_input("Ask a question about your uploaded documents...")
    if prompt:
        _handle_user_query(prompt, cfg)
        st.rerun()

    if st.session_state["messages"]:
        md_export = format_history_markdown(st.session_state["messages"])
        st.download_button(
            "Download History (.md)",
            data=md_export,
            file_name="intelliassist_chat_history.md",
            mime="text/markdown",
        )


def _render_semantic_search_tab(cfg: AppConfig) -> None:
    st.subheader("Semantic Search (MiniLM Embeddings vs. TF-IDF Comparison)")
    retriever: HybridRetriever | None = st.session_state.get("retriever")
    if retriever is None or retriever.count() == 0:
        st.info("Upload and process documents in the sidebar to run Semantic Search.")
        return

    query = st.text_input("Enter a search query", key="sem_search_query", placeholder="e.g. stipend for graduate research")
    if st.button("Search", type="primary", key="sem_search_btn") and query.strip():
        dense_res = retriever.retrieve(query, mode="dense", top_k=cfg.top_k)
        tfidf_res = retriever.retrieve(query, mode="tfidf", top_k=cfg.top_k)

        col_dense, col_tfidf = st.columns(2)
        with col_dense:
            st.markdown(f"#### Semantic Embeddings (`{cfg.embedding_model}`)")
            if not dense_res.results:
                st.write("No semantic matches found.")
            for i, hit in enumerate(dense_res.results, start=1):
                with st.container(border=True):
                    st.markdown(f"**#{i} [{hit.chunk.filename} p.{hit.chunk.page}]** — Cosine: `{hit.score:.3f}`")
                    st.write(hit.chunk.text)

        with col_tfidf:
            st.markdown("#### Lexical Baseline (`TF-IDF`)")
            if not tfidf_res.results:
                st.write("No TF-IDF keyword matches found.")
            for i, hit in enumerate(tfidf_res.results, start=1):
                with st.container(border=True):
                    st.markdown(f"**#{i} [{hit.chunk.filename} p.{hit.chunk.page}]** — TF-IDF: `{hit.score:.3f}`")
                    st.write(hit.chunk.text)


def _render_summaries_tab(cfg: AppConfig) -> None:
    st.subheader("Document Summarisation & Overall Sentiment Insights")
    docs: list[LoadedDocument] = st.session_state.get("documents", [])
    if not docs:
        st.info("Upload and process documents in the sidebar to view sentiment and generate summaries.")
        return

    sentiments: dict[str, SentimentResult] = st.session_state.get("doc_sentiments", {})
    summaries: dict[str, DocumentSummary] = st.session_state.get("doc_summaries", {})

    for doc in docs:
        sent = sentiments.get(doc.filename)
        with st.container(border=True):
            top_l, top_r = st.columns([3, 1])
            with top_l:
                st.markdown(f"### {doc.filename}")
                meta = f"Type: `{doc.file_type.upper()}` | Pages: `{doc.page_count}` | Size: `{doc.size_bytes / 1024:.1f} KB`"
                if sent:
                    meta += f" | Overall Sentiment: **{sent.label}** (`{sent.score:.2f}`)"
                st.caption(meta)
            with top_r:
                if st.button("Summarise", key=f"sum_{doc.filename}", type="primary", use_container_width=True):
                    retriever = st.session_state.get("retriever")
                    rag = RAGPipeline(
                        config=cfg,
                        retriever=retriever,
                        embedder=get_cached_embedder(cfg.embedding_model),
                    )
                    with st.spinner(f"Running map-reduce summarisation on {doc.filename}..."):
                        try:
                            summaries[doc.filename] = rag.summarize_document(doc)
                            st.session_state["doc_summaries"] = summaries
                        except LLMConfigurationError as exc:
                            st.error(str(exc))
                        except Exception as exc:
                            st.error(f"Summarisation failed: {exc}")

            if doc.filename in summaries:
                s_obj = summaries[doc.filename]
                st.markdown("**Executive Summary:**")
                st.write(s_obj.summary)
                st.markdown("**5 Key Points:**")
                for kp in s_obj.key_points:
                    st.markdown(f"- {kp}")


def _render_compare_tab(cfg: AppConfig) -> None:
    st.subheader("Compare Retrieval Modes Side-by-Side")
    retriever: HybridRetriever | None = st.session_state.get("retriever")
    if retriever is None or retriever.count() == 0:
        st.info("Upload and process documents in the sidebar to compare retrieval modes.")
        return

    query = st.text_input("Query to compare across all 5 retrieval strategies", key="cmp_query")
    if st.button("Compare Modes", type="primary", key="cmp_btn") and query.strip():
        results = retriever.compare_retrieval_modes(query, top_k=min(3, cfg.top_k))
        cols = st.columns(5)
        for col, mode_name in zip(cols, ["tfidf", "bm25", "dense", "hybrid", "hybrid_rerank"]):
            res = results[mode_name]
            with col:
                st.markdown(f"**{mode_name}**")
                st.caption(f"Used: `{res.mode_used}` | Conf: `{res.confidence:.3f}`")
                if res.notes:
                    st.caption(res.notes[0])
                for rank, hit in enumerate(res.results, start=1):
                    with st.container(border=True):
                        st.markdown(f"**#{rank} [{hit.chunk.filename} p.{hit.chunk.page}]**")
                        st.caption(f"Score: `{hit.score:.4f}`")
                        st.write(hit.chunk.text[:220] + ("..." if len(hit.chunk.text) > 220 else ""))


def main() -> None:
    _init_session_state()
    cfg = _render_sidebar()

    st.title("IntelliAssist AI: Smart Document AI Assistant")
    st.caption("Context-aware RAG Q&A, Hybrid Search, Map-Reduce Summaries, Trust Layer & Voice AI")

    tab_chat, tab_search, tab_summary, tab_compare = st.tabs(
        ["Chat", "Semantic Search", "Summaries & Insights", "Compare Retrieval Modes"]
    )

    with tab_chat:
        _render_chat_tab(cfg)
    with tab_search:
        _render_semantic_search_tab(cfg)
    with tab_summary:
        _render_summaries_tab(cfg)
    with tab_compare:
        _render_compare_tab(cfg)


if __name__ == "__main__":
    main()
