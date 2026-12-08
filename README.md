# IntelliAssist AI: Smart Document AI Assistant

**Live Demo:** `[PLACEHOLDER: Insert your public Streamlit Cloud or Render URL here after deployment]`

IntelliAssist AI is an end-to-end, memory-safe **Retrieval-Augmented Generation (RAG)** web application built with **Streamlit**, **LangChain**, **Hugging Face**, **FAISS / ChromaDB**, and **Gemini / OpenAI**. Students and businesses can upload PDF, TXT, and DOCX files to ask cited questions, run semantic vs. TF-IDF search, generate map-reduce summaries, inspect sentiment/intent analytics, verify grounding against hallucinations and prompt injection, and interact via browser-based Voice AI.

---

## System Architecture

```mermaid
flowchart TD
    U["User (Web / Mobile Browser)"] -->|Upload PDF/TXT/DOCX| ING["Ingestion & Cleaning (PyMuPDF, pypdf, python-docx)"]
    ING --> CHK["Recursive Chunking (filename + page metadata)"]
    CHK --> EMB["MiniLM Embeddings (all-MiniLM-L6-v2)"]
    CHK --> SP["Sparse Indexes (TF-IDF + BM25Okapi)"]
    EMB --> VDB["Vector DB: FAISS (primary) or ChromaDB"]
    ING --> DOCSENT["Overall Document Sentiment (DistilBERT SST-2)"]

    U -->|Text or Voice st.audio_input| STT["STT (Gemini Audio lite / faster-whisper full)"]
    STT --> VCMD{"Pre-RAG Voice Command?"}
    VCMD -->|Yes| EXEC["Execute Command (summarise, read sources, repeat, speed, stop, clear, help)"]
    VCMD -->|No| NLP["Per-Question Sentiment & Intent (7 classes)"]

    NLP -->|Intent = app help| HELP["Dedicated App Help Index (docs/APP_HELP.md)"]
    NLP -->|Document Query| COND["Follow-up Query Condensation (LangChain)"]
    COND --> RET["Hybrid Retriever (TF-IDF + BM25 + Dense + RRF k=60 + optional Reranker)"]
    VDB --> RET
    SP --> RET

    RET --> ABST{"Confidence < Abstention Threshold?"}
    ABST -->|Yes| REFUSE["Abstain: 'The uploaded documents do not contain this information.'"]
    ABST -->|No| INJ["Trust Filter: Injection Scan + <UNTRUSTED_CONTEXT>"]
    INJ --> LLM["LangChain LLM (Gemini or OpenAI via env model)"]
    LLM --> GRD["Per-Sentence Cosine Grounding Check"]
    GRD --> UI["Streamlit UI: Cited Answer [file p.X] + Sources + Explainability"]
    UI --> TTS["Concise Spoken Summary (~60w) via gTTS / Web Speech Fallback"]
```

---

## Key Features

### Core Project Brief Features
1. **Document Upload (`PDF` / `TXT` / `DOCX`)**: Multi-file upload with progress bar, page-level extraction, friendly handling for scanned/empty PDFs, unsupported extensions, and oversize files (>25 MB).
2. **AI Chatbot with RAG**: LangChain pipeline with follow-up query condensation into standalone search queries.
3. **Semantic Search using Embeddings**: Dedicated tab ranking top-k chunks by `all-MiniLM-L6-v2` cosine similarity side-by-side with a TF-IDF comparison column.
4. **Text Summarisation**: Per-document map-reduce summarisation producing an executive summary plus 5 key points.
5. **Sentiment & Intent Analysis**: Per-question sentiment (`distilbert-base-uncased-finetuned-sst-2-english`), overall document sentiment after processing, and 7-class intent tagging (`factual lookup`, `summary request`, `comparison`, `explanation`, `opinion`, `app help`, `other`).
6. **Source Citation Display**: Inline `[filename p.X]` citations plus an expandable **Sources** panel showing filename, page, chunk text, and retrieval scores.
7. **Conversation History**: Persistent session chat log (`st.session_state`) with one-click Markdown (`.md`) download.
8. **Streamlit Web Interface**: Clean, mobile-friendly tabbed UI with sidebar controls (`PROFILE=lite|full`, `VECTOR_DB=faiss|chroma`, `LLM_PROVIDER=gemini|openai`).

### Advanced Capabilities
- **Hybrid Retrieval & Comparison**: `tfidf`, `bm25`, `dense`, `hybrid` (Reciprocal Rank Fusion `k=60`), and `hybrid_rerank` (Cross-Encoder in `full` profile), plus a **Compare Retrieval Modes** tab.
- **Trust & Anti-Hallucination Layer (`src/trust.py`)**: Treats retrieved text as `<UNTRUSTED_CONTEXT>`, filters prompt-injection patterns, computes per-sentence cosine grounding (`Grounded` / `Low confidence`), and abstains when confidence is below threshold.
- **Browser-Based Voice AI (`src/voice/`)**: `st.audio_input` recording, Gemini Audio (`lite`) or `faster-whisper` (`full`) transcription (Auto/English/Hindi/Kannada) with immediate audio deletion, editable transcript, concise ~60-word gTTS MP3 + browser `speechSynthesis` fallback, and pre-RAG voice commands (`summarise`, `read the sources`, `repeat that`, `speak slower/faster`, `stop`, `clear chat`, `what can you do`, `help`).
- **Self-Explainable Assistant (`src/guide/`)**: Step-by-step **Guide Me** tour (text + audio), isolated `docs/APP_HELP.md` micro-index for `app help`, **Explain this answer** button on every reply, and 3 document-grounded starter questions.

---

## Tech Stack Mapped to Brief

| Brief Requirement | Technology Implemented | Module(s) |
| :--- | :--- | :--- |
| Frontend | Streamlit (`>=1.41`, `st.chat_message`, `st.audio_input`) | `app.py` |
| Backend / AI | Python 3.11, LangChain, Gemini (`langchain-google-genai`) & OpenAI (`langchain-openai`) | `src/llm.py`, `src/rag.py` |
| NLP (Sparse & Dense) | `TfidfVectorizer`, `BM25Okapi`, Hugging Face `all-MiniLM-L6-v2` | `src/sparse.py`, `src/embeddings.py` |
| Sentiment & Intent | `distilbert-base-uncased-finetuned-sst-2-english`, MiniLM / `bart-large-mnli` | `src/analysis.py` |
| Vector Database | FAISS (`faiss-cpu`, primary) + ChromaDB (`chromadb`, `VECTOR_DB=chroma`) | `src/vectorstore.py` |
| Voice AI | `google-genai` Audio / `faster-whisper`, `gTTS`, Web Speech API fallback | `src/voice/*.py` |
| Deployment | Streamlit Community Cloud, Render (Docker), Optional HF Spaces | `requirements.txt`, `Dockerfile`, `render.yaml` |

---

## Local Setup & Running

### 1. Clone & Create Virtual Environment (Python 3.11)
```bash
git clone <your-repo-url>
cd intelliassist-ai
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment Variables & Model Names
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Set your API key and **explicit model name** (never hard-coded in source files):
- `LLM_PROVIDER=gemini` (or `openai`)
- `GOOGLE_API_KEY=...` and `GEMINI_MODEL=...` (default recommended in `.env.example`: `gemini-3.5-flash-lite`)
- `OPENAI_API_KEY=...` and `OPENAI_MODEL=...` (default recommended in `.env.example`: `gpt-4o-mini`)

**Where to check current official model names:**
- **Google Gemini models:** https://ai.google.dev/gemini-api/docs/models
- **OpenAI models:** https://platform.openai.com/docs/models

### 3. Generate Sample Documents & Run the App
```bash
python scripts/make_samples.py
streamlit run app.py
```
Click **Load Sample Docs** in the sidebar to immediately test with the 3 sample documents (`intelliassist_study_notes.txt`, `campus_research_policy_2026.pdf`, `enterprise_ai_sop.docx`).

---

## Evaluation & Testing

Run unit + integration + headless Streamlit smoke tests:
```bash
pytest -v
```

Run the quantitative RAG evaluation & chunking ablation suite:
```bash
python -m eval.run_eval
python -m eval.injection_test
python -m eval.voice_eval
```
Outputs (CSVs, JSONs, and PNG charts) are saved in `results/`. To add your own 30–50 ground-truth Q&A pairs, run:
```bash
python -m eval.make_dataset
```
To regenerate `docs/IntelliAssist_AI.pptx`, `docs/Evaluation_Report.md/.docx`, and `docs/Final_Project_Report.md/.docx` from the latest measured results:
```bash
python scripts/build_docs.py
```

---

## Deployment

- **Streamlit Community Cloud (Primary)**: Push to GitHub, deploy `app.py` on [share.streamlit.io](https://share.streamlit.io) with Python 3.11, and paste secrets from `.streamlit/secrets.toml.example`. See [docs/DEPLOY.md](docs/DEPLOY.md).
- **Render (Primary)**: Connect your repository as a Blueprint using `render.yaml` + `Dockerfile`, and set `GOOGLE_API_KEY` / `OPENAI_API_KEY` in Environment Variables. See [docs/DEPLOY.md](docs/DEPLOY.md).
- **Hugging Face Spaces (Optional Bonus)**: See [docs/DEPLOY_HF.md](docs/DEPLOY_HF.md) and `.github/workflows/sync_to_hf.yml` (Docker SDK requires `PORT=7860` and may require a paid HF tier).

---

## Project Structure

```text
├── app.py                        # Streamlit web application
├── requirements.txt              # CPU-only pinned dependencies
├── packages.txt                  # System apt deps (ffmpeg, libsndfile1)
├── runtime.txt                   # Python 3.11 pin
├── Dockerfile & render.yaml      # Render / container deployment
├── .streamlit/                   # Streamlit theme & secrets template
├── .github/workflows/            # Optional HF Spaces sync action
├── data/sample_docs/             # Sample TXT, PDF, and DOCX corpus
├── scripts/                      # Sample doc generator, model preload, report/PPT builder
├── src/
│   ├── config.py                 # Env + st.secrets config (lite/full, faiss/chroma)
│   ├── ingestion.py              # PDF, TXT, DOCX extraction & friendly errors
│   ├── chunking.py               # Recursive chunking with citation metadata
│   ├── embeddings.py             # Lazy MiniLM embeddings & optional cross-encoder
│   ├── vectorstore.py            # Unified FAISS + ChromaDB backends
│   ├── sparse.py                 # TF-IDF & BM25Okapi retrievers
│   ├── retrieval.py              # RRF hybrid fusion & mode comparison
│   ├── llm.py                    # LangChain Gemini / OpenAI wrapper
│   ├── trust.py                  # Injection filter, cosine grounding, abstention
│   ├── rag.py                    # Query condensation, cited QA, map-reduce summary
│   ├── analysis.py               # DistilBERT sentiment & 7-class intent
│   ├── history.py                # Chat history Markdown export
│   ├── voice/                    # STT, gTTS/Web Speech TTS, voice commands, spoken text
│   └── guide/                    # App Help isolated index, Explain answer, Onboarding tour
├── eval/                         # Q&A dataset, C0-C6 + ablation eval, injection & voice eval
├── tests/                        # Pytest unit, integration & smoke tests
├── results/                      # Evaluation CSVs, JSONs, and PNG plots
└── docs/                         # PPTX, Reports (.md/.docx), Demo Script, Guides
```

---

## Limitations

- **Scanned / Image-Only PDFs**: Without an external OCR pass, image-only PDFs raise a friendly warning rather than indexing blank text.
- **Free Cloud Tier RAM (`PROFILE=lite`)**: Heavy cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`), `bart-large-mnli`, and local `faster-whisper` are disabled in `lite` mode to stay within 512 MB–1 GB RAM limits.
- **Session-Scoped Indexes**: By default on ephemeral cloud containers, uploaded documents live in session/container memory until cleared or redeployed.
- **Voice Input Compatibility**: `st.audio_input` requires microphone permission in a modern HTTPS/localhost browser; text equivalents exist for all voice features.
