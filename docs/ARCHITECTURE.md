# IntelliAssist AI — System Architecture

## End-to-End RAG, Trust, Analysis & Voice Pipeline

```mermaid
flowchart TD
    U["User (Web / Mobile Browser)"] -->|Upload PDF/TXT/DOCX| ING["Ingestion & Cleaning (PyMuPDF, pypdf, python-docx)"]
    ING --> CHK["Recursive Chunking (chunk_size, overlap, filename + page metadata)"]
    CHK --> EMB["MiniLM Embeddings (all-MiniLM-L6-v2, lazy CPU)"]
    CHK --> SP["Sparse Indexes (TF-IDF + BM25Okapi)"]
    EMB --> VDB["Vector DB: FAISS (primary) or ChromaDB"]
    ING --> DOCSENT["Overall Document Sentiment (DistilBERT SST-2)"]

    U -->|Text or Voice st.audio_input| STT["STT (Gemini Audio in lite / faster-whisper in full)"]
    STT --> VCMD{"Pre-RAG Voice Command?"}
    VCMD -->|Yes| EXEC["Execute Command (summarise, read sources, repeat, speed, stop, clear, help)"]
    VCMD -->|No| NLP["Per-Query Sentiment (DistilBERT) & Intent (7 classes)"]

    NLP -->|Intent = app help| HELP["Dedicated App Help Index (docs/APP_HELP.md)"]
    NLP -->|Document Query| COND["Follow-up Query Condensation (LangChain)"]
    COND --> RET["Hybrid Retriever (TF-IDF + BM25 + Dense + RRF k=60 + optional Reranker)"]
    VDB --> RET
    SP --> RET

    RET --> ABST{"Confidence < Abstention Threshold?"}
    ABST -->|Yes| REFUSE["Abstain: 'The uploaded documents do not contain this information.'"]
    ABST -->|No| INJ["Trust Filter: Scan & Sanitize Prompt Injection + <UNTRUSTED_CONTEXT>"]
    INJ --> LLM["LangChain LLM (Gemini or OpenAI via env model)"]
    LLM --> GRD["Per-Sentence Cosine Grounding Check (Grounded / Low confidence)"]
    GRD --> UI["Streamlit UI: Cited Answer [file p.X] + Sources + Explainability"]
    UI --> TTS["Concise Spoken Summary (~60w) via gTTS / Browser speechSynthesis"]
```

## Memory-Safe `lite` vs `full` Profiles
- **`lite` (Default, <= 512 MB–1 GB RAM)**: `all-MiniLM-L6-v2`, FAISS `IndexFlatIP`, `TfidfVectorizer`, `BM25Okapi`, lazy `distilbert-base-uncased-finetuned-sst-2-english`, embedding-prototype intent classification, and Gemini Audio STT.
- **`full` (4 GB+ RAM)**: Adds `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking, `facebook/bart-large-mnli` zero-shot intent classification, and local `faster-whisper` STT.
