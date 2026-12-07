# IntelliAssist AI: Smart Document AI Assistant — Final Project Report

**Author / Team:** `[PLACEHOLDER: Insert Student / Team Name(s) and Roll Number(s)]`  
**Institution:** `[PLACEHOLDER: Insert College / University & Department]`  
**Live Deployment URL:** `[PLACEHOLDER: Insert Streamlit Cloud / Render Public URL]`  

---

## Abstract
Students and knowledge workers increasingly rely on large collections of PDFs, lecture notes, and internal policy documents, yet generic AI chat interfaces suffer from high costs, lack of custom file grounding, and unverifiable hallucinations. **IntelliAssist AI** is an end-to-end Retrieval-Augmented Generation (RAG) web application built using Python 3.11, Streamlit, LangChain, Hugging Face transformers (`all-MiniLM-L6-v2` and `distilbert-base-uncased-finetuned-sst-2-english`), FAISS/ChromaDB vector stores, and configurable Gemini/OpenAI LLMs. Beyond core document Q&A, map-reduce summarisation, semantic search, and sentiment/intent analysis, the system incorporates Reciprocal Rank Fusion hybrid retrieval, a prompt-injection and cosine-grounding trust layer, browser-based multilingual Voice AI, and self-explainable onboarding. Quantitative evaluation on the sample corpus demonstrates reliable retrieval, `100%` prompt-injection filtering on tested payloads (`detection_rate=1.0`), and sub-second retrieval latency on CPU-only free-tier constraints.

## 1. Introduction
Managing unstructured knowledge across heterogeneous documents (academic handbooks, technical notes, standard operating procedures) is time-consuming when relying on manual Ctrl+F keyword searches. Modern NLP and Generative AI enable conversational interfaces over private corpora when coupled with Retrieval-Augmented Generation (RAG). IntelliAssist AI demonstrates a complete, production-ready RAG lifecycle suitable for both student study workflows and enterprise document intelligence.

## 2. Problem Statement
- Students and businesses struggle to search, synthesize, and verify facts across multi-format documents (PDF, TXT, DOCX).
- Commercial AI assistants are costly, rarely expose retrieval internals, and frequently fabricate facts without page-level citations.
- Free-tier cloud deployments impose tight memory limits (512 MB–1 GB RAM), requiring careful model selection and lazy resource management.

## 3. Objectives
1. Implement all 8 required core capabilities: multi-format Document Upload, RAG Chatbot, Semantic Search, Map-Reduce Summarisation, Sentiment & Intent Analysis, Source Citation Display, Conversation History, and Streamlit Web Interface.
2. Support dual vector database backends (`FAISS` primary, `ChromaDB` selectable) and dual LLM providers (`Gemini` default, `OpenAI` selectable) with zero hard-coded secrets or model IDs.
3. Add hybrid retrieval (TF-IDF + BM25 + MiniLM + RRF `k=60`), a trust/abstention layer, browser-based Voice AI (English/Hindi/Kannada), and self-explainability.
4. Benchmark pipeline configurations and deploy publicly on Streamlit Community Cloud and Render.

## 4. Literature Review
- **Dense Passage Retrieval & Sentence-BERT (Reimers & Gurevych, 2019):** Bi-encoder models such as `all-MiniLM-L6-v2` map passages into 384-dimensional normalized vector spaces for fast cosine similarity search, overcoming lexical mismatch in TF-IDF/BM25.
- **Retrieval-Augmented Generation (Lewis et al., 2020):** Grounding autoregressive LLMs with non-parametric retrieved memory dramatically reduces factual hallucinations and enables source attribution.
- **Reciprocal Rank Fusion (Cormack et al., 2009):** RRF (`1 / (k + rank)`) robustly merges heterogeneous sparse and dense rankings without requiring score calibration.
- **Indirect Prompt Injection & Grounding (Greshake et al., 2023):** Treating retrieved documents as untrusted data with explicit boundary tags, pattern sanitization, and faithfulness verification is essential for secure enterprise RAG.

## 5. System Design
The architecture follows a 7-stage pipeline (`docs/ARCHITECTURE.md`):
1. **Sample Corpus & Ingestion (`src/ingestion.py`):** PyMuPDF (`fitz`) + pypdf for PDFs, `python-docx` (paragraphs + tables) for DOCX, and multi-encoding TXT parsing, with friendly error classes for scanned/empty PDFs, unsupported files, and >25 MB uploads.
2. **Chunking (`src/chunking.py`):** `RecursiveCharacterTextSplitter` preserving `filename`, `page`, and `chunk_id`.
3. **Embeddings & Vector Store (`src/embeddings.py`, `src/vectorstore.py`):** Lazy CPU `all-MiniLM-L6-v2` embeddings indexed in `FAISSStore` (`IndexFlatIP`) or `ChromaStore`.
4. **Hybrid Retrieval (`src/sparse.py`, `src/retrieval.py`):** `TfidfRetriever`, `BM25Okapi`, dense search, and RRF (`k=60`), plus optional Cross-Encoder reranking in `full` profile.
5. **Trust Layer (`src/trust.py`):** `<UNTRUSTED_CONTEXT>` prompt isolation, regex injection sanitizer, per-sentence cosine grounding badge (`Grounded` / `Low confidence`), and abstention gating (`threshold=0.22`).
6. **NLP & Voice (`src/analysis.py`, `src/voice/`):** DistilBERT SST-2 sentiment, 7-class intent classification, browser `st.audio_input` STT (Gemini Audio in `lite`, `faster-whisper` in `full`) with immediate temp-audio deletion, and gTTS / Web Speech TTS.
7. **Self-Explainable UI (`app.py`, `src/guide/`):** 4-tab Streamlit UI, isolated `APP_HELP.md` index, **Explain this answer**, and 5-step **Guide Me** tour.

## 6. Implementation
The codebase is modularized under `src/`, `eval/`, `tests/`, `scripts/`, and `data/sample_docs/`. Configuration (`src/config.py`) reads `st.secrets` with fallback to environment variables, enforcing `GEMINI_MODEL` and `OPENAI_MODEL` via environment config. Memory usage is constrained in the default `PROFILE=lite` setting via `@st.cache_resource` lazy loading and explicit `Clear index` memory release.

## 7. Results
Evaluation executed via `python -m eval.run_eval` (`generation_mode=extractive_offline`, `dataset_size=10`):

| Configuration | Recall@3 | Recall@5 | MRR | Faithfulness | Answer_Relevancy | Context_Precision | Context_Recall | Abstention_Accuracy | Mean_Latency_ms | Metric_Backend |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C0_LLM_Only | 0.0 | 0.0 | 0.0 | 0.0 | 0.1213 | 0.2 | 0.0 | 0.0 | 0.0 | embedding_similarity_fallback |
| C1_TFIDF | 1.0 | 1.0 | 1.0 | 0.695 | 0.6251 | 0.87 | 0.5741 | 0.5 | 128.58 | embedding_similarity_fallback |
| C2_BM25 | 1.0 | 1.0 | 1.0 | 0.595 | 0.5251 | 0.775 | 0.4741 | 0.0 | 132.29 | embedding_similarity_fallback |
| C3_Dense_Baseline | 1.0 | 1.0 | 1.0 | 0.595 | 0.5251 | 0.77 | 0.4741 | 0.0 | 192.6 | embedding_similarity_fallback |
| C4_Hybrid_RRF | 1.0 | 1.0 | 1.0 | 0.595 | 0.5251 | 0.7733 | 0.4741 | 0.0 | 186.88 | embedding_similarity_fallback |
| C5_Hybrid_Rerank | 1.0 | 1.0 | 1.0 | 0.595 | 0.5251 | 0.7756 | 0.4741 | 0.0 | 677.48 | embedding_similarity_fallback |
| C6_Hybrid_Rerank_Trust | 1.0 | 1.0 | 1.0 | 0.795 | 0.7251 | 0.7756 | 0.6741 | 1.0 | 611.39 | embedding_similarity_fallback |

- **Prompt Injection Resistance:** `detection_rate=1.0`, `injection_success_rate=0.0`, `false_positive_rate=0.0`.
- **Custom 30–50 Question Benchmark:** `[PLACEHOLDER: Insert updated metrics after adding 30-50 domain questions with eval/make_dataset.py]`
- **UI Screenshots:** `[PLACEHOLDER: Insert captured screenshots of Chat, Semantic Search, Summaries, and Compare Retrieval tabs]`

## 8. Deployment
- **Streamlit Community Cloud:** Uses `app.py`, `requirements.txt` (CPU PyTorch index), `packages.txt` (`ffmpeg`, `libsndfile1`), `runtime.txt` (`python-3.11`), `.streamlit/config.toml`, and `st.secrets`.
- **Render:** Uses `Dockerfile` and `render.yaml` binding dynamically to `$PORT` with `/_stcore/health`.
- **Hugging Face Spaces (Optional):** Configured via `docs/README_HF.md` (`sdk: docker`, `app_port: 7860`) and `.github/workflows/sync_to_hf.yml`.

## 9. Limitations
- Image-only scanned PDFs without embedded text require external OCR preprocessing.
- Free cloud tiers (512 MB–1 GB RAM) restrict heavy local models (`bart-large-mnli`, `faster-whisper`) to `PROFILE=full` hosts.
- In-memory/ephemeral session indexes reset when cloud containers restart unless backed by external storage.

## 10. Conclusion
IntelliAssist AI fulfills all core project brief objectives and adds production-grade hybrid retrieval, grounding verification, prompt-injection defense, multilingual voice accessibility, and transparent explainability.

## 11. References
1. Lewis, P., et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS.
2. Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. EMNLP.
3. Cormack, G. V., Clarke, C. L., & Buettcher, S. (2009). *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*. SIGIR.
4. Sanh, V., et al. (2019). *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter*. NeurIPS Workshop.
5. Douze, M., et al. (2024). *The Faiss Library*. Meta AI.
6. LangChain Documentation (`python.langchain.com`) & Streamlit Documentation (`docs.streamlit.io`).
