# IntelliAssist AI — Application Help & User Guide

## 1. Uploading and Processing Documents
IntelliAssist AI supports PDF, TXT, and DOCX files up to 25 MB each.
1. Open the left **Sidebar** and use the **Upload Documents** picker (or click **Load Sample Docs** to test immediately).
2. Adjust **Chunk Size** (default 800 characters), **Chunk Overlap** (default 100), **Vector DB** (`faiss` or `chroma`), **Retrieval Mode** (`hybrid` default), and **LLM Provider** (`gemini` or `openai`).
3. Click **Process Documents** to extract text, compute MiniLM embeddings, build TF-IDF/BM25 and vector indexes, and analyze overall document sentiment.
If a PDF is image-only/scanned with no embedded text, IntelliAssist AI displays a friendly warning asking for a searchable PDF.

## 2. Asking Questions & Citations
Type a question in the **Chat** tab or use **Voice Input** (`st.audio_input`). Follow-up questions are automatically condensed into standalone search queries using your conversation history.
Every answer includes inline citations like `[filename p.X]` and an expandable **Sources** panel showing exact filenames, page numbers, chunk text, and retrieval scores.

## 3. Summarisation & Sentiment/Intent Analysis
- In the **Summaries & Insights** tab, click **Summarise** on any uploaded document to run map-reduce summarisation and generate 5 key bullet points.
- Every question receives a **Sentiment** badge (`distilbert-base-uncased-finetuned-sst-2-english`) and an **Intent** badge (`factual lookup`, `summary request`, `comparison`, `explanation`, `opinion`, `app help`, `other`).
- Overall document sentiment is computed automatically after processing.

## 4. Semantic Search & Compare Retrieval Modes
- **Semantic Search Tab**: Enter any query to see top-k chunks ranked by `all-MiniLM-L6-v2` cosine similarity alongside a **TF-IDF Comparison** column.
- **Compare Retrieval Modes Tab**: Inspect `tfidf`, `bm25`, `dense`, `hybrid` (RRF `k=60`), and `hybrid_rerank` results side by side.

## 5. Trust, Grounding & Explainability
- Retrieved document chunks are wrapped in `<UNTRUSTED_CONTEXT>` tags and scanned for prompt-injection patterns.
- Each answer displays a **Grounded** or **Low confidence** badge computed via per-sentence cosine similarity against retrieved passages.
- If retrieval confidence falls below the abstention threshold (default 0.22), IntelliAssist AI responds: `"The uploaded documents do not contain this information."`
- Click **Explain this answer** under any assistant response to inspect which chunks, pages, retrieval scores, grounding score, and injection checks produced it.

## 6. Voice Assistant & Voice Commands
Use the microphone recorder in the Chat tab (or switch language between Auto, English, Hindi, and Kannada). You can edit the transcript before sending. Audio is deleted immediately after transcription.
Supported voice commands (handled before RAG):
- `summarise` — Summarize the active document
- `read the sources` — Read aloud the cited documents and pages from the last answer
- `repeat that` — Replay the last spoken summary
- `speak slower` / `speak faster` — Adjust TTS playback speed
- `stop` — Stop speech playback
- `clear chat` — Clear conversation history
- `what can you do` / `help` — Explain IntelliAssist AI capabilities

## 7. API Keys & Troubleshooting
- **Missing API Key**: Add `GOOGLE_API_KEY` and `GEMINI_MODEL` (or `OPENAI_API_KEY` and `OPENAI_MODEL`) in `.env` or Streamlit Cloud Secrets.
- **Memory Limits (`PROFILE=lite`)**: Default `lite` mode keeps RAM well under 512 MB–1 GB free cloud limits by lazily loading `all-MiniLM-L6-v2` and `distilbert` only when needed.
- **Clearing State**: Use **Clear Chat** to reset conversation history or **Clear Index** to wipe the vector database and release cached models.
