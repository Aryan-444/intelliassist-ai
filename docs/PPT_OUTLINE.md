# IntelliAssist AI — 12-Slide Presentation Outline

Generated automatically into `docs/IntelliAssist_AI.pptx` via `scripts/build_docs.py`.

1. **Title Slide**: IntelliAssist AI: Smart Document AI Assistant (Problem, Solution, Tech Stack Highlights)
2. **Problem Statement & Motivation**: Document overload for students & businesses, hallucination/cost/privacy gaps in generic chatbots
3. **Project Objectives & Learning Outcomes**: 8 core features, end-to-end NLP/RAG, vector DBs, cloud deployment
4. **System Architecture**: Ingestion -> Chunking -> Hybrid Retrieval (TF-IDF + BM25 + MiniLM + RRF) -> Trust Layer -> LangChain LLM -> UI & Voice
5. **Document Ingestion & Embeddings**: PDF/TXT/DOCX parsing, RecursiveCharacterTextSplitter, `all-MiniLM-L6-v2`, FAISS vs. ChromaDB
6. **Hybrid Retrieval & Semantic Search**: Lexical vs. Dense embeddings, Reciprocal Rank Fusion (`k=60`), side-by-side mode comparison
7. **Trust Layer & Self-Explainability**: `<UNTRUSTED_CONTEXT>`, prompt-injection filter, per-sentence cosine grounding, abstention, "Explain this answer"
8. **NLP Insights, Summarisation & Voice AI**: DistilBERT sentiment, 7-class intent, map-reduce 5-point summaries, browser Voice AI (EN/HI/KN)
9. **Streamlit UI Walkthrough (Screenshots Placeholder)**: Sidebar, Cited Chat, Semantic Search, Summaries, Compare Modes
10. **Quantitative Evaluation Results**: Measured Recall@3, Recall@5, MRR, Abstention Accuracy, Latency, and Chunking Ablation (`results/config_comparison.png`)
11. **Cloud Deployment & Memory-Safe `lite` Profile**: Streamlit Cloud, Render Docker, optional HF Spaces, 512 MB–1 GB optimization
12. **Limitations, Future Work & Conclusion**: Scanned PDF OCR, multi-user auth, takeaways & Q&A
