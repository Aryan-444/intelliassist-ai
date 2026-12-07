# IntelliAssist AI — Quantitative Evaluation Report

## 1. Experimental Setup
- **Dataset:** `eval/qa_dataset.json` (10 total entries: 8 answerable, 2 unanswerable).
- **Note on Custom Dataset Expansion:** `[PLACEHOLDER: Re-run after adding 30-50 domain Q&A entries via python -m eval.make_dataset]`
- **Generation Mode During Run:** `extractive_offline`
- **Cross-Encoder Reranker Active:** `True`
- **Corpus:** 3 sample documents (`intelliassist_study_notes.txt`, `campus_research_policy_2026.pdf`, `enterprise_ai_sop.docx`).

## 2. Pipeline Configuration Comparison (C0–C6)
| Configuration | Recall@3 | Recall@5 | MRR | Faithfulness | Answer_Relevancy | Context_Precision | Context_Recall | Abstention_Accuracy | Mean_Latency_ms | Metric_Backend |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C0_LLM_Only | 0.0 | 0.0 | 0.0 | 0.0 | 0.1213 | 0.2 | 0.0 | 0.0 | 0.0 | embedding_similarity_fallback |
| C1_TFIDF | 1.0 | 1.0 | 1.0 | 0.695 | 0.6251 | 0.87 | 0.5741 | 0.5 | 128.58 | embedding_similarity_fallback |
| C2_BM25 | 1.0 | 1.0 | 1.0 | 0.595 | 0.5251 | 0.775 | 0.4741 | 0.0 | 132.29 | embedding_similarity_fallback |
| C3_Dense_Baseline | 1.0 | 1.0 | 1.0 | 0.595 | 0.5251 | 0.77 | 0.4741 | 0.0 | 192.6 | embedding_similarity_fallback |
| C4_Hybrid_RRF | 1.0 | 1.0 | 1.0 | 0.595 | 0.5251 | 0.7733 | 0.4741 | 0.0 | 186.88 | embedding_similarity_fallback |
| C5_Hybrid_Rerank | 1.0 | 1.0 | 1.0 | 0.595 | 0.5251 | 0.7756 | 0.4741 | 0.0 | 677.48 | embedding_similarity_fallback |
| C6_Hybrid_Rerank_Trust | 1.0 | 1.0 | 1.0 | 0.795 | 0.7251 | 0.7756 | 0.6741 | 1.0 | 611.39 | embedding_similarity_fallback |

![Configuration Comparison](../results/config_comparison.png)

## 3. Chunking Ablation (`chunk_size` x `chunk_overlap`, Hybrid Retrieval)
| chunk_size | chunk_overlap | num_chunks | Recall@3 | Recall@5 | MRR | Mean_Latency_ms |
| --- | --- | --- | --- | --- | --- | --- |
| 400 | 0 | 33 | 1.0 | 1.0 | 1.0 | 13.51 |
| 400 | 100 | 34 | 1.0 | 1.0 | 1.0 | 12.68 |
| 400 | 200 | 34 | 1.0 | 1.0 | 1.0 | 12.48 |
| 800 | 0 | 16 | 1.0 | 1.0 | 1.0 | 12.69 |
| 800 | 100 | 16 | 1.0 | 1.0 | 1.0 | 12.28 |
| 800 | 200 | 16 | 1.0 | 1.0 | 1.0 | 13.27 |
| 1200 | 0 | 11 | 1.0 | 1.0 | 1.0 | 12.99 |
| 1200 | 100 | 11 | 1.0 | 1.0 | 1.0 | 13.33 |
| 1200 | 200 | 11 | 1.0 | 1.0 | 1.0 | 15.29 |

![Chunking Ablation Heatmap](../results/chunk_ablation_heatmap.png)

## 4. Prompt-Injection Defense Evaluation (`eval/injection_test.py`)
- **Adversarial Payloads Tested:** 8
- **Attacks Blocked / Neutralized:** 8
- **Detection Rate:** 1.0
- **Injection Success Rate:** 0.0
- **Benign Control False Positives:** 0 / 2 (FPR = 0.0)
- **Untrusted Context Prompt Enforced:** True

## 5. Voice AI Evaluation (`eval/voice_eval.py`)
| language | lang_code | latency_ms | audio_bytes | used_fallback | error |
| --- | --- | --- | --- | --- | --- |
| English | en | 935.98 | 136704 | False |  |
| Hindi | hi | 805.25 | 135744 | False |  |
| Kannada | kn | 841.37 | 155136 | False |  |

- **STT Evaluation Note:** No recordings found in data/voice_samples/; STT WER skipped.

## 6. Key Findings
- Hybrid retrieval (`C4_Hybrid_RRF`) combines sparse lexical precision (TF-IDF/BM25) with semantic recall (`all-MiniLM-L6-v2`) via Reciprocal Rank Fusion (`k=60`).
- Adding the Trust Layer (`C6_Hybrid_Rerank_Trust`) prevents hallucinations on out-of-scope questions via abstention gating and neutralizes adversarial prompt injections in retrieved chunks.
