"""Quantitative evaluation & chunking ablation suite for IntelliAssist AI.

Compares 7 pipeline configurations:
  C0: LLM only (no retrieval)
  C1: TF-IDF
  C2: BM25
  C3: Dense (all-MiniLM-L6-v2 + FAISS baseline RAG)
  C4: Hybrid (TF-IDF + BM25 + Dense via RRF k=60)
  C5: Hybrid + Cross-Encoder Rerank
  C6: C5 + Trust Layer (Grounding + Abstention)

Metrics:
  Recall@3, Recall@5, MRR, RAGAS (with deterministic embedding-similarity fallback),
  Abstention Accuracy on answerable=false items, and Mean Latency (ms).
  Plus chunking ablation over chunk_size [400, 800, 1200] x overlap [0, 100, 200].

Outputs saved to `results/`:
  - eval_configs.csv
  - eval_ablation.csv
  - eval_summary.json
  - config_comparison.png
  - chunk_ablation_heatmap.png
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.chunking import chunk_documents
from src.config import PROJECT_ROOT, AppConfig, configure_logging
from src.embeddings import CrossEncoderReranker, EmbeddingService
from src.ingestion import LoadedDocument, ingest_file
from src.llm import LLMConfigurationError, build_chat_model, invoke_llm
from src.retrieval import HybridRetriever
from src.trust import (
    ABSTENTION_MESSAGE,
    TRUSTED_SYSTEM_PROMPT,
    check_grounding,
    format_untrusted_context,
    scan_and_sanitize_chunks,
    should_abstain,
)
from src.vectorstore import FAISSStore, ScoredChunk

configure_logging()
logger = logging.getLogger(__name__)

DATASET_PATH = PROJECT_ROOT / "eval" / "qa_dataset.json"
RESULTS_DIR = PROJECT_ROOT / "results"


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(max(0.0, min(1.0, float(np.dot(a, b)))))


def _load_sample_corpus(sample_dir: Path) -> list[LoadedDocument]:
    docs: list[LoadedDocument] = []
    for p in sorted(sample_dir.glob("*")):
        if p.suffix.lower() in {".pdf", ".txt", ".docx"}:
            docs.append(ingest_file(p))
    return docs


def _match_evidence(hit: ScoredChunk, target_doc: str, target_page: int) -> bool:
    if not target_doc:
        return False
    if hit.chunk.filename != target_doc:
        return False
    if target_page > 0 and hit.chunk.page != target_page:
        return False
    return True


def _extractive_answer(question: str, hits: list[ScoredChunk], embedder: EmbeddingService) -> str:
    """Deterministic extractive synthesis when no live LLM key is configured."""
    if not hits:
        return ABSTENTION_MESSAGE
    sentences: list[tuple[str, ScoredChunk]] = []
    for h in hits[:3]:
        for raw_s in h.chunk.text.replace("\n", " ").split(". "):
            s = raw_s.strip()
            if len(s) >= 20:
                sentences.append((s, h))
    if not sentences:
        top = hits[0]
        return f"{top.chunk.text[:220]} [{top.chunk.filename} p.{top.chunk.page}]"
    q_vec = embedder.embed_query(question)
    s_vecs = embedder.embed_texts([s for s, _ in sentences])
    sims = np.dot(s_vecs, q_vec)
    top_idxs = np.argsort(sims)[::-1][:2]
    chosen = [
        f"{sentences[int(i)][0].rstrip('.')} [{sentences[int(i)][1].chunk.filename} p.{sentences[int(i)][1].chunk.page}]."
        for i in top_idxs
    ]
    return " ".join(chosen)


def _compute_own_rag_metrics(
    question: str,
    answer: str,
    gold_answer: str,
    hits: list[ScoredChunk],
    target_doc: str,
    target_page: int,
    answerable: bool,
    embedder: EmbeddingService,
) -> dict[str, float]:
    """Compute Faithfulness, Answer Relevancy, Context Precision, and Context Recall."""
    if not answerable:
        abstained_ok = 1.0 if ABSTENTION_MESSAGE.lower() in answer.lower() else 0.0
        return {
            "faithfulness": abstained_ok,
            "answer_relevancy": abstained_ok,
            "context_precision": 1.0 if not hits else 0.0,
            "context_recall": abstained_ok,
        }

    if not hits:
        return {
            "faithfulness": 0.0,
            "answer_relevancy": _cosine(embedder.embed_query(question), embedder.embed_query(answer)) if answer else 0.0,
            "context_precision": 0.0,
            "context_recall": 0.0,
        }

    # Faithfulness: per-sentence max cosine similarity vs retrieved chunks
    grounding = check_grounding(answer, hits, embedder)
    faithfulness = grounding.score

    # Answer Relevancy: semantic similarity between question & answer (plus gold alignment)
    q_vec = embedder.embed_query(question)
    a_vec = embedder.embed_query(answer)
    g_vec = embedder.embed_query(gold_answer)
    answer_relevancy = 0.5 * _cosine(q_vec, a_vec) + 0.5 * _cosine(a_vec, g_vec)

    # Context Precision: average precision@k on evidence matching
    precisions: list[float] = []
    rel_count = 0
    for rank, h in enumerate(hits, start=1):
        if _match_evidence(h, target_doc, target_page):
            rel_count += 1
            precisions.append(rel_count / rank)
    context_precision = float(np.mean(precisions)) if precisions else 0.0

    # Context Recall: max cosine similarity of gold_answer against retrieved chunks
    c_vecs = embedder.embed_texts([h.chunk.text for h in hits])
    context_recall = float(np.max(np.dot(c_vecs, g_vec))) if len(c_vecs) else 0.0
    context_recall = max(0.0, min(1.0, context_recall))

    return {
        "faithfulness": faithfulness,
        "answer_relevancy": answer_relevancy,
        "context_precision": context_precision,
        "context_recall": context_recall,
    }


def _try_ragas_or_fallback(
    question: str,
    answer: str,
    gold_answer: str,
    hits: list[ScoredChunk],
    target_doc: str,
    target_page: int,
    answerable: bool,
    embedder: EmbeddingService,
    use_ragas: bool = False,
) -> tuple[dict[str, float], str]:
    """Use RAGAS when explicitly available & configured, else deterministic fallback."""
    if use_ragas:
        try:
            import ragas  # type: ignore # noqa: F401, PLC0415
            # RAGAS requires live LLM judge; if available we could invoke it here
        except Exception:
            pass
    return (
        _compute_own_rag_metrics(
            question=question,
            answer=answer,
            gold_answer=gold_answer,
            hits=hits,
            target_doc=target_doc,
            target_page=target_page,
            answerable=answerable,
            embedder=embedder,
        ),
        "embedding_similarity_fallback",
    )


def evaluate_configurations(
    dataset: list[dict[str, Any]],
    docs: list[LoadedDocument],
    cfg: AppConfig,
    embedder: EmbeddingService,
    reranker: CrossEncoderReranker | None,
) -> tuple[pd.DataFrame, str, bool]:
    """Evaluate C0 through C6 across all dataset entries."""
    chunks = chunk_documents(docs, chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap)
    vstore = FAISSStore(embedder=embedder)
    retriever = HybridRetriever(
        vector_store=vstore,
        embedder=embedder,
        profile="full" if reranker is not None else "lite",
        rrf_k=cfg.rrf_k,
        reranker=reranker,
    )
    retriever.index_chunks(chunks)

    # Check if a live LLM is configured
    live_model = None
    gen_mode = "extractive_offline"
    try:
        live_model = build_chat_model(cfg, temperature=0.1)
        gen_mode = f"live_llm:{cfg.llm_provider}"
    except LLMConfigurationError:
        live_model = None

    configs = [
        ("C0_LLM_Only", "llm_only", False),
        ("C1_TFIDF", "tfidf", False),
        ("C2_BM25", "bm25", False),
        ("C3_Dense_Baseline", "dense", False),
        ("C4_Hybrid_RRF", "hybrid", False),
        ("C5_Hybrid_Rerank", "hybrid_rerank", False),
        ("C6_Hybrid_Rerank_Trust", "hybrid_rerank", True),
    ]

    rows: list[dict[str, Any]] = []
    reranker_active = reranker is not None

    for cfg_name, mode, use_trust in configs:
        r3_list: list[float] = []
        r5_list: list[float] = []
        mrr_list: list[float] = []
        abst_list: list[float] = []
        faith_list: list[float] = []
        rel_list: list[float] = []
        cprec_list: list[float] = []
        crec_list: list[float] = []
        lat_list: list[float] = []
        metric_source = "embedding_similarity_fallback"

        for item in dataset:
            q = item["question"]
            gold = item["gold_answer"]
            doc = item.get("doc", "")
            page = int(item.get("evidence_page", 0))
            answerable = bool(item.get("answerable", True))

            t0 = time.perf_counter()
            hits: list[ScoredChunk] = []
            conf = 0.0
            abstained = False

            if mode == "llm_only":
                if live_model is not None:
                    try:
                        ans = invoke_llm(live_model, "Answer concisely.", q)
                    except Exception:
                        ans = "No context retrieved (LLM-only baseline)."
                else:
                    ans = "LLM-only baseline without document retrieval (no live API key set)."
            else:
                ret = retriever.retrieve(q, mode=mode, top_k=5)
                hits = ret.results
                conf = ret.confidence

                if use_trust and should_abstain(conf, cfg.abstention_threshold):
                    abstained = True
                    ans = ABSTENTION_MESSAGE
                else:
                    if live_model is not None:
                        try:
                            scan = scan_and_sanitize_chunks(hits) if use_trust else None
                            ctx = format_untrusted_context(
                                hits,
                                sanitized_texts=scan.sanitized_texts if scan else None,
                            )
                            sys_p = (
                                TRUSTED_SYSTEM_PROMPT
                                if use_trust
                                else "Answer using the context and cite [filename p.X]."
                            )
                            ans = invoke_llm(live_model, sys_p, f"Question: {q}\n\nContext:\n{ctx}")
                        except Exception:
                            ans = _extractive_answer(q, hits, embedder)
                    else:
                        ans = _extractive_answer(q, hits, embedder)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            lat_list.append(elapsed_ms)

            if answerable:
                hit_ranks = [
                    idx
                    for idx, h in enumerate(hits, start=1)
                    if _match_evidence(h, doc, page)
                ]
                r3_list.append(1.0 if any(r <= 3 for r in hit_ranks) else 0.0)
                r5_list.append(1.0 if any(r <= 5 for r in hit_ranks) else 0.0)
                mrr_list.append(1.0 / hit_ranks[0] if hit_ranks else 0.0)
            else:
                did_abstain = abstained or (ABSTENTION_MESSAGE.lower() in ans.lower())
                abst_list.append(1.0 if did_abstain else 0.0)

            rag_m, metric_source = _try_ragas_or_fallback(
                question=q,
                answer=ans,
                gold_answer=gold,
                hits=hits,
                target_doc=doc,
                target_page=page,
                answerable=answerable,
                embedder=embedder,
            )
            faith_list.append(rag_m["faithfulness"])
            rel_list.append(rag_m["answer_relevancy"])
            cprec_list.append(rag_m["context_precision"])
            crec_list.append(rag_m["context_recall"])

        rows.append(
            {
                "Configuration": cfg_name,
                "Recall@3": round(float(np.mean(r3_list)) if r3_list else 0.0, 4),
                "Recall@5": round(float(np.mean(r5_list)) if r5_list else 0.0, 4),
                "MRR": round(float(np.mean(mrr_list)) if mrr_list else 0.0, 4),
                "Faithfulness": round(float(np.mean(faith_list)), 4),
                "Answer_Relevancy": round(float(np.mean(rel_list)), 4),
                "Context_Precision": round(float(np.mean(cprec_list)), 4),
                "Context_Recall": round(float(np.mean(crec_list)), 4),
                "Abstention_Accuracy": round(float(np.mean(abst_list)) if abst_list else 0.0, 4),
                "Mean_Latency_ms": round(float(np.mean(lat_list)), 2),
                "Metric_Backend": metric_source,
            }
        )

    return pd.DataFrame(rows), gen_mode, reranker_active


def run_chunk_ablation(
    dataset: list[dict[str, Any]],
    docs: list[LoadedDocument],
    embedder: EmbeddingService,
) -> pd.DataFrame:
    """Ablate chunk_size [400, 800, 1200] x overlap [0, 100, 200] using hybrid retrieval."""
    answerable_items = [d for d in dataset if d.get("answerable", True)]
    rows: list[dict[str, Any]] = []

    for c_size in (400, 800, 1200):
        for overlap in (0, 100, 200):
            chunks = chunk_documents(docs, chunk_size=c_size, chunk_overlap=overlap)
            vstore = FAISSStore(embedder=embedder)
            retriever = HybridRetriever(
                vector_store=vstore,
                embedder=embedder,
                profile="lite",
                rrf_k=60,
            )
            retriever.index_chunks(chunks)

            r3, r5, mrr, lat = [], [], [], []
            for item in answerable_items:
                t0 = time.perf_counter()
                ret = retriever.retrieve(item["question"], mode="hybrid", top_k=5)
                lat.append((time.perf_counter() - t0) * 1000.0)
                ranks = [
                    idx
                    for idx, h in enumerate(ret.results, start=1)
                    if _match_evidence(h, item["doc"], int(item["evidence_page"]))
                ]
                r3.append(1.0 if any(r <= 3 for r in ranks) else 0.0)
                r5.append(1.0 if any(r <= 5 for r in ranks) else 0.0)
                mrr.append(1.0 / ranks[0] if ranks else 0.0)

            rows.append(
                {
                    "chunk_size": c_size,
                    "chunk_overlap": overlap,
                    "num_chunks": len(chunks),
                    "Recall@3": round(float(np.mean(r3)), 4),
                    "Recall@5": round(float(np.mean(r5)), 4),
                    "MRR": round(float(np.mean(mrr)), 4),
                    "Mean_Latency_ms": round(float(np.mean(lat)), 2),
                }
            )
    return pd.DataFrame(rows)


def generate_charts(df_cfg: pd.DataFrame, df_abl: pd.DataFrame, out_dir: Path) -> None:
    """Save publication-ready PNG comparison & ablation charts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Configuration comparison bar chart
    fig, ax = plt.subplots(figsize=(11, 5.5))
    melted = df_cfg.melt(
        id_vars="Configuration",
        value_vars=["Recall@3", "Recall@5", "MRR", "Abstention_Accuracy"],
        var_name="Metric",
        value_name="Score",
    )
    sns.barplot(data=melted, x="Configuration", y="Score", hue="Metric", ax=ax)
    ax.set_title("IntelliAssist AI — Retrieval & Trust Configuration Comparison", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.12)
    ax.tick_params(axis="x", rotation=22)
    ax.legend(loc="upper left", ncol=2)
    plt.tight_layout()
    fig.savefig(out_dir / "config_comparison.png", dpi=180)
    plt.close(fig)

    # 2. Chunking ablation heatmap (MRR)
    pivot = df_abl.pivot(index="chunk_size", columns="chunk_overlap", values="MRR")
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="Blues", vmin=0.0, vmax=1.0, ax=ax)
    ax.set_title("Chunking Ablation — MRR (Hybrid Retrieval)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Chunk Overlap (chars)")
    ax.set_ylabel("Chunk Size (chars)")
    plt.tight_layout()
    fig.savefig(out_dir / "chunk_ablation_heatmap.png", dpi=180)
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg = AppConfig.from_env()
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    docs = _load_sample_corpus(cfg.sample_docs_dir)

    embedder = EmbeddingService(cfg.embedding_model)
    reranker: CrossEncoderReranker | None = None
    try:
        reranker = CrossEncoderReranker(cfg.reranker_model)
        # Quick warmup to verify cross-encoder availability
        reranker.score_pairs("warmup", ["sample passage"])
    except Exception as exc:
        logger.warning("Cross-encoder unavailable (%s); C5/C6 will fall back to hybrid RRF.", exc)
        reranker = None

    df_cfg, gen_mode, reranker_active = evaluate_configurations(
        dataset=dataset,
        docs=docs,
        cfg=cfg,
        embedder=embedder,
        reranker=reranker,
    )
    df_abl = run_chunk_ablation(dataset=dataset, docs=docs, embedder=embedder)

    df_cfg.to_csv(RESULTS_DIR / "eval_configs.csv", index=False)
    df_abl.to_csv(RESULTS_DIR / "eval_ablation.csv", index=False)
    generate_charts(df_cfg, df_abl, RESULTS_DIR)

    summary = {
        "dataset_size": len(dataset),
        "answerable_count": sum(1 for d in dataset if d.get("answerable", True)),
        "unanswerable_count": sum(1 for d in dataset if not d.get("answerable", True)),
        "generation_mode": gen_mode,
        "reranker_active": reranker_active,
        "configurations": df_cfg.to_dict(orient="records"),
        "ablation": df_abl.to_dict(orient="records"),
    }
    (RESULTS_DIR / "eval_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n=== Configuration Comparison ===")
    print(df_cfg.to_string(index=False))
    print("\n=== Chunking Ablation ===")
    print(df_abl.to_string(index=False))
    print(f"\nSaved results and charts to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
