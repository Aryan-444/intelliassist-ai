"""Pre-download Hugging Face models (`all-MiniLM-L6-v2` and DistilBERT SST-2) for faster startup."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis import SentimentAnalyzer
from src.config import AppConfig
from src.embeddings import CrossEncoderReranker, EmbeddingService


def main() -> None:
    parser = argparse.ArgumentParser(description="Preload Hugging Face models for IntelliAssist AI.")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Also preload full-profile cross-encoder reranker.",
    )
    args = parser.parse_args()

    cfg = AppConfig.from_env()
    print(f"Preloading embedding model: {cfg.embedding_model}")
    emb = EmbeddingService(cfg.embedding_model)
    emb.embed_query("warmup query")

    print(f"Preloading sentiment model: {cfg.sentiment_model}")
    sent = SentimentAnalyzer(cfg.sentiment_model)
    sent.analyze("IntelliAssist AI works great.")

    if args.full or cfg.profile == "full":
        print(f"Preloading reranker model: {cfg.reranker_model}")
        rerank = CrossEncoderReranker(cfg.reranker_model)
        rerank.score_pairs("warmup", ["sample passage"])

    print("Model preload complete.")


if __name__ == "__main__":
    main()
