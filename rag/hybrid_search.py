"""Hybrid search combining Dense Semantic Retrieval + BM25 via Reciprocal Rank Fusion."""

from __future__ import annotations

import re
from typing import Any, Optional

from rank_bm25 import BM25Okapi

from rag.embeddings import EmbeddingProvider
from rag.vector_store import ChromaVectorStore


def _tokenize(text: str) -> list[str]:
    """Tokenize English and Tamil text cleanly for BM25."""
    return re.findall(r"[a-zA-Z0-9\u0B80-\u0BFF]+", (text or "").lower())


def hybrid_retrieve(
    queries: list[str],
    *,
    vector_store: ChromaVectorStore,
    embedder: EmbeddingProvider,
    top_k: int = 12,
    alpha: float = 0.65,
    where: Optional[dict[str, Any]] = None,
    rrf_k: int = 60,
) -> list[dict[str, Any]]:
    """Run multi-query dense + BM25 retrieval and merge with Reciprocal Rank Fusion (RRF)."""
    corpus_items = vector_store.get_all_documents(where=where)
    if not corpus_items:
        return []

    # Prepare BM25 index over filtered corpus
    tokenized_corpus = [_tokenize(item["text"]) for item in corpus_items]
    bm25 = BM25Okapi(tokenized_corpus) if any(tokenized_corpus) else None

    fused: dict[str, dict[str, Any]] = {}

    for item in corpus_items:
        fused[item["chunk_id"]] = {
            "chunk_id": item["chunk_id"],
            "text": item["text"],
            "metadata": item["metadata"],
            "dense_score": 0.0,
            "bm25_score": 0.0,
            "rrf_score": 0.0,
        }

    # Accumulate RRF across each query variant
    for query in queries:
        # 1. Dense semantic search
        q_vec = embedder.embed_query(query)
        dense_hits = vector_store.query(
            query_embedding=q_vec,
            top_k=max(top_k * 2, 15),
            where=where,
        )
        for rank, hit in enumerate(dense_hits, start=1):
            cid = hit["chunk_id"]
            if cid in fused:
                fused[cid]["dense_score"] = max(
                    fused[cid]["dense_score"], hit["dense_score"]
                )
                fused[cid]["rrf_score"] += alpha * (1.0 / (rrf_k + rank))

        # 2. BM25 keyword search
        if bm25 is not None:
            q_tokens = _tokenize(query)
            if q_tokens:
                scores = bm25.get_scores(q_tokens)
                max_bm25 = float(max(scores)) if len(scores) > 0 else 0.0
                ranked_indices = sorted(
                    range(len(scores)), key=lambda i: scores[i], reverse=True
                )
                for rank, idx in enumerate(ranked_indices[: max(top_k * 2, 15)], start=1):
                    raw_score = float(scores[idx])
                    if raw_score <= 0:
                        continue
                    cid = corpus_items[idx]["chunk_id"]
                    norm_bm25 = raw_score / max_bm25 if max_bm25 > 0 else 0.0
                    fused[cid]["bm25_score"] = max(fused[cid]["bm25_score"], norm_bm25)
                    fused[cid]["rrf_score"] += (1.0 - alpha) * (1.0 / (rrf_k + rank))

    ranked = [
        item
        for item in fused.values()
        if item["rrf_score"] > 0 or item["dense_score"] > 0
    ]
    ranked.sort(
        key=lambda x: (x["rrf_score"], x["dense_score"], x["bm25_score"]),
        reverse=True,
    )
    return ranked[:top_k]
