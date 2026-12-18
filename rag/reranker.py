"""Cross-signal reranker and relevance-threshold filtering for retrieved chunks."""

from __future__ import annotations

import re
from typing import Any


def _keywords(text: str) -> set[str]:
    tokens = re.findall(r"[a-zA-Z0-9\u0B80-\u0BFF]{2,}", (text or "").lower())
    stop = {
        "the",
        "is",
        "are",
        "was",
        "were",
        "and",
        "or",
        "for",
        "with",
        "that",
        "this",
        "from",
        "what",
        "when",
        "where",
        "which",
        "how",
        "who",
        "about",
        "into",
        "your",
    }
    return {t for t in tokens if t not in stop}


def rerank_results(
    query: str,
    candidates: list[dict[str, Any]],
    *,
    top_k: int = 5,
    relevance_threshold: float = 0.20,
) -> list[dict[str, Any]]:
    """Rerank hybrid search candidates using RRF, dense, BM25, and lexical overlap signals."""
    if not candidates:
        return []

    q_terms = _keywords(query)
    max_rrf = max((c.get("rrf_score", 0.0) for c in candidates), default=1.0) or 1.0

    reranked: list[dict[str, Any]] = []
    for cand in candidates:
        text = cand.get("text", "")
        meta = cand.get("metadata") or {}
        section = str(meta.get("section_title", ""))
        doc_name = str(meta.get("doc_name", ""))

        chunk_terms = _keywords(f"{section} {doc_name} {text}")
        overlap = (len(q_terms & chunk_terms) / len(q_terms)) if q_terms else 0.0

        norm_rrf = cand.get("rrf_score", 0.0) / max_rrf
        dense = cand.get("dense_score", 0.0)
        bm25 = cand.get("bm25_score", 0.0)

        # Combined relevance score in [0, 1]
        combined = round(
            0.35 * norm_rrf + 0.30 * dense + 0.20 * bm25 + 0.15 * overlap,
            4,
        )
        enriched = dict(cand)
        enriched["overlap_score"] = round(overlap, 4)
        enriched["relevance_score"] = combined
        if combined >= relevance_threshold or overlap >= 0.35:
            reranked.append(enriched)

    reranked.sort(key=lambda x: x["relevance_score"], reverse=True)
    return reranked[:top_k]
