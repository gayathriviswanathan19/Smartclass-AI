"""Agent 3: Document Knowledge Agent (Hybrid RAG retrieval with strict citations)."""

from __future__ import annotations

from typing import Any, Optional

from sqlalchemy.orm import Session

from config import settings
from database.repository import get_system_settings
from rag.rag_pipeline import query_rag


def run_document_agent(
    db: Session,
    query: str,
    *,
    category_filter: Optional[str] = None,
    use_llm: bool = True,
) -> dict[str, Any]:
    """Search indexed PDFs/DOCX/TXT documents via Hybrid RAG and return cited answers."""
    sys_cfg = get_system_settings(db)
    top_k = int(sys_cfg.get("rag_top_k", settings.rag_top_k))
    threshold = float(
        sys_cfg.get("rag_relevance_threshold", settings.rag_relevance_threshold)
    )
    alpha = float(sys_cfg.get("rag_hybrid_alpha", settings.rag_hybrid_alpha))

    rag_res = query_rag(
        query,
        category_filter=category_filter,
        top_k=top_k,
        relevance_threshold=threshold,
        hybrid_alpha=alpha,
        use_llm=use_llm,
    )

    citations = [
        {
            "source": c.doc_name,
            "category": c.category,
            "page": c.page_number,
            "section": c.section_title,
            "relevance": c.relevance_score,
            "snippet": c.snippet,
        }
        for c in rag_res.citations
    ]
    return {
        "agent": "Document Knowledge Agent",
        "answer": rag_res.answer,
        "citations": citations,
        "confidence": rag_res.confidence,
        "has_reliable_context": rag_res.has_reliable_context,
    }
