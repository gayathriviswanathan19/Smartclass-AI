"""Agent 5: Talk Preparation Agent (Outlines, technical explanations, Q&A grounded in RAG)."""

from __future__ import annotations

import re
from typing import Any

from sqlalchemy.orm import Session

from rag.rag_pipeline import query_rag
from services.gemini_service import GeminiService


def _extract_topic(query: str) -> str:
    cleaned = re.sub(
        r"^(generate|create|prepare|write|make|give me)\s+(a\s+)?(three[- ]minute|3[- ]min(ute)?)\s+(talk|speech|outline)\s*(about|on|for)?\s*",
        "",
        query.strip(),
        flags=re.IGNORECASE,
    )
    return cleaned.strip(" ?.!") or query.strip()


def run_talk_agent(db: Session, query: str) -> dict[str, Any]:
    """Generate a structured 3-minute talk outline, optionally grounded in uploaded docs."""
    topic = _extract_topic(query)
    lang = "Tamil" if "tamil" in query.lower() else "English"

    rag_res = query_rag(topic, top_k=3, relevance_threshold=0.25, use_llm=False)
    rag_ctx = ""
    citations = []
    if rag_res.has_reliable_context and rag_res.citations:
        rag_ctx = "\n".join(
            f"[{c.doc_name} p.{c.page_number}]: {c.snippet}" for c in rag_res.citations
        )
        citations = [
            {"source": c.doc_name, "page": c.page_number, "relevance": c.relevance_score}
            for c in rag_res.citations
        ]

    gemini = GeminiService()
    answer = gemini.generate_three_minute_talk(
        topic=topic,
        language=lang,
        difficulty="Intermediate",
        rag_context=rag_ctx,
        include_tamil_english_bridge=True,
        include_quiz=False,
        include_flashcards=False,
    )

    return {
        "agent": "Talk Preparation Agent",
        "answer": answer,
        "citations": citations,
        "confidence": 0.9 if gemini.is_configured else 0.5,
    }
