"""Query rewriting, expansion, and multi-query generation for improved recall."""

from __future__ import annotations

import re

from config import logger, settings

_SYNONYM_EXPANSIONS = {
    "attendance": ["present", "absent", "on-duty", "od", "percentage", "leave"],
    "policy": ["rules", "guidelines", "regulation", "procedure"],
    "timetable": ["schedule", "period", "timing", "class hours"],
    "talk": ["three-minute talk", "speech", "speaker", "presentation"],
    "news": ["tamil news", "english news", "reader", "bulletin"],
    "allocation": ["rotation", "slot", "substitute", "assignment"],
    "exam": ["assessment", "test", "evaluation", "marks"],
}


def expand_and_rewrite_queries(
    query: str,
    *,
    use_llm: bool = True,
    max_queries: int = 3,
) -> list[str]:
    """Generate rewritten and expanded query variants for multi-query retrieval."""
    cleaned = re.sub(r"\s+", " ", (query or "").strip())
    if not cleaned:
        return []

    variants: list[str] = [cleaned]

    # Deterministic domain synonym expansion
    lower = cleaned.lower()
    extra_terms: list[str] = []
    for key, synonyms in _SYNONYM_EXPANSIONS.items():
        if key in lower:
            extra_terms.extend(synonyms[:3])
    if extra_terms:
        variants.append(f"{cleaned} {' '.join(extra_terms[:4])}")

    # Optional Gemini query rewriting for complex natural-language queries
    if use_llm and settings.has_gemini_key:
        try:
            from google import genai

            client = genai.Client(api_key=settings.gemini_api_key)
            prompt = (
                "Rewrite the following classroom knowledge-base question into 2 concise "
                "search queries (one keyword-focused, one semantic). Return one per line, no bullets.\n"
                f"Question: {cleaned}"
            )
            resp = client.models.generate_content(
                model=settings.gemini_chat_model,
                contents=prompt,
            )
            text = getattr(resp, "text", "") or ""
            for line in text.splitlines():
                candidate = line.strip().lstrip("-*0123456789. ")
                if candidate and candidate not in variants:
                    variants.append(candidate)
        except Exception as exc:
            logger.debug("Query rewrite fallback used (%s)", exc)

    # Deduplicate preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for q in variants:
        k = q.lower()
        if k not in seen:
            seen.add(k)
            unique.append(q)
    return unique[:max_queries]
