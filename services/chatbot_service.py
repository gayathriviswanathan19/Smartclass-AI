"""Conversational chatbot service with memory, citations, streaming, and export."""

from __future__ import annotations

import json
import time
from typing import Any, Generator, Optional

from sqlalchemy.orm import Session

from agents.orchestrator import ClassroomOrchestrator
from database.models import User
from database.repository import (
    add_chat_message,
    create_conversation,
    get_conversation_messages,
)


def resolve_follow_up_query(
    db: Session, conversation_id: int, current_query: str
) -> str:
    """Attach recent conversational context when the user asks a short follow-up question."""
    msgs = get_conversation_messages(db, conversation_id)
    if not msgs:
        return current_query
    q_lower = current_query.strip().lower()
    pronoun_followup = any(
        w in q_lower.split()
        for w in ("he", "she", "they", "their", "him", "her", "it", "that", "this")
    )
    if len(current_query.split()) <= 8 or pronoun_followup:
        recent = msgs[-4:]
        context_lines = [f"{m.role}: {m.content[:240]}" for m in recent]
        return f"{current_query}\n\n[Recent conversation context:\n" + "\n".join(context_lines) + "]"
    return current_query


def process_chat_turn(
    db: Session,
    *,
    user: User,
    conversation_id: Optional[int],
    user_message: str,
) -> dict[str, Any]:
    """Persist user message, invoke LangGraph orchestrator, and store assistant reply."""
    if conversation_id is None:
        conv = create_conversation(db, user.id)
        conversation_id = conv.id

    add_chat_message(db, conversation_id=conversation_id, role="user", content=user_message)

    enriched_query = resolve_follow_up_query(db, conversation_id, user_message)
    orchestrator = ClassroomOrchestrator(db, user)
    result = orchestrator.run(enriched_query)

    answer = result.get("answer", "I could not generate an answer.")
    agent_used = result.get("agent_used", "Orchestrator")
    citations = result.get("citations", [])
    confidence = result.get("confidence", 0.0)
    pending_action = result.get("pending_action")

    assistant_msg = add_chat_message(
        db,
        conversation_id=conversation_id,
        role="assistant",
        content=answer,
        agent_used=agent_used,
        citations_json=json.dumps(citations, ensure_ascii=False),
        confidence=confidence,
    )

    return {
        "conversation_id": conversation_id,
        "message_id": assistant_msg.id,
        "agent_used": agent_used,
        "answer": answer,
        "citations": citations,
        "confidence": confidence,
        "pending_action": pending_action,
    }


def stream_text_tokens(text: str, delay_s: float = 0.008) -> Generator[str, None, None]:
    """Yield word-by-word chunks for smooth st.write_stream rendering."""
    words = text.split(" ")
    for idx, word in enumerate(words):
        yield word + (" " if idx < len(words) - 1 else "")
        if delay_s > 0:
            time.sleep(delay_s)


def export_conversation_markdown(db: Session, conversation_id: int) -> str:
    """Export a conversation history as clean Markdown."""
    msgs = get_conversation_messages(db, conversation_id)
    lines = ["# SMARTCLASS AI Conversation Export", ""]
    for m in msgs:
        speaker = "User" if m.role == "user" else f"Assistant ({m.agent_used or 'AI'})"
        lines.append(f"### {speaker}")
        lines.append(m.content)
        if m.citations_json:
            try:
                cites = json.loads(m.citations_json)
                if cites:
                    cite_str = ", ".join(
                        f"{c.get('source', 'Doc')} (p.{c.get('page', '-')})"
                        for c in cites
                    )
                    lines.append(f"*Sources: {cite_str}*")
            except Exception:
                pass
        lines.append("")
    return "\n".join(lines)
