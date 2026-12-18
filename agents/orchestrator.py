"""LangGraph Agentic Orchestrator routing queries across SQL, RAG, Analytics, and Talk agents."""

from __future__ import annotations

import re
from typing import Any, Optional, TypedDict

from langgraph.graph import END, START, StateGraph
from sqlalchemy.orm import Session

from agents.allocation_agent import run_allocation_agent
from agents.analytics_agent import run_analytics_agent
from agents.document_agent import run_document_agent
from agents.student_agent import run_student_agent
from agents.talk_agent import run_talk_agent
from core.validation import detect_prompt_injection, sanitize_untrusted_text
from database.models import User
from services.gemini_service import GeminiService


class OrchestratorState(TypedDict, total=False):
    query: str
    history_context: str
    route: str
    requires_confirmation: bool
    pending_action: Optional[dict[str, Any]]
    agent_used: str
    answer: str
    citations: list[dict[str, Any]]
    confidence: float


def _classify_route(query: str) -> tuple[str, bool, Optional[dict[str, Any]]]:
    """Deterministically route user queries to the right specialist or hybrid pipeline."""
    q = query.lower()

    # Check if user is requesting a database-changing action via chat
    mutation_patterns = [
        (r"\b(add|create|register)\s+(a\s+)?student\b", "create_student", "Student Management"),
        (r"\b(deactivate|remove|delete)\s+student\b", "deactivate_student", "Student Management"),
        (r"\b(mark|update|correct)\s+attendance\b", "update_attendance", "Attendance"),
        (r"\b(run|generate|confirm|create)\s+(tomorrow'?s|today'?s|daily)?\s*allocation\b", "confirm_allocation", "Allocation Center"),
    ]
    for pat, action_name, target_page in mutation_patterns:
        if re.search(pat, q):
            return (
                "confirmation_required",
                True,
                {
                    "action": action_name,
                    "target_page": target_page,
                    "requested_query": query,
                },
            )

    is_talk = any(
        kw in q
        for kw in (
            "three-minute talk",
            "3-minute talk",
            "3 minute talk",
            "speech outline",
            "generate a talk",
            "prepare a talk",
            "practice questions for",
        )
    )
    if is_talk:
        return ("talk", False, None)

    has_doc_signal = any(
        kw in q
        for kw in (
            "policy",
            "guideline",
            "handbook",
            "timetable",
            "pdf",
            "document",
            "summarize",
            "summary",
            "uploaded",
            "syllabus",
            "rule",
            "announcement",
        )
    )
    has_alloc_signal = any(
        kw in q
        for kw in (
            "allocation",
            "allocated",
            "assigned",
            "tamil news",
            "english news",
            "talk speaker",
            "speakers",
            "rotation",
            "next eligible",
            "substitute",
            "tomorrow",
        )
    )
    has_student_signal = any(
        kw in q
        for kw in (
            "student",
            "participated",
            "participation",
            "register number",
            "how many times",
            "profile",
        )
    )
    has_analytics_signal = any(
        kw in q
        for kw in (
            "compare",
            "trend",
            "analytics",
            "fairness",
            "distribution",
            "frequently skipped",
            "attendance rate",
            "unusual",
            "report",
        )
    )

    if has_doc_signal and (has_alloc_signal or has_student_signal or has_analytics_signal):
        return ("hybrid_sql_rag", False, None)
    if has_doc_signal:
        return ("document", False, None)
    if has_analytics_signal:
        return ("analytics", False, None)
    if has_alloc_signal:
        return ("allocation", False, None)
    if has_student_signal:
        return ("student", False, None)

    # Default to RAG Document Knowledge first; fallback note if empty
    return ("document", False, None)


class ClassroomOrchestrator:
    """LangGraph-powered multi-agent orchestrator with RBAC and confirmation gates."""

    def __init__(self, db: Session, actor: Optional[User]) -> None:
        self.db = db
        self.actor = actor
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(OrchestratorState)

        def router_node(state: OrchestratorState) -> OrchestratorState:
            clean_q = sanitize_untrusted_text(state["query"])
            hits = detect_prompt_injection(state["query"])
            if hits:
                return {
                    "route": "blocked",
                    "agent_used": "Security Guard",
                    "answer": (
                        "Your message triggered a prompt-safety rule (attempted instruction override or secret extraction). "
                        "Please rephrase as a normal classroom query."
                    ),
                    "citations": [],
                    "confidence": 1.0,
                }
            route, req_conf, pending = _classify_route(clean_q)
            return {
                "query": clean_q,
                "route": route,
                "requires_confirmation": req_conf,
                "pending_action": pending,
            }

        def confirmation_node(state: OrchestratorState) -> OrchestratorState:
            pending = state.get("pending_action") or {}
            role = self.actor.role if self.actor else "Guest"
            if role not in {"Admin", "Faculty"}:
                return {
                    "agent_used": "RBAC Guard",
                    "answer": (
                        f"Action denied: Your current role (`{role}`) is not permitted to perform database changes. "
                        "Only **Admin** or **Faculty** accounts can modify records."
                    ),
                    "citations": [],
                    "confidence": 1.0,
                }
            return {
                "agent_used": "Confirmation Gate",
                "answer": (
                    f"⚠️ **Administrator Confirmation Required**\n\n"
                    f"Database-changing actions (`{pending.get('action', 'mutation')}`) cannot execute automatically from chat.\n"
                    f"Please confirm below or open **{pending.get('target_page', 'Admin Settings')}** to review and execute safely."
                ),
                "citations": [],
                "confidence": 1.0,
            }

        def student_node(state: OrchestratorState) -> OrchestratorState:
            res = run_student_agent(self.db, state["query"], self.actor)
            return {
                "agent_used": res["agent"],
                "answer": res["answer"],
                "citations": res["citations"],
                "confidence": res["confidence"],
            }

        def allocation_node(state: OrchestratorState) -> OrchestratorState:
            res = run_allocation_agent(self.db, state["query"], self.actor)
            return {
                "agent_used": res["agent"],
                "answer": res["answer"],
                "citations": res["citations"],
                "confidence": res["confidence"],
            }

        def document_node(state: OrchestratorState) -> OrchestratorState:
            res = run_document_agent(self.db, state["query"])
            return {
                "agent_used": res["agent"],
                "answer": res["answer"],
                "citations": res["citations"],
                "confidence": res["confidence"],
            }

        def analytics_node(state: OrchestratorState) -> OrchestratorState:
            res = run_analytics_agent(self.db, state["query"], self.actor)
            return {
                "agent_used": res["agent"],
                "answer": res["answer"],
                "citations": res["citations"],
                "confidence": res["confidence"],
            }

        def talk_node(state: OrchestratorState) -> OrchestratorState:
            res = run_talk_agent(self.db, state["query"])
            return {
                "agent_used": res["agent"],
                "answer": res["answer"],
                "citations": res["citations"],
                "confidence": res["confidence"],
            }

        def hybrid_node(state: OrchestratorState) -> OrchestratorState:
            doc_res = run_document_agent(self.db, state["query"], use_llm=False)
            alloc_res = run_allocation_agent(self.db, state["query"], self.actor)
            combined_ctx = f"{alloc_res['answer']}\n\n---\n\n{doc_res['answer']}"
            gemini = GeminiService()
            if gemini.is_configured:
                prompt = (
                    "Synthesize a clear, unified classroom answer using ONLY the verified SQL facts "
                    "and retrieved document context below. Keep exact dates, names, and document citations.\n\n"
                    f"QUESTION: {state['query']}\n\n"
                    f"CONTEXT:\n{combined_ctx}"
                )
                final_answer = gemini.generate_text(prompt, temperature=0.2)
            else:
                final_answer = combined_ctx
            return {
                "agent_used": "Hybrid SQL + RAG Orchestrator",
                "answer": final_answer,
                "citations": alloc_res["citations"] + doc_res["citations"],
                "confidence": round(
                    max(alloc_res["confidence"], doc_res["confidence"]), 3
                ),
            }

        builder.add_node("router", router_node)
        builder.add_node("confirmation_required", confirmation_node)
        builder.add_node("student", student_node)
        builder.add_node("allocation", allocation_node)
        builder.add_node("document", document_node)
        builder.add_node("analytics", analytics_node)
        builder.add_node("talk", talk_node)
        builder.add_node("hybrid_sql_rag", hybrid_node)

        builder.add_edge(START, "router")

        def pick_branch(state: OrchestratorState) -> str:
            r = state.get("route", "document")
            if r == "blocked":
                return END
            return r

        builder.add_conditional_edges(
            "router",
            pick_branch,
            {
                "confirmation_required": "confirmation_required",
                "student": "student",
                "allocation": "allocation",
                "document": "document",
                "analytics": "analytics",
                "talk": "talk",
                "hybrid_sql_rag": "hybrid_sql_rag",
                END: END,
            },
        )
        for node_name in (
            "confirmation_required",
            "student",
            "allocation",
            "document",
            "analytics",
            "talk",
            "hybrid_sql_rag",
        ):
            builder.add_edge(node_name, END)

        return builder.compile()

    def run(self, query: str, history_context: str = "") -> OrchestratorState:
        """Execute the LangGraph workflow for a user query."""
        return self.graph.invoke(
            {"query": query, "history_context": history_context}
        )
