"""Hybrid RAG Quality, Citation, Refusal, and Evaluation Tests."""

from __future__ import annotations

from rag.embeddings import EmbeddingProvider
from rag.rag_pipeline import evaluate_rag_pipeline, ingest_and_index_document, query_rag
from rag.vector_store import ChromaVectorStore


def test_rag_ingestion_hybrid_retrieval_citations_and_eval(db_session, admin_user):
    vs = ChromaVectorStore(
        collection_name="test_smartclass_rag",
        ephemeral=True,
    )
    emb = EmbeddingProvider(force_offline=True)

    policy_text = (
        "SMARTCLASS ATTENDANCE POLICY\n"
        "1. Minimum Attendance Requirement: Every student must maintain at least 75 percent attendance "
        "in each semester to appear for university examinations.\n"
        "2. On-Duty Policy: Students participating in approved hackathons, NSS camps, or inter-college "
        "symposiums must submit an On-Duty form signed by the faculty advisor within 3 working days.\n"
        "3. Morning Assembly Policy: Absent and On-Duty students are automatically skipped from daily "
        "news reading and three-minute talk allocations on that date.\n"
    ).encode("utf-8")

    timetable_text = (
        "CLASS TIMETABLE\n"
        "Monday 09:00 AM - Data Structures and Algorithms (Room 304)\n"
        "Tuesday 10:00 AM - Operating Systems Lab (Lab 2)\n"
        "Wednesday 11:00 AM - Artificial Intelligence Lecture\n"
    ).encode("utf-8")

    ingest_res_1 = ingest_and_index_document(
        db_session,
        file_bytes=policy_text,
        filename="attendance_policy.txt",
        category="Attendance Policy",
        actor=admin_user,
        vector_store=vs,
        embedder=emb,
        chunk_size=300,
        chunk_overlap=50,
    )
    ingest_res_2 = ingest_and_index_document(
        db_session,
        file_bytes=timetable_text,
        filename="class_timetable.txt",
        category="Class Timetable",
        actor=admin_user,
        vector_store=vs,
        embedder=emb,
        chunk_size=300,
        chunk_overlap=50,
    )

    assert ingest_res_1["chunk_count"] >= 1
    assert ingest_res_2["chunk_count"] >= 1

    # Query relevant policy question
    res = query_rag(
        "What is the minimum attendance requirement for university examinations?",
        vector_store=vs,
        embedder=emb,
        top_k=3,
        relevance_threshold=0.10,
        use_llm=False,
    )
    assert res.has_reliable_context is True
    assert len(res.citations) >= 1
    assert any(c.doc_name == "attendance_policy.txt" for c in res.citations)
    assert "75" in res.answer

    # Query completely unrelated topic with high threshold -> reliable refusal
    no_ans = query_rag(
        "What is the recipe for chocolate lava cake?",
        vector_store=vs,
        embedder=emb,
        top_k=3,
        relevance_threshold=0.65,
        use_llm=False,
    )
    assert no_ans.has_reliable_context is False
    assert "No reliable context" in no_ans.answer

    # Evaluation metrics
    eval_report = evaluate_rag_pipeline(
        [
            {
                "question": "What is the minimum attendance requirement and On-Duty rule?",
                "expected_doc_names": ["attendance_policy.txt"],
                "expected_keywords": ["75", "attendance", "on-duty"],
            },
            {
                "question": "When is the Data Structures and Algorithms class?",
                "expected_doc_names": ["class_timetable.txt"],
                "expected_keywords": ["monday", "data structures"],
            },
        ],
        vector_store=vs,
        embedder=emb,
        top_k=3,
        relevance_threshold=0.10,
        use_llm=False,
    )
    assert eval_report["summary"]["avg_recall_at_k"] >= 0.5
    assert eval_report["summary"]["avg_context_relevance"] > 0.5
