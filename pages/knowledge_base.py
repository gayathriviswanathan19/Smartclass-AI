"""Page 7: RAG Knowledge Base — Ingestion, Hybrid Search, Citations & Evaluation."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from config import DOCUMENT_CATEGORIES, settings
from database.connection import SessionLocal
from database.repository import get_system_settings, list_documents
from rag.embeddings import EmbeddingProvider
from rag.rag_pipeline import (
    delete_document,
    evaluate_rag_pipeline,
    ingest_and_index_document,
    query_rag,
)
from rag.vector_store import ChromaVectorStore
from services.ui_helpers import get_current_user, render_hero

user = get_current_user()
is_editor = user is not None and user.role in {"Admin", "Faculty"}

render_hero(
    "HYBRID RAG KNOWLEDGE SYSTEM",
    "RAG Knowledge Base & Retrieval Lab",
    "Upload college guidelines, timetables, handbooks, and reference PDFs. Powered by Dense Embeddings + BM25 + RRF + Reranking.",
)

tabs = st.tabs(
    [
        ":material/search: Search & ask documents",
        ":material/upload_file: Upload & manage documents",
        ":material/science: RAG evaluation",
    ]
)

with SessionLocal() as db:
    docs = list_documents(db)
    sys_cfg = get_system_settings(db)

# Tab 1: Search & Ask
with tabs[0]:
    col_q, col_cat = st.columns([2.2, 1])
    question = col_q.text_input(
        "Ask a question from classroom documents",
        placeholder="e.g. What is the minimum attendance requirement for exams?",
    )
    cat_filter = col_cat.selectbox("Filter category", ["All"] + list(DOCUMENT_CATEGORIES))

    with st.expander("Retrieval parameters", icon=":material/tune:"):
        p1, p2, p3 = st.columns(3)
        top_k = p1.slider("Top-K chunks", 1, 10, int(sys_cfg.get("rag_top_k", settings.rag_top_k)))
        threshold = p2.slider(
            "Relevance threshold",
            0.0,
            0.8,
            float(sys_cfg.get("rag_relevance_threshold", settings.rag_relevance_threshold)),
            0.05,
        )
        alpha = p3.slider(
            "Dense vs BM25 weight (alpha)",
            0.0,
            1.0,
            float(sys_cfg.get("rag_hybrid_alpha", settings.rag_hybrid_alpha)),
            0.05,
        )

    if st.button("Search knowledge base", type="primary", icon=":material/search:") and question.strip():
        with st.spinner("Running query rewriting, hybrid search (Dense + BM25 + RRF), and reranking..."):
            res = query_rag(
                question,
                category_filter=cat_filter,
                top_k=top_k,
                relevance_threshold=threshold,
                hybrid_alpha=alpha,
            )

        with st.container(border=True):
            c_a, c_b = st.columns([3, 1])
            c_a.subheader("Grounded answer", anchor=False)
            c_b.metric("Retrieval confidence", f"{res.confidence:.0%}", border=True)
            st.markdown(res.answer)

        if res.rewritten_queries:
            with st.expander("Query expansion & multi-query variants", icon=":material/alt_route:"):
                for rq in res.rewritten_queries:
                    st.code(rq, language=None)

        if res.citations:
            st.subheader(f"Source citations ({len(res.citations)})", anchor=False)
            for idx, cite in enumerate(res.citations, start=1):
                st.html(
                    f"""
                    <div class="sc-citation-box">
                        <strong>[{idx}] {cite.doc_name}</strong> • Category: {cite.category} •
                        Page {cite.page_number} • Section: <em>{cite.section_title}</em> •
                        Relevance: <code>{cite.relevance_score:.3f}</code><br/>
                        <span style="opacity:0.85;">{cite.snippet}</span>
                    </div>
                    """
                )

# Tab 2: Upload & Manage Documents
with tabs[1]:
    if is_editor:
        with st.container(border=True):
            st.subheader("Upload & index new document", anchor=False)
            u1, u2 = st.columns([1.8, 1])
            uploaded_file = u1.file_uploader(
                "Select PDF, DOCX, TXT, MD, or CSV",
                type=["pdf", "docx", "txt", "md", "csv"],
                key="rag_doc_uploader",
            )
            doc_category = u2.selectbox("Document category", list(DOCUMENT_CATEGORIES))

            if uploaded_file is not None and st.button("Ingest & index document", type="primary", icon=":material/cloud_upload:"):
                try:
                    with st.spinner("Extracting text, chunking, embedding, and indexing in ChromaDB..."):
                        with SessionLocal() as db:
                            res = ingest_and_index_document(
                                db,
                                file_bytes=uploaded_file.getvalue(),
                                filename=uploaded_file.name,
                                category=doc_category,
                                actor=user,
                            )
                            db.commit()
                    st.success(
                        f"Indexed **{res['filename']}** ({res['page_count']} pages, {res['chunk_count']} chunks)."
                    )
                    if res["injection_warnings"]:
                        st.warning(
                            "Prompt-injection-like patterns were detected and sanitized during ingestion.",
                            icon=":material/security:",
                        )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Ingestion failed: {exc}")
    else:
        st.info("Only Admin and Faculty roles can upload or delete documents.", icon=":material/lock:")

    st.subheader(f"Indexed documents ({len(docs)})", anchor=False)
    if docs:
        doc_rows = [
            {
                "ID": d.id,
                "Filename": d.original_filename,
                "Category": d.category,
                "Type": d.file_type.upper(),
                "Pages": d.page_count,
                "Chunks": d.chunk_count,
                "Size (KB)": round(d.file_size_bytes / 1024, 1),
                "Status": d.status,
            }
            for d in docs
        ]
        st.dataframe(doc_rows, hide_index=True, width="stretch")

        if is_editor:
            del_map = {f"#{d.id} — {d.original_filename}": d.id for d in docs}
            del_choice = st.selectbox("Select document to remove", list(del_map.keys()), key="del_doc_sel")
            if st.button("Delete selected document", icon=":material/delete:"):
                with SessionLocal() as db:
                    delete_document(db, del_map[del_choice], user)
                    db.commit()
                st.success("Document removed from SQLite and ChromaDB.")
                st.rerun()
    else:
        st.info("No documents indexed yet.")

# Tab 3: RAG Evaluation
with tabs[2]:
    st.write(
        "Evaluate retrieval precision, retrieval recall, context relevance, answer faithfulness, "
        "and answer relevance against your indexed knowledge base."
    )
    default_cases = [
        {
            "question": "What is the classroom attendance policy?",
            "expected_doc_names": [docs[0].original_filename] if docs else [],
            "expected_keywords": ["attendance", "present", "absent"],
        }
    ]
    eval_json = st.text_area(
        "Evaluation dataset (JSON array)",
        value=json.dumps(default_cases, indent=2),
        height=200,
    )
    if st.button("Run RAG evaluation", type="primary", icon=":material/play_arrow:"):
        try:
            cases = json.loads(eval_json)
            vs = ChromaVectorStore()
            emb = EmbeddingProvider()
            report = evaluate_rag_pipeline(
                cases,
                vector_store=vs,
                embedder=emb,
                top_k=5,
                relevance_threshold=0.15,
                use_llm=False,
            )
            summary = report["summary"]
            if summary:
                with st.container(horizontal=True):
                    st.metric("Precision@K", f"{summary['avg_precision_at_k']:.2f}", border=True)
                    st.metric("Recall@K", f"{summary['avg_recall_at_k']:.2f}", border=True)
                    st.metric("Context relevance", f"{summary['avg_context_relevance']:.2f}", border=True)
                    st.metric("Faithfulness", f"{summary['avg_answer_faithfulness']:.2f}", border=True)
                    st.metric("Answer relevance", f"{summary['avg_answer_relevance']:.2f}", border=True)
                st.dataframe(pd.DataFrame(report["cases"]), hide_index=True, width="stretch")
                st.download_button(
                    "Download evaluation report (JSON)",
                    data=json.dumps(report, indent=2).encode("utf-8"),
                    file_name="rag_evaluation_report.json",
                    mime="application/json",
                    icon=":material/download:",
                )
        except Exception as exc:
            st.error(f"Evaluation failed: {exc}")
