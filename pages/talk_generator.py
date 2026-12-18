"""Page 8: AI Three-Minute Talk Generator — Bilingual Speech, Q&A, Quiz & Flashcards."""

from __future__ import annotations

import streamlit as st

from rag.rag_pipeline import query_rag
from services.gemini_service import GeminiService
from services.ui_helpers import render_hero

render_hero(
    "SPEECH PREPARATION STUDIO",
    "AI Three-Minute Talk Generator",
    "Generate structured 3-minute talks in English or Tamil with real-world examples, Q&A, simplified glossary, quizzes, and flashcards.",
)

with st.form("talk_gen_form"):
    topic = st.text_input(
        "Talk topic*",
        placeholder="e.g. Retrieval-Augmented Generation, Edge AI, Quantum Computing, Clean Energy",
    )
    c1, c2, c3 = st.columns(3)
    language = c1.selectbox("Language", ["English", "Tamil", "Bilingual (Tamil + English)"])
    difficulty = c2.selectbox("Difficulty level", ["Beginner", "Intermediate", "Advanced"], index=1)
    use_rag = c3.checkbox("Ground with uploaded RAG docs", value=True)

    o1, o2, o3 = st.columns(3)
    inc_bridge = o1.checkbox("Tamil-English simplified glossary", value=True)
    inc_quiz = o2.checkbox("Include practice quiz", value=True)
    inc_cards = o3.checkbox("Include study flashcards", value=True)

    submitted = st.form_submit_button(
        "Generate 3-minute talk kit", type="primary", icon=":material/auto_awesome:"
    )

if submitted:
    if not topic.strip():
        st.error("Please enter a topic.")
    else:
        rag_ctx = ""
        citations = []
        if use_rag:
            rag_res = query_rag(topic, top_k=3, relevance_threshold=0.22, use_llm=False)
            if rag_res.has_reliable_context and rag_res.citations:
                citations = rag_res.citations
                rag_ctx = "\n\n".join(
                    f"[{c.doc_name} p.{c.page_number}]: {c.snippet}" for c in citations
                )

        gemini = GeminiService()
        with st.spinner("Crafting your 3-minute talk kit with Gemini..."):
            output = gemini.generate_three_minute_talk(
                topic=topic,
                language=language,
                difficulty=difficulty,
                rag_context=rag_ctx,
                include_tamil_english_bridge=inc_bridge,
                include_quiz=inc_quiz,
                include_flashcards=inc_cards,
            )

        st.session_state["last_talk_output"] = output
        st.session_state["last_talk_topic"] = topic
        st.session_state["last_talk_citations"] = citations

if "last_talk_output" in st.session_state:
    with st.container(border=True):
        st.markdown(st.session_state["last_talk_output"])

    if st.session_state.get("last_talk_citations"):
        with st.expander("Grounding document references used", icon=":material/menu_book:"):
            for c in st.session_state["last_talk_citations"]:
                st.markdown(f"- **{c.doc_name}** (p.{c.page_number}) — _{c.section_title}_")

    st.download_button(
        "Download talk kit & speech notes (.md)",
        data=st.session_state["last_talk_output"].encode("utf-8"),
        file_name=f"three_min_talk_{st.session_state.get('last_talk_topic', 'speech').replace(' ', '_')}.md",
        mime="text/markdown",
        icon=":material/download:",
    )
