"""Page 9: AI News Assistant — Strictly Verified Article Summaries, Tamil/English Scripts & Pronunciation."""

from __future__ import annotations

import streamlit as st

from rag.ingestion import extract_document
from services.gemini_service import GeminiService
from services.ui_helpers import render_hero

render_hero(
    "MORNING ASSEMBLY NEWS DESK",
    "AI News Assistant",
    "Upload verified news PDFs or paste article text to generate Tamil & English summaries, reading scripts, translations, and pronunciation guides.",
)

st.info(
    "Integrity guarantee: SMARTCLASS AI processes only the verified article text you provide and never invents unverified news.",
    icon=":material/verified_user:",
)

input_mode = st.segmented_control(
    "Article source", ["Paste article text", "Upload news file (PDF / DOCX / TXT)"], default="Paste article text"
)

article_text = ""
source_name = "Pasted Article"

if input_mode == "Paste article text":
    article_text = st.text_area(
        "Verified article content*",
        height=200,
        placeholder="Paste the news article text here...",
    )
else:
    uploaded = st.file_uploader(
        "Upload news article",
        type=["pdf", "docx", "txt", "md"],
        key="news_file_up",
    )
    if uploaded is not None:
        try:
            extracted = extract_document(
                uploaded.getvalue(), uploaded.name, "News Article"
            )
            article_text = "\n\n".join(p.text for p in extracted.pages)
            source_name = uploaded.name
            st.success(f"Extracted {len(article_text)} characters from `{uploaded.name}`.")
        except Exception as exc:
            st.error(f"Extraction failed: {exc}")

c1, c2, c3 = st.columns(3)
pub_date = c1.text_input("Publication date (optional)", placeholder="e.g. 2026-12-17")
source_url = c2.text_input("Source URL / Publisher (optional)", placeholder="e.g. https://...")
task_mode = c3.selectbox(
    "Processing mode",
    [
        ("full_prep", "Full News Reading Kit (EN + TA)"),
        ("translate", "Translate + Pronunciation Guide"),
    ],
    format_func=lambda x: x[1],
)
target_lang = "Both (English & Tamil)"
if task_mode[0] == "translate":
    target_lang = st.selectbox("Translate to", ["Tamil", "English"])

if st.button("Generate news preparation kit", type="primary", icon=":material/newspaper:"):
    if not article_text.strip():
        st.error("Please provide or upload article content first.")
    else:
        gemini = GeminiService()
        with st.spinner("Preparing bilingual news summaries and scripts..."):
            result = gemini.analyze_news_article(
                article_text=article_text,
                source_name=source_name,
                publication_date=pub_date.strip(),
                source_url=source_url.strip(),
                task_mode=task_mode[0],
                target_language=target_lang,
            )
        st.session_state["last_news_output"] = result

if "last_news_output" in st.session_state:
    with st.container(border=True):
        st.markdown(st.session_state["last_news_output"])
    st.download_button(
        "Download news scripts (.md)",
        data=st.session_state["last_news_output"].encode("utf-8"),
        file_name="smartclass_news_script.md",
        mime="text/markdown",
        icon=":material/download:",
    )
