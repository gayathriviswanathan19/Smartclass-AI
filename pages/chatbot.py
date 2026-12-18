"""Page 6: AI Classroom Assistant — LangGraph Multi-Agent Conversational Chatbot."""

from __future__ import annotations

import json

import streamlit as st

from database.connection import SessionLocal
from database.repository import (
    create_conversation,
    get_conversation_messages,
    list_conversations,
    save_message_feedback,
)
from services.chatbot_service import (
    export_conversation_markdown,
    process_chat_turn,
    stream_text_tokens,
)
from services.ui_helpers import get_current_user, render_hero

user = get_current_user()

render_hero(
    "AGENTIC AI ASSISTANT",
    "AI Classroom Assistant",
    "LangGraph-orchestrated assistant combining exact SQLite classroom queries with Hybrid RAG document intelligence.",
)

with SessionLocal() as db:
    convs = list_conversations(db, user.id)
    if not convs:
        new_c = create_conversation(db, user.id)
        db.commit()
        convs = [new_c]

st.session_state.setdefault("active_conv_id", convs[0].id)
if st.session_state.active_conv_id not in {c.id for c in convs}:
    st.session_state.active_conv_id = convs[0].id

# Session Controls Bar
ctrl1, ctrl2, ctrl3 = st.columns([2, 1, 1])
conv_map = {f"{c.title} (#{c.id})": c.id for c in convs}
selected_conv_label = ctrl1.selectbox(
    "Conversation session",
    list(conv_map.keys()),
    index=list(conv_map.values()).index(st.session_state.active_conv_id),
    label_visibility="collapsed",
)
st.session_state.active_conv_id = conv_map[selected_conv_label]

if ctrl2.button("New chat", icon=":material/add_comment:", width="stretch"):
    with SessionLocal() as db:
        created = create_conversation(db, user.id)
        db.commit()
        st.session_state.active_conv_id = created.id
    st.rerun()

with SessionLocal() as db:
    export_md = export_conversation_markdown(db, st.session_state.active_conv_id)
    history_msgs = get_conversation_messages(db, st.session_state.active_conv_id)

ctrl3.download_button(
    "Export chat",
    data=export_md.encode("utf-8"),
    file_name=f"smartclass_chat_{st.session_state.active_conv_id}.md",
    mime="text/markdown",
    icon=":material/download:",
    width="stretch",
)

# Display existing conversation messages
for msg in history_msgs:
    avatar = ":material/person:" if msg.role == "user" else ":material/smart_toy:"
    with st.chat_message(msg.role, avatar=avatar):
        if msg.role == "assistant" and msg.agent_used:
            conf_str = f" | Confidence: {msg.confidence:.0%}" if msg.confidence is not None else ""
            st.caption(f"Routed to **{msg.agent_used}**{conf_str}")
        st.markdown(msg.content)

        if msg.role == "assistant" and msg.citations_json:
            try:
                cites = json.loads(msg.citations_json)
            except Exception:
                cites = []
            if cites:
                with st.expander("Sources & citations", icon=":material/menu_book:"):
                    for c in cites:
                        rel = f" | Relevance: {c['relevance']:.2f}" if "relevance" in c else ""
                        st.markdown(
                            f"- **{c.get('source', 'Source')}** (Page: `{c.get('page', '-')}`{rel})"
                        )
                        if c.get("snippet"):
                            st.caption(c["snippet"])

        if msg.role == "assistant":
            f1, f2, _ = st.columns([0.12, 0.12, 0.76])
            if f1.button("👍", key=f"fb_up_{msg.id}", help="Helpful response"):
                with SessionLocal() as db:
                    save_message_feedback(db, msg.id, user.id, 1)
                    db.commit()
                st.toast("Feedback saved!", icon=":material/thumb_up:")
            if f2.button("👎", key=f"fb_dn_{msg.id}", help="Needs improvement"):
                with SessionLocal() as db:
                    save_message_feedback(db, msg.id, user.id, -1)
                    db.commit()
                st.toast("Feedback recorded.", icon=":material/thumb_down:")

# Suggested prompts only when conversation is empty
SUGGESTIONS = {
    ":material/newspaper: Tomorrow's Tamil news": "Who is assigned Tamil news tomorrow?",
    ":material/record_voice_over: Tomorrow's talk speakers": "Who are tomorrow's talk speakers?",
    ":material/history: Last month's history": "Show last month's allocation history.",
    ":material/policy: Attendance policy": "Explain the classroom attendance policy.",
    ":material/auto_awesome: AI 3-min talk": "Generate a three-minute talk about Artificial Intelligence.",
    ":material/compare: Compare participation": "Compare participation across students.",
    ":material/next_plan: Next eligible in talk": "What is the next eligible student in the talk rotation?",
}

queued_prompt = None
if not history_msgs:
    selected_pill = st.pills(
        "Try asking:",
        list(SUGGESTIONS.keys()),
        label_visibility="collapsed",
    )
    if selected_pill:
        queued_prompt = SUGGESTIONS[selected_pill]

user_input = st.chat_input(
    "Ask about students, allocations, attendance policies, or 3-minute talks...",
    submit_mode="disable",
)

final_prompt = queued_prompt or user_input
if final_prompt:
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(final_prompt)

    with st.chat_message("assistant", avatar=":material/smart_toy:"):
        with st.spinner("Orchestrating specialized agents..."):
            with SessionLocal() as db:
                result = process_chat_turn(
                    db,
                    user=user,
                    conversation_id=st.session_state.active_conv_id,
                    user_message=final_prompt,
                )
                db.commit()

        conf = result.get("confidence")
        conf_str = f" | Confidence: {conf:.0%}" if conf is not None else ""
        st.caption(f"Routed to **{result['agent_used']}**{conf_str}")
        st.write_stream(stream_text_tokens(result["answer"], delay_s=0.005))

        if result.get("citations"):
            with st.expander("Sources & citations", icon=":material/menu_book:"):
                for c in result["citations"]:
                    st.markdown(
                        f"- **{c.get('source', 'Source')}** (Page: `{c.get('page', '-')}`)"
                    )

        if result.get("pending_action"):
            st.warning(
                f"Confirmation required: Please navigate to **{result['pending_action'].get('target_page')}** to confirm this action.",
                icon=":material/admin_panel_settings:",
            )
    st.rerun()
