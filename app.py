"""SMARTCLASS AI - Main Streamlit Application Router & Auth Gate."""

from __future__ import annotations

import streamlit as st

from config import settings
from database.connection import SessionLocal, init_db
from database.repository import authenticate_user
from services.ui_helpers import get_current_user, load_custom_css

st.set_page_config(
    page_title="SMARTCLASS AI",
    page_icon=":material/school:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize database schema & default admin account (never seeds fake students)
init_db()
load_custom_css()

# Initialize session defaults
st.session_state.setdefault("auth_user_id", None)
st.session_state.setdefault("auth_username", None)
st.session_state.setdefault("auth_role", None)


def render_login_screen() -> None:
    """Render clean Navy & White authentication screen."""
    left, center, right = st.columns([1, 1.4, 1])
    with center:
        st.html(
            """
            <div class="sc-hero" style="text-align:center; margin-top: 2rem;">
                <div class="sc-hero-eyebrow">INTELLIGENT CLASSROOM AUTOMATION</div>
                <div class="sc-hero-title">SMARTCLASS AI</div>
                <p class="sc-hero-subtitle">
                    Student Engagement, Fair Allocation Engine, Hybrid RAG & Agentic Assistant
                </p>
            </div>
            """
        )
        with st.container(border=True):
            st.subheader("Sign in to your workspace", anchor=False)
            with st.form("login_form"):
                username = st.text_input("Username", placeholder="Enter username")
                password = st.text_input(
                    "Password", type="password", placeholder="Enter password"
                )
                submitted = st.form_submit_button(
                    "Sign in", type="primary", icon=":material/login:", width="stretch"
                )

            if submitted:
                with SessionLocal() as db:
                    user = authenticate_user(db, username, password)
                    db.commit()
                if user:
                    st.session_state.auth_user_id = user.id
                    st.session_state.auth_username = user.username
                    st.session_state.auth_role = user.role
                    st.toast(f"Welcome back, {user.full_name}!", icon=":material/check_circle:")
                    st.rerun()
                else:
                    st.error("Invalid username or password, or account is inactive.")

            st.caption(
                f"Initial Admin setup username: `{settings.default_admin_username}` "
                "(configured via `.env`). Change default password in Admin Settings after login."
            )


current_user = get_current_user()
if current_user is None:
    render_login_screen()
    st.stop()

# Sidebar Brand & User Status
with st.sidebar:
    st.html(
        """
        <div class="sc-sidebar-brand">
            <h2>SMARTCLASS AI</h2>
            <p>Classroom Intelligence Platform</p>
        </div>
        """
    )
    st.caption(
        f"Signed in as **{current_user.full_name}** (`{current_user.role}`)"
    )
    if not settings.has_gemini_key:
        st.warning("Gemini API key not set in `.env` (offline mode active).", icon=":material/key_off:")

# Role-based navigation menu (backend RBAC is also enforced inside every repository/core call)
nav_sections = {
    "Overview": [
        st.Page("pages/dashboard.py", title="Dashboard", icon=":material/dashboard:"),
        st.Page("pages/analytics.py", title="Analytics & insights", icon=":material/insights:"),
    ],
    "Classroom Operations": [
        st.Page("pages/students.py", title="Student management", icon=":material/groups:"),
        st.Page("pages/attendance.py", title="Attendance", icon=":material/fact_check:"),
        st.Page("pages/allocation.py", title="Allocation center", icon=":material/shuffle:"),
        st.Page("pages/history.py", title="Allocation history", icon=":material/history:"),
    ],
    "AI & Knowledge": [
        st.Page("pages/chatbot.py", title="AI classroom assistant", icon=":material/smart_toy:"),
        st.Page("pages/knowledge_base.py", title="RAG knowledge base", icon=":material/menu_book:"),
        st.Page("pages/talk_generator.py", title="Talk generator", icon=":material/record_voice_over:"),
        st.Page("pages/news_assistant.py", title="News assistant", icon=":material/newspaper:"),
    ],
}

if current_user.role in {"Admin", "Faculty"}:
    nav_sections["Administration"] = [
        st.Page("pages/admin.py", title="Admin settings", icon=":material/admin_panel_settings:"),
    ]

page = st.navigation(nav_sections, position="sidebar", expanded=True)

with st.sidebar:
    st.space("small")
    if st.button("Sign out", icon=":material/logout:", width="stretch"):
        st.session_state.auth_user_id = None
        st.session_state.auth_username = None
        st.session_state.auth_role = None
        st.rerun()

page.run()
