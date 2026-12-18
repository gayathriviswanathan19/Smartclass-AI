"""Shared UI helpers for SMARTCLASS AI Streamlit pages."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import plotly.graph_objects as go
import streamlit as st
from sqlalchemy import select

from config import BASE_DIR
from database.connection import SessionLocal
from database.models import User


def load_custom_css() -> None:
    """Inject assets/style.css into Streamlit safely."""
    css_path = BASE_DIR / "assets" / "style.css"
    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        st.html(f"<style>{css}</style>")


def render_hero(eyebrow: str, title: str, subtitle: str) -> None:
    """Render a polished Navy & White SaaS hero banner."""
    st.html(
        f"""
        <div class="sc-hero">
            <div class="sc-hero-eyebrow">{eyebrow}</div>
            <div class="sc-hero-title">{title}</div>
            <p class="sc-hero-subtitle">{subtitle}</p>
        </div>
        """
    )


def get_current_user() -> Optional[User]:
    """Return the authenticated User ORM instance for the active session."""
    user_id = st.session_state.get("auth_user_id")
    if not user_id:
        return None
    with SessionLocal() as db:
        user = db.execute(select(User).where(User.id == user_id)).scalar_one_or_none()
        if user and user.is_active:
            return user
    return None


def require_ui_roles(allowed_roles: set[str]) -> Optional[User]:
    """Ensure the signed-in user has one of allowed_roles; show error and stop if not."""
    user = get_current_user()
    if user is None:
        st.error("Please sign in to access this page.", icon=":material/lock:")
        st.stop()
    if user.role not in allowed_roles:
        st.error(
            f"Access denied for role `{user.role}`. Required: {', '.join(sorted(allowed_roles))}.",
            icon=":material/gpp_bad:",
        )
        st.stop()
    return user


def style_plotly_figure(fig: go.Figure, *, height: int = 360) -> go.Figure:
    """Apply clean Navy & White SaaS chart layout compatible with light and dark modes."""
    is_dark = getattr(getattr(st.context, "theme", None), "type", "light") == "dark"
    font_color = "#E2E8F0" if is_dark else "#0F172A"
    grid_color = "rgba(148, 163, 184, 0.18)" if is_dark else "rgba(148, 163, 184, 0.25)"
    fig.update_layout(
        height=height,
        margin=dict(l=16, r=16, t=36, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=font_color, size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(gridcolor=grid_color, zerolinecolor=grid_color),
        yaxis=dict(gridcolor=grid_color, zerolinecolor=grid_color),
    )
    return fig
