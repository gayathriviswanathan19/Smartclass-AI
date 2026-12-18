"""Page 1: Dashboard — Real-time Classroom KPIs, Today's Allocation & Quick Visuals."""

from __future__ import annotations

from datetime import date

import plotly.express as px
import streamlit as st

from config import ALLOCATION_ROLES, TARGET_CLASS_SIZE
from database.connection import SessionLocal
from database.repository import get_allocation_details
from services.analytics_service import (
    get_dashboard_kpis,
    get_participation_dataframe,
)
from services.ui_helpers import get_current_user, render_hero, style_plotly_figure

user = get_current_user()

render_hero(
    "SMARTCLASS AI • COMMAND CENTER",
    "Classroom Automation & Allocation Dashboard",
    "Live visibility into student attendance, fair daily speaker & news allocations, and participation equity.",
)

selected_date = st.date_input(
    "Dashboard reference date",
    value=date.today(),
    key="dash_ref_date",
)

with SessionLocal() as db:
    kpis = get_dashboard_kpis(db, selected_date)
    alloc_details = get_allocation_details(db, selected_date)
    if not alloc_details and kpis["latest_allocation_date"]:
        alloc_details = get_allocation_details(db, kpis["latest_allocation_date"])
    part_df = get_participation_dataframe(db)

# Empty-state guidance when no students are registered yet
if kpis["total_students"] == 0:
    with st.container(border=True):
        st.subheader("Welcome to SMARTCLASS AI", anchor=False)
        st.write(
            f"No student records are currently loaded. SMARTCLASS AI manages up to **{TARGET_CLASS_SIZE} real students** "
            "supplied by the administrator (never fake records)."
        )
        st.info(
            "Next step: Open **Student management** from the sidebar to add students individually or import a CSV/Excel roster.",
            icon=":material/group_add:",
        )

# KPI Row 1
with st.container(horizontal=True):
    st.metric(
        "Total students",
        f"{kpis['total_students']} / {TARGET_CLASS_SIZE}",
        delta=f"{kpis['active_students']} active",
        border=True,
    )
    st.metric("Present students", kpis["present_students"], border=True)
    st.metric("Absent students", kpis["absent_students"], border=True)
    st.metric("On-duty students", kpis["onduty_students"], border=True)

# KPI Row 2
with st.container(horizontal=True):
    st.metric("Main talk speakers", kpis["main_talk_speakers"], border=True)
    st.metric("News readers (main)", kpis["news_readers"], border=True)
    st.metric("Total allocations", kpis["total_allocations"], border=True)
    st.metric("Fairness index", f"{kpis['fairness_index']:.3f}", border=True)

col_left, col_right = st.columns([1.2, 1])

with col_left:
    with st.container(border=True):
        st.subheader("Allocation spotlight", anchor=False)
        if alloc_details:
            st.caption(
                f"Date: **{alloc_details['allocation_date']}** | "
                f"Rotation: **{alloc_details['rotation_mode'].title()}** | "
                f"Status: **{alloc_details['status'].title()}**"
            )
            rows = [
                {
                    "Role": ALLOCATION_ROLES.get(s["role"], {}).get("label", s["role"]),
                    "Slot": s["slot_order"],
                    "Register No": s["register_number"],
                    "Student": s["name"],
                }
                for s in alloc_details["slots"]
            ]
            st.dataframe(rows, hide_index=True, width="stretch")
        else:
            st.info(
                "No confirmed allocation yet. Open **Allocation center** to simulate and confirm.",
                icon=":material/info:",
            )

with col_right:
    with st.container(border=True):
        st.subheader("Attendance snapshot", anchor=False)
        if kpis["attendance_marked"] > 0:
            att_chart_data = [
                {"Status": "Present", "Count": kpis["present_students"]},
                {"Status": "Absent", "Count": kpis["absent_students"]},
                {"Status": "On-Duty", "Count": kpis["onduty_students"]},
            ]
            fig = px.pie(
                att_chart_data,
                names="Status",
                values="Count",
                hole=0.52,
                color="Status",
                color_discrete_map={
                    "Present": "#059669",
                    "Absent": "#DC2626",
                    "On-Duty": "#D97706",
                },
            )
            st.plotly_chart(style_plotly_figure(fig, height=320), width="stretch")
        else:
            st.info(
                f"Attendance has not been recorded for {selected_date.isoformat()}.",
                icon=":material/fact_check:",
            )

if not part_df.empty:
    with st.container(border=True):
        st.subheader("Participation distribution across students", anchor=False)
        fig2 = px.bar(
            part_df.head(30),
            x="register_number",
            y="total_allocations",
            color="department",
            hover_data=["name", "attendance_pct", "talk_main"],
            labels={
                "register_number": "Register Number",
                "total_allocations": "Total Slots Assigned",
            },
        )
        st.plotly_chart(style_plotly_figure(fig2, height=340), width="stretch")
