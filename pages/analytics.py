"""Page 10: Advanced Analytics & Predictive Insights — Plotly Visuals & Fairness Metrics."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import ALLOCATION_ROLES
from database.connection import SessionLocal
from services.analytics_service import (
    get_attendance_trends,
    get_dashboard_kpis,
    get_monthly_trends,
    get_participation_dataframe,
    get_predictive_insights,
)
from services.ui_helpers import get_current_user, render_hero, style_plotly_figure

user = get_current_user()

render_hero(
    "ANALYTICS & PREDICTIVE INSIGHTS",
    "Classroom Equity, Trends & Forecasts",
    "Interactive Plotly analytics covering role-wise participation, fairness scores, attendance patterns, and transparent cycle estimates.",
)

with SessionLocal() as db:
    kpis = get_dashboard_kpis(db)
    part_df = get_participation_dataframe(db)
    monthly_df = get_monthly_trends(db)
    att_trends_df = get_attendance_trends(db)
    insights = get_predictive_insights(db)

if user and user.role == "Student" and user.linked_student_id and not part_df.empty:
    st.info("Student view displays aggregate class fairness and your personal participation record.")
    part_df = part_df[part_df["student_id"] == user.linked_student_id]

if part_df.empty:
    st.info("Add students and record attendance/allocations to view analytics.", icon=":material/insights:")
    st.stop()

fairness = insights["fairness"]

with st.container(horizontal=True):
    st.metric("Overall fairness index", f"{fairness['overall_fairness_index']:.4f}", border=True)
    st.metric("Total allocations", kpis["total_allocations"], border=True)
    st.metric("Min-max slots/student", f"{fairness['overall_min']} – {fairness['overall_max']}", border=True)
    st.metric("Active students", fairness["active_student_count"], border=True)

# Row 1: Participation distribution & Role-wise frequency pie
c1, c2 = st.columns([1.3, 1])

with c1:
    with st.container(border=True):
        st.subheader("Student participation distribution", anchor=False)
        fig_hist = px.histogram(
            part_df,
            x="total_allocations",
            nbins=12,
            color_discrete_sequence=["#1E3A8A"],
            labels={"total_allocations": "Total Allocations Received"},
        )
        st.plotly_chart(style_plotly_figure(fig_hist, height=330), width="stretch")

with c2:
    with st.container(border=True):
        st.subheader("Role-wise assignment share", anchor=False)
        role_cols = list(ALLOCATION_ROLES.keys())
        role_totals = [
            {
                "Role": ALLOCATION_ROLES[r]["label"],
                "Count": int(part_df[r].sum()) if r in part_df.columns else 0,
            }
            for r in role_cols
        ]
        fig_pie = px.pie(
            role_totals,
            names="Role",
            values="Count",
            hole=0.48,
        )
        st.plotly_chart(style_plotly_figure(fig_pie, height=330), width="stretch")

# Row 2: Monthly trends & Attendance trends
c3, c4 = st.columns(2)

with c3:
    with st.container(border=True):
        st.subheader("Monthly participation trends", anchor=False)
        if not monthly_df.empty:
            fig_m = px.bar(
                monthly_df,
                x="month",
                y="count",
                color="role",
                barmode="stack",
            )
            st.plotly_chart(style_plotly_figure(fig_m, height=340), width="stretch")
        else:
            st.info("No monthly allocation history yet.")

with c4:
    with st.container(border=True):
        st.subheader("Attendance trends", anchor=False)
        if not att_trends_df.empty:
            fig_att = px.line(
                att_trends_df,
                x="date",
                y="count",
                color="status",
                markers=True,
                color_discrete_map={
                    "Present": "#059669",
                    "Absent": "#DC2626",
                    "On-Duty": "#D97706",
                },
            )
            st.plotly_chart(style_plotly_figure(fig_att, height=340), width="stretch")
        else:
            st.info("No daily attendance logs yet.")

# Heatmap: Student vs Role Participation Matrix
if not user or user.role != "Student":
    with st.container(border=True):
        st.subheader("Student × Role participation heatmap", anchor=False)
        role_keys = list(ALLOCATION_ROLES.keys())
        heat_df = part_df.head(58).set_index("register_number")[role_keys]
        heat_df.columns = [ALLOCATION_ROLES[r]["label"] for r in role_keys]
        fig_heat = go.Figure(
            data=go.Heatmap(
                z=heat_df.values,
                x=list(heat_df.columns),
                y=list(heat_df.index),
                colorscale="Blues",
            )
        )
        st.plotly_chart(style_plotly_figure(fig_heat, height=440), width="stretch")

# Rotation Cycle Completion & Transparent Predictive Insights
with st.container(border=True):
    st.subheader("Rotation completion & transparent predictive estimates", anchor=False)
    st.caption(insights["disclaimer"])
    forecast_df = pd.DataFrame(insights["cycle_forecasts"])
    st.dataframe(
        forecast_df,
        hide_index=True,
        column_config={
            "cycle_completion_pct": st.column_config.ProgressColumn(
                "Cycle Completion %", min_value=0, max_value=100, format="%.1f%%"
            ),
            "fairness_index": st.column_config.NumberColumn("Fairness Index", format="%.4f"),
            "estimated_days_to_complete": st.column_config.NumberColumn(
                "Est. Days Remaining"
            ),
        },
        width="stretch",
    )

if (not user or user.role != "Student") and insights["frequently_skipped"]:
    with st.container(border=True):
        st.subheader("Students frequently skipped due to absence / on-duty", anchor=False)
        st.dataframe(insights["frequently_skipped"], hide_index=True, width="stretch")
