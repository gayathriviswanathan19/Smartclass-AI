"""Page 3: Advanced Attendance Management — Date Entry, History, Analytics & Audit Logs."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import plotly.express as px
import streamlit as st

from config import ATTENDANCE_STATUSES
from core.validation import AttendanceEntryInput
from database.connection import SessionLocal
from database.repository import (
    get_attendance_for_date,
    get_attendance_history,
    list_students,
    upsert_attendance_bulk,
)
from services.analytics_service import get_attendance_trends, get_participation_dataframe
from services.ui_helpers import get_current_user, render_hero, style_plotly_figure

user = get_current_user()
is_editor = user is not None and user.role in {"Admin", "Faculty"}

render_hero(
    "DAILY ATTENDANCE",
    "Attendance Management & Audit Control",
    "Record Present, Absent, and On-Duty status. Absent and On-Duty students are automatically excluded from allocations on that date.",
)

tabs = st.tabs(
    [
        ":material/edit_calendar: Mark / correct attendance",
        ":material/history: Attendance history",
        ":material/analytics: Student-wise attendance report",
    ]
)

# Tab 1: Mark / Correct Attendance
with tabs[0]:
    if not is_editor:
        st.warning("Only Admin and Faculty roles can mark or correct attendance.", icon=":material/lock:")
    else:
        col_d, col_btn = st.columns([1.2, 1])
        target_date = col_d.date_input("Attendance date", value=date.today(), key="att_date")

        with SessionLocal() as db:
            active_students = list_students(db, active_only=True)
            existing_map = get_attendance_for_date(db, target_date)

        if not active_students:
            st.info("No active students found. Add students in Student Management first.")
        else:
            is_correction = len(existing_map) > 0
            if is_correction:
                st.info(
                    f"Attendance already exists for {target_date.isoformat()} ({len(existing_map)} records). "
                    "Any edits will be recorded as **audited attendance corrections**.",
                    icon=":material/verified_user:",
                )

            rows = []
            for s in active_students:
                rec = existing_map.get(s.id)
                rows.append(
                    {
                        "student_id": s.id,
                        "Register Number": s.register_number,
                        "Name": s.name,
                        "Department": s.department,
                        "Status": rec.status if rec else "Present",
                        "Remarks": rec.remarks or "" if rec else "",
                    }
                )
            df_entry = pd.DataFrame(rows)

            edited_df = st.data_editor(
                df_entry,
                key=f"att_editor_{target_date.isoformat()}",
                hide_index=True,
                disabled=["student_id", "Register Number", "Name", "Department"],
                column_config={
                    "student_id": None,
                    "Status": st.column_config.SelectboxColumn(
                        "Status",
                        options=list(ATTENDANCE_STATUSES),
                        required=True,
                    ),
                    "Remarks": st.column_config.TextColumn("Remarks", max_chars=200),
                },
                width="stretch",
            )

            correction_reason = ""
            if is_correction:
                correction_reason = st.text_input(
                    "Correction reason (logged in audit trail)",
                    placeholder="e.g. Updated OD letter approved by HOD",
                )

            if st.button("Save attendance", type="primary", icon=":material/save:"):
                try:
                    entries = [
                        AttendanceEntryInput(
                            student_id=int(r["student_id"]),
                            target_date=target_date,
                            status=str(r["Status"]),
                            remarks=str(r["Remarks"]).strip() or None,
                        )
                        for _, r in edited_df.iterrows()
                    ]
                    with SessionLocal() as db:
                        res = upsert_attendance_bulk(
                            db,
                            entries,
                            user,
                            correction_reason=correction_reason.strip() or None,
                        )
                        db.commit()
                    st.success(
                        f"Attendance saved for {target_date.isoformat()}: "
                        f"{res['created']} created, {res['updated']} updated."
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed to save attendance: {exc}")

# Tab 2: Attendance History
with tabs[1]:
    c1, c2 = st.columns(2)
    start_d = c1.date_input("From date", value=date.today() - timedelta(days=30), key="hist_start")
    end_d = c2.date_input("To date", value=date.today(), key="hist_end")

    with SessionLocal() as db:
        history = get_attendance_history(db, start_date=start_d, end_date=end_d)
        if user and user.role == "Student" and user.linked_student_id:
            history = [h for h in history if h["student_id"] == user.linked_student_id]

    if history:
        df_hist = pd.DataFrame(history)
        st.dataframe(
            df_hist[["date", "register_number", "name", "department", "status", "remarks"]],
            hide_index=True,
            width="stretch",
        )
        csv_data = df_hist.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Export attendance CSV",
            data=csv_data,
            file_name=f"attendance_{start_d}_{end_d}.csv",
            mime="text/csv",
            icon=":material/download:",
        )
    else:
        st.info("No attendance records found in the selected date range.")

# Tab 3: Student-wise Reports & Trends
with tabs[2]:
    with SessionLocal() as db:
        part_df = get_participation_dataframe(db)
        trends_df = get_attendance_trends(db)

    if user and user.role == "Student" and user.linked_student_id and not part_df.empty:
        part_df = part_df[part_df["student_id"] == user.linked_student_id]

    if not part_df.empty:
        st.subheader("Student-wise attendance percentages", anchor=False)
        report_cols = [
            "register_number",
            "name",
            "department",
            "present_days",
            "absent_days",
            "onduty_days",
            "attendance_pct",
        ]
        st.dataframe(
            part_df[report_cols],
            hide_index=True,
            column_config={
                "attendance_pct": st.column_config.ProgressColumn(
                    "Attendance %", min_value=0, max_value=100, format="%.1f%%"
                )
            },
            width="stretch",
        )

    if not trends_df.empty and (not user or user.role != "Student"):
        st.subheader("Daily attendance trends", anchor=False)
        fig = px.line(
            trends_df,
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
        st.plotly_chart(style_plotly_figure(fig, height=330), width="stretch")
