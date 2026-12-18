"""Page 2: Student Management — CRUD, Bulk CSV/Excel Import, Profile & Timeline."""

from __future__ import annotations

import io

import pandas as pd
import streamlit as st

from config import TARGET_CLASS_SIZE
from core.validation import AuthorizationError, StudentInput, ValidationError
from database.connection import SessionLocal
from database.repository import (
    bulk_import_students,
    create_student,
    get_student_profile_data,
    list_students,
    set_student_active,
    update_student,
)
from services.ui_helpers import get_current_user, render_hero

user = get_current_user()
is_editor = user is not None and user.role in {"Admin", "Faculty"}

render_hero(
    "CLASSROOM ROSTER",
    "Student Management System",
    f"Manage up to {TARGET_CLASS_SIZE} verified students with duplicate validation, bulk import, and participation timelines.",
)

tabs = st.tabs(
    [
        ":material/group: Roster",
        ":material/person_search: Student profile & timeline",
        ":material/person_add: Add / edit student",
        ":material/upload_file: Bulk CSV / Excel import",
    ]
)

with SessionLocal() as db:
    all_students = list_students(db)
    if user and user.role == "Student" and user.linked_student_id:
        visible_students = [s for s in all_students if s.id == user.linked_student_id]
    else:
        visible_students = all_students

# Tab 1: Roster
with tabs[0]:
    c1, c2, c3 = st.columns([2, 1, 1])
    search_q = c1.text_input("Search by name or register number", placeholder="e.g. 24CS01")
    depts = ["All"] + sorted({s.department for s in visible_students})
    dept_filter = c2.selectbox("Department", depts)
    status_filter = c3.segmented_control(
        "Status", ["All", "Active", "Inactive"], default="All"
    )

    filtered = visible_students
    if search_q:
        term = search_q.strip().lower()
        filtered = [
            s
            for s in filtered
            if term in s.name.lower() or term in s.register_number.lower()
        ]
    if dept_filter != "All":
        filtered = [s for s in filtered if s.department == dept_filter]
    if status_filter == "Active":
        filtered = [s for s in filtered if s.is_active]
    elif status_filter == "Inactive":
        filtered = [s for s in filtered if not s.is_active]

    st.caption(f"Showing {len(filtered)} of {len(visible_students)} student(s).")

    if filtered:
        df_roster = pd.DataFrame(
            [
                {
                    "ID": s.id,
                    "Register Number": s.register_number,
                    "Name": s.name,
                    "Department": s.department,
                    "Year": s.year,
                    "Section": s.section,
                    "Status": "Active" if s.is_active else "Inactive",
                }
                for s in filtered
            ]
        )
        st.dataframe(df_roster, hide_index=True, width="stretch")

        if is_editor:
            with st.expander("Quick activate / deactivate student", icon=":material/toggle_on:"):
                stu_map = {f"{s.register_number} — {s.name}": s for s in filtered}
                chosen_label = st.selectbox("Select student", list(stu_map.keys()), key="toggle_stu")
                chosen_stu = stu_map[chosen_label]
                new_state = not chosen_stu.is_active
                btn_label = "Activate student" if new_state else "Deactivate student"
                if st.button(btn_label, type="primary" if new_state else "secondary"):
                    try:
                        with SessionLocal() as db:
                            set_student_active(db, chosen_stu.id, new_state, user)
                            db.commit()
                        st.success(f"Updated status for {chosen_stu.name}.")
                        st.rerun()
                    except (ValidationError, AuthorizationError) as exc:
                        st.error(str(exc))
    else:
        st.info("No students match the current filter.", icon=":material/info:")

# Tab 2: Student Profile & Activity Timeline
with tabs[1]:
    if not visible_students:
        st.info("Add students first to view individual profiles.", icon=":material/info:")
    else:
        profile_map = {f"{s.register_number} — {s.name}": s.id for s in visible_students}
        sel_label = st.selectbox("Choose student profile", list(profile_map.keys()), key="prof_select")
        sel_id = profile_map[sel_label]
        with SessionLocal() as db:
            prof = get_student_profile_data(db, sel_id)

        stu = prof["student"]
        att = prof["attendance_summary"]
        parts = prof["participations"]

        with st.container(border=True):
            st.subheader(f"{stu.name} ({stu.register_number})", anchor=False)
            st.caption(
                f"Department: **{stu.department}** | Year: **{stu.year}** | Section: **{stu.section}** | "
                f"Status: **{'Active' if stu.is_active else 'Inactive'}**"
            )
            with st.container(horizontal=True):
                st.metric("Attendance %", f"{att['percentage']}%", border=True)
                st.metric("Present days", att["present"], border=True)
                st.metric("Absent / OD", f"{att['absent']} / {att['on_duty']}", border=True)
                st.metric("Total participations", len(parts), border=True)

        col_p, col_t = st.columns(2)
        with col_p:
            with st.container(border=True):
                st.markdown("**Participation history**")
                if parts:
                    p_rows = [
                        {
                            "Date": p.date.isoformat(),
                            "Role": p.role,
                            "Language": p.language or "-",
                            "Status": p.status,
                            "Notes": p.notes or "",
                        }
                        for p in parts
                    ]
                    st.dataframe(p_rows, hide_index=True, width="stretch")
                else:
                    st.caption("No participation records yet.")

        with col_t:
            with st.container(border=True):
                st.markdown("**Student activity timeline**")
                if prof["timeline"]:
                    for item in prof["timeline"][:15]:
                        st.html(
                            f"""
                            <div class="sc-timeline-item">
                                <div class="sc-timeline-meta">{item['date']} • {item['type']}</div>
                                <strong>{item['title']}</strong><br/>
                                <span style="font-size:0.84rem;">{item['detail']}</span>
                            </div>
                            """
                        )
                else:
                    st.caption("No activity events logged yet.")

# Tab 3: Add / Edit Student
with tabs[2]:
    if not is_editor:
        st.warning("Only Admin and Faculty roles can add or edit student records.", icon=":material/lock:")
    else:
        mode = st.segmented_control("Operation", ["Add new student", "Edit existing student"], default="Add new student")
        if mode == "Add new student":
            with st.form("add_student_form"):
                c1, c2 = st.columns(2)
                reg_no = c1.text_input("Register number*", placeholder="e.g. 24CS01")
                name = c2.text_input("Full name*", placeholder="Student full name")
                c3, c4, c5 = st.columns(3)
                dept = c3.text_input("Department*", placeholder="e.g. CSE")
                year = c4.text_input("Year*", placeholder="e.g. II")
                section = c5.text_input("Section*", placeholder="e.g. A")
                is_active = st.checkbox("Active student", value=True)
                submitted = st.form_submit_button("Save student", type="primary", icon=":material/save:")

            if submitted:
                try:
                    payload = StudentInput(
                        register_number=reg_no,
                        name=name,
                        department=dept,
                        year=year,
                        section=section,
                        is_active=is_active,
                    )
                    with SessionLocal() as db:
                        created = create_student(db, payload, user)
                        db.commit()
                    st.success(f"Student '{created.name}' ({created.register_number}) added.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not add student: {exc}")
        else:
            if not all_students:
                st.info("No students available to edit.")
            else:
                edit_map = {f"{s.register_number} — {s.name}": s for s in all_students}
                edit_label = st.selectbox("Select student to edit", list(edit_map.keys()), key="edit_stu_sel")
                target_stu = edit_map[edit_label]
                with st.form("edit_student_form"):
                    c1, c2 = st.columns(2)
                    reg_no = c1.text_input("Register number*", value=target_stu.register_number)
                    name = c2.text_input("Full name*", value=target_stu.name)
                    c3, c4, c5 = st.columns(3)
                    dept = c3.text_input("Department*", value=target_stu.department)
                    year = c4.text_input("Year*", value=target_stu.year)
                    section = c5.text_input("Section*", value=target_stu.section)
                    is_active = st.checkbox("Active student", value=target_stu.is_active)
                    submitted = st.form_submit_button("Update student", type="primary", icon=":material/edit:")

                if submitted:
                    try:
                        payload = StudentInput(
                            register_number=reg_no,
                            name=name,
                            department=dept,
                            year=year,
                            section=section,
                            is_active=is_active,
                        )
                        with SessionLocal() as db:
                            updated = update_student(db, target_stu.id, payload, user)
                            db.commit()
                        st.success(f"Updated '{updated.name}' ({updated.register_number}).")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Update failed: {exc}")

# Tab 4: Bulk CSV / Excel Import
with tabs[3]:
    if not is_editor:
        st.warning("Only Admin and Faculty roles can import students.", icon=":material/lock:")
    else:
        st.write(
            "Upload a `.csv` or `.xlsx` roster with columns: "
            "`register_number`, `name`, `department`, `year`, `section`, `is_active` (optional)."
        )
        template_df = pd.DataFrame(
            columns=["register_number", "name", "department", "year", "section", "is_active"]
        )
        csv_buf = template_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download blank CSV template",
            data=csv_buf,
            file_name="smartclass_students_template.csv",
            mime="text/csv",
            icon=":material/download:",
        )

        uploaded = st.file_uploader(
            "Upload student roster file",
            type=["csv", "xlsx", "xls"],
            key="bulk_student_upload",
        )
        if uploaded is not None:
            if st.button("Import students", type="primary", icon=":material/upload:"):
                try:
                    with SessionLocal() as db:
                        result = bulk_import_students(
                            db, uploaded.getvalue(), uploaded.name, user
                        )
                        db.commit()
                    st.success(f"Imported {result['inserted']} student(s) successfully.")
                    if result["errors"]:
                        with st.expander(f"Skipped rows ({len(result['errors'])})", expanded=True):
                            for err in result["errors"]:
                                st.warning(err)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Import failed: {exc}")
