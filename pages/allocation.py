"""Page 4: Allocation Center — Deterministic Fair Engine, Simulation, Override & Notifications."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from config import ALLOCATION_ROLES
from core.allocator import (
    confirm_allocation,
    override_allocation_slot,
    simulate_allocation,
)
from database.connection import SessionLocal
from database.repository import get_allocation_details, list_students
from services.notification_service import (
    generate_and_store_notifications,
    send_via_whatsapp_business_api,
)
from services.ui_helpers import get_current_user, render_hero

user = get_current_user()
is_editor = user is not None and user.role in {"Admin", "Faculty"}

render_hero(
    "INTELLIGENT ALLOCATION ENGINE",
    "Fair Rotation, Simulation & Explainability",
    "Deterministic algorithm assigning 4 News slots and 10 Three-Minute Talk slots with zero duplicate slots and Absent/On-Duty exclusion.",
)

c1, c2, c3 = st.columns([1.2, 1.2, 1])
target_date = c1.date_input(
    "Target allocation date",
    value=date.today() + timedelta(days=1),
    key="alloc_target_date",
)
rotation_mode = c2.segmented_control(
    "Register rotation direction",
    ["Forward (1 → 58)", "Reverse (58 → 1)"],
    default="Forward (1 → 58)",
)
mode_key = "forward" if rotation_mode.startswith("Forward") else "reverse"
require_att = c3.checkbox("Require attendance marked", value=False)

with SessionLocal() as db:
    existing_alloc = get_allocation_details(db, target_date)

if existing_alloc:
    st.success(
        f"Confirmed allocation exists for **{target_date.isoformat()}** "
        f"(Fairness Index: `{existing_alloc['fairness_score']:.4f}`, Mode: `{existing_alloc['rotation_mode']}`).",
        icon=":material/verified:",
    )
    slots_df = pd.DataFrame(
        [
            {
                "slot_id": s["slot_id"],
                "Role": ALLOCATION_ROLES.get(s["role"], {}).get("label", s["role"]),
                "Slot": s["slot_order"],
                "Register No": s["register_number"],
                "Student": s["name"],
                "Department": s["department"],
                "Override": "Yes" if s["is_override"] else "No",
                "Why Selected (Explainability)": s["explanation"],
            }
            for s in existing_alloc["slots"]
        ]
    )
    st.dataframe(
        slots_df.drop(columns=["slot_id"]),
        hide_index=True,
        width="stretch",
    )

    if is_editor:
        col_ov, col_notif = st.columns(2)

        with col_ov:
            with st.container(border=True):
                st.subheader("Manual slot override", anchor=False)
                st.caption("Overrides are validated against attendance & same-day conflicts and logged to audit trail.")
                with SessionLocal() as db:
                    active_students = list_students(db, active_only=True)
                slot_options = {
                    f"{ALLOCATION_ROLES.get(s['role'], {}).get('label', s['role'])} #{s['slot_order']} ({s['name']})": s["slot_id"]
                    for s in existing_alloc["slots"]
                }
                stu_options = {
                    f"{s.register_number} — {s.name}": s.id for s in active_students
                }
                with st.form("override_form"):
                    sel_slot_lbl = st.selectbox("Slot to override", list(slot_options.keys()))
                    sel_stu_lbl = st.selectbox("Replacement student", list(stu_options.keys()))
                    reason = st.text_input("Mandatory override reason*", placeholder="e.g. Student requested swap due to lab exam")
                    ov_submit = st.form_submit_button("Apply override", type="primary", icon=":material/swap_horiz:")

                if ov_submit:
                    try:
                        with SessionLocal() as db:
                            override_allocation_slot(
                                db,
                                slot_id=slot_options[sel_slot_lbl],
                                new_student_id=stu_options[sel_stu_lbl],
                                reason=reason,
                                actor=user,
                            )
                            db.commit()
                        st.success("Slot overridden and audited.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Override rejected: {exc}")

        with col_notif:
            with st.container(border=True):
                st.subheader("WhatsApp-ready smart notifications", anchor=False)
                notif_type = st.selectbox(
                    "Notification template",
                    [
                        ("allocation_summary", "Allocation generated broadcast"),
                        ("student_reminders", "Individual student role reminders"),
                        ("substitute_alerts", "Substitute activation notices"),
                        ("attendance_check", "Attendance completion / warning"),
                    ],
                    format_func=lambda x: x[1],
                )
                if st.button("Generate WhatsApp messages", icon=":material/notifications_active:"):
                    try:
                        with SessionLocal() as db:
                            items = generate_and_store_notifications(
                                db,
                                notification_type=notif_type[0],
                                target_date=target_date,
                                actor=user,
                            )
                            db.commit()
                        st.session_state["generated_notifs"] = items
                    except Exception as exc:
                        st.error(str(exc))

                for idx, item in enumerate(st.session_state.get("generated_notifs", [])):
                    with st.expander(f"{item['recipient']}", expanded=(idx == 0)):
                        st.code(item["text"], language=None)
                        st.download_button(
                            "Download message (.txt)",
                            data=item["text"].encode("utf-8"),
                            file_name=f"whatsapp_{target_date}_{idx+1}.txt",
                            key=f"dl_notif_{idx}",
                            icon=":material/download:",
                        )
                with st.expander("Optional WhatsApp Business API delivery", icon=":material/send:"):
                    phone = st.text_input("Recipient WhatsApp number (E.164)", placeholder="+919876543210")
                    if st.button("Send via WhatsApp Business API") and st.session_state.get("generated_notifs"):
                        res = send_via_whatsapp_business_api(
                            phone, st.session_state["generated_notifs"][0]["text"]
                        )
                        if res["sent"]:
                            st.success("Delivered via WhatsApp Business API.")
                        else:
                            st.warning(res["reason"])

else:
    # Simulation before confirmation
    with SessionLocal() as db:
        sim = simulate_allocation(
            db,
            target_date,
            rotation_mode=mode_key,
            require_attendance_marked=require_att,
        )

    with st.container(horizontal=True):
        st.metric("Eligible pool", sim.eligible_count, border=True)
        st.metric("Excluded (Absent)", len(sim.excluded_absent), border=True)
        st.metric("Excluded (On-Duty)", len(sim.excluded_onduty), border=True)
        st.metric("Projected fairness", f"{sim.projected_fairness_score:.4f}", border=True)

    for warn in sim.warnings:
        st.warning(warn, icon=":material/warning:")
    for conf in sim.conflicts:
        st.error(conf, icon=":material/error:")

    if sim.excluded_absent or sim.excluded_onduty:
        with st.expander("View excluded students for this date", icon=":material/person_off:"):
            c_a, c_o = st.columns(2)
            c_a.markdown("**Absent**")
            c_a.write(sim.excluded_absent or "None")
            c_o.markdown("**On-Duty**")
            c_o.write(sim.excluded_onduty or "None")

    if sim.slots:
        st.subheader("Allocation simulation preview (not yet saved)", anchor=False)
        sim_df = pd.DataFrame(
            [
                {
                    "Role": s.role_label,
                    "Slot": s.slot_order,
                    "Register No": s.register_number,
                    "Student": s.name,
                    "Dept": s.department,
                    "Prev Role Count": s.role_prev_count,
                    "Total Count": s.total_prev_count,
                    "Attendance": s.attendance_status,
                    "Why Selected": s.explanation,
                }
                for s in sim.slots
            ]
        )
        st.dataframe(sim_df, hide_index=True, width="stretch")

        if is_editor and sim.is_valid:
            notes = st.text_input("Allocation notes (optional)", placeholder="e.g. Morning assembly schedule")
            if st.button("Confirm & save allocation permanently", type="primary", icon=":material/check_circle:"):
                try:
                    with SessionLocal() as db:
                        confirm_allocation(
                            db,
                            target_date=target_date,
                            rotation_mode=mode_key,
                            actor=user,
                            notes=notes.strip() or None,
                            require_attendance_marked=require_att,
                        )
                        db.commit()
                    st.success(f"Allocation for {target_date.isoformat()} confirmed and saved!")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Confirmation failed: {exc}")
        elif not is_editor:
            st.info("Sign in as Admin or Faculty to confirm allocations.", icon=":material/lock:")
