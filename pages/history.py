"""Page 5: Allocation History — Searchable Archive & Explainability Audit."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from config import ALLOCATION_ROLES
from database.connection import SessionLocal
from database.repository import get_allocation_details, list_allocations
from services.notification_service import build_allocation_whatsapp_message
from services.ui_helpers import render_hero

render_hero(
    "ALLOCATION ARCHIVE",
    "Allocation History & Explainability Log",
    "Inspect every past daily allocation, rotation mode, fairness index, manual overrides, and export reports.",
)

c1, c2 = st.columns(2)
start_d = c1.date_input("Start date", value=date.today() - timedelta(days=90), key="ah_start")
end_d = c2.date_input("End date", value=date.today() + timedelta(days=30), key="ah_end")

with SessionLocal() as db:
    allocs = list_allocations(db, start_date=start_d, end_date=end_d)

if not allocs:
    st.info("No allocations found in the selected date window.", icon=":material/history:")
else:
    summary_rows = [
        {
            "Date": a.allocation_date.isoformat(),
            "Rotation": a.rotation_mode.title(),
            "Status": a.status.title(),
            "Fairness Index": round(a.fairness_score, 4),
            "Notes": a.notes or "",
        }
        for a in allocs
    ]
    st.dataframe(summary_rows, hide_index=True, width="stretch")

    date_options = [a.allocation_date for a in allocs]
    chosen_date = st.selectbox(
        "Inspect allocation details for date",
        date_options,
        format_func=lambda d: d.isoformat(),
    )

    with SessionLocal() as db:
        details = get_allocation_details(db, chosen_date)

    if details:
        rows = [
            {
                "Role": ALLOCATION_ROLES.get(s["role"], {}).get("label", s["role"]),
                "Slot": s["slot_order"],
                "Register No": s["register_number"],
                "Student": s["name"],
                "Department": s["department"],
                "Override": "Yes" if s["is_override"] else "No",
                "Explanation": s["explanation"],
            }
            for s in details["slots"]
        ]
        df_detail = pd.DataFrame(rows)
        st.dataframe(df_detail, hide_index=True, width="stretch")

        c_exp1, c_exp2 = st.columns(2)
        c_exp1.download_button(
            "Download allocation CSV",
            data=df_detail.to_csv(index=False).encode("utf-8"),
            file_name=f"allocation_{chosen_date.isoformat()}.csv",
            mime="text/csv",
            icon=":material/download:",
        )
        wa_msg = build_allocation_whatsapp_message(details)
        with c_exp2.expander("WhatsApp broadcast text", icon=":material/chat:"):
            st.code(wa_msg, language=None)
