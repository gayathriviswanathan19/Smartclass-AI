"""Analytics and transparent predictive insights service."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date, timedelta
from typing import Any, Optional

import pandas as pd
from sqlalchemy import asc, desc, select
from sqlalchemy.orm import Session

from config import ALLOCATION_ROLES
from core.fairness import compute_fairness_report
from database.models import Allocation, AllocationSlot, Attendance, Student


def get_dashboard_kpis(db: Session, target_date: Optional[date] = None) -> dict[str, Any]:
    """Compute real-time classroom dashboard KPIs from SQLite."""
    ref_date = target_date or date.today()
    students = list(db.execute(select(Student)).scalars().all())
    active_students = [s for s in students if s.is_active]

    att_rows = list(
        db.execute(select(Attendance).where(Attendance.date == ref_date))
        .scalars()
        .all()
    )
    present_count = sum(1 for a in att_rows if a.status == "Present")
    absent_count = sum(1 for a in att_rows if a.status == "Absent")
    onduty_count = sum(1 for a in att_rows if a.status == "On-Duty")

    alloc_for_date = db.execute(
        select(Allocation).where(Allocation.allocation_date == ref_date)
    ).scalar_one_or_none()
    if not alloc_for_date:
        # Fallback to latest allocation for summary preview
        alloc_for_date = db.execute(
            select(Allocation).order_by(desc(Allocation.allocation_date)).limit(1)
        ).scalar_one_or_none()

    main_talk_count = 0
    news_reader_count = 0
    if alloc_for_date:
        slots = db.execute(
            select(AllocationSlot).where(AllocationSlot.allocation_id == alloc_for_date.id)
        ).scalars().all()
        main_talk_count = sum(1 for s in slots if s.role == "talk_main")
        news_reader_count = sum(
            1 for s in slots if s.role in {"tamil_news_main", "english_news_main"}
        )

    total_allocations = len(db.execute(select(Allocation)).scalars().all())
    all_slots = list(db.execute(select(AllocationSlot)).scalars().all())
    fairness = compute_fairness_report(students, all_slots)

    return {
        "reference_date": ref_date,
        "total_students": len(students),
        "active_students": len(active_students),
        "present_students": present_count,
        "absent_students": absent_count,
        "onduty_students": onduty_count,
        "attendance_marked": len(att_rows),
        "main_talk_speakers": main_talk_count,
        "news_readers": news_reader_count,
        "total_allocations": total_allocations,
        "fairness_index": fairness["overall_fairness_index"],
        "latest_allocation_date": alloc_for_date.allocation_date if alloc_for_date else None,
    }


def get_participation_dataframe(db: Session) -> pd.DataFrame:
    """Build per-student participation & attendance matrix for analytics charts."""
    students = list(db.execute(select(Student).order_by(asc(Student.register_number))).scalars().all())
    slots = list(db.execute(select(AllocationSlot)).scalars().all())
    att_rows = list(db.execute(select(Attendance)).scalars().all())

    role_counts: dict[int, Counter[str]] = defaultdict(Counter)
    for slot in slots:
        role_counts[slot.student_id][slot.role] += 1

    att_counts: dict[int, Counter[str]] = defaultdict(Counter)
    for att in att_rows:
        att_counts[att.student_id][att.status] += 1

    records = []
    for stu in students:
        rc = role_counts[stu.id]
        ac = att_counts[stu.id]
        total_att = sum(ac.values())
        present = ac["Present"]
        absent = ac["Absent"]
        onduty = ac["On-Duty"]
        att_pct = round((present / total_att) * 100, 1) if total_att else 0.0
        total_roles = sum(rc.values())
        records.append(
            {
                "student_id": stu.id,
                "register_number": stu.register_number,
                "name": stu.name,
                "department": stu.department,
                "is_active": stu.is_active,
                "tamil_news_main": rc["tamil_news_main"],
                "english_news_main": rc["english_news_main"],
                "tamil_news_sub": rc["tamil_news_sub"],
                "english_news_sub": rc["english_news_sub"],
                "talk_main": rc["talk_main"],
                "talk_sub": rc["talk_sub"],
                "total_allocations": total_roles,
                "present_days": present,
                "absent_days": absent,
                "onduty_days": onduty,
                "missed_days": absent + onduty,
                "attendance_pct": att_pct,
            }
        )
    return pd.DataFrame(records)


def get_monthly_trends(db: Session) -> pd.DataFrame:
    """Return monthly allocation slot counts grouped by role category."""
    rows = db.execute(
        select(Allocation.allocation_date, AllocationSlot.role)
        .join(AllocationSlot, Allocation.id == AllocationSlot.allocation_id)
        .order_by(asc(Allocation.allocation_date))
    ).all()
    if not rows:
        return pd.DataFrame(columns=["month", "role", "count"])

    data = [
        {
            "month": alloc_date.strftime("%Y-%m"),
            "role": ALLOCATION_ROLES.get(role, {}).get("label", role),
        }
        for alloc_date, role in rows
    ]
    df = pd.DataFrame(data)
    grouped = df.groupby(["month", "role"], as_index=False).size().rename(columns={"size": "count"})
    return grouped


def get_attendance_trends(db: Session) -> pd.DataFrame:
    """Return daily attendance status counts over time."""
    rows = db.execute(
        select(Attendance.date, Attendance.status).order_by(asc(Attendance.date))
    ).all()
    if not rows:
        return pd.DataFrame(columns=["date", "status", "count"])
    df = pd.DataFrame([{"date": d, "status": s} for d, s in rows])
    return df.groupby(["date", "status"], as_index=False).size().rename(columns={"size": "count"})


def get_predictive_insights(db: Session) -> dict[str, Any]:
    """Compute transparent statistical forecasts without altering eligibility or penalizing students."""
    students = list(db.execute(select(Student)).scalars().all())
    active_count = sum(1 for s in students if s.is_active)
    all_slots = list(db.execute(select(AllocationSlot)).scalars().all())
    fairness = compute_fairness_report(students, all_slots)

    part_df = get_participation_dataframe(db)

    # Estimate days remaining to finish each role's current cycle (assumes 1 allocation run/school day)
    cycle_forecasts = []
    for role, meta in ALLOCATION_ROLES.items():
        metrics = fairness["role_metrics"][role]
        slots_per_day = meta["count"]
        if active_count == 0:
            est_days = 0
        else:
            remaining_pct = max(0.0, 100.0 - metrics["cycle_completion_pct"])
            remaining_students = round((remaining_pct / 100.0) * active_count)
            if remaining_students == 0 and metrics["min_count"] == metrics["max_count"]:
                est_days = max(1, (active_count + slots_per_day - 1) // slots_per_day)
            else:
                est_days = max(1, (remaining_students + slots_per_day - 1) // slots_per_day)
        cycle_forecasts.append(
            {
                "role": meta["label"],
                "cycle_completion_pct": metrics["cycle_completion_pct"],
                "fairness_index": metrics["fairness_index"],
                "estimated_days_to_complete": est_days,
            }
        )

    # Identify students frequently skipped due to absence/OD (informational only)
    frequently_skipped = []
    if not part_df.empty:
        active_df = part_df[part_df["is_active"]]
        avg_alloc = active_df["total_allocations"].mean() if len(active_df) else 0.0
        flagged = active_df[
            (active_df["missed_days"] >= 2)
            & (active_df["total_allocations"] <= avg_alloc)
        ].sort_values(by=["missed_days", "total_allocations"], ascending=[False, True])
        for _, row in flagged.head(10).iterrows():
            frequently_skipped.append(
                {
                    "register_number": row["register_number"],
                    "name": row["name"],
                    "missed_days": int(row["missed_days"]),
                    "attendance_pct": float(row["attendance_pct"]),
                    "total_allocations": int(row["total_allocations"]),
                    "note": "Transparent estimate: remains fully eligible in rotation catch-up.",
                }
            )

    return {
        "disclaimer": (
            "Predictive insights are transparent statistical estimates for planning support only. "
            "They never penalize students or automatically alter allocation eligibility."
        ),
        "fairness": fairness,
        "cycle_forecasts": cycle_forecasts,
        "frequently_skipped": frequently_skipped,
    }
