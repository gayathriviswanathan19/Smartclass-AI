"""Agent 2: Allocation Assistant Agent (SQL allocations, rotation preview, explainability)."""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any, Optional

from sqlalchemy.orm import Session

from config import ALLOCATION_ROLES
from core.allocator import get_next_eligible_for_role
from core.fairness import compute_fairness_report
from database.models import AllocationSlot, Student, User
from database.repository import get_allocation_details, list_allocations
from sqlalchemy import select


def _extract_target_date(query: str) -> Optional[date]:
    """Parse explicit YYYY-MM-DD, today, tomorrow, or yesterday from query."""
    q = query.lower()
    today = date.today()
    if "tomorrow" in q:
        return today + timedelta(days=1)
    if "today" in q:
        return today
    if "yesterday" in q:
        return today - timedelta(days=1)
    match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", q)
    if match:
        try:
            return date.fromisoformat(match.group(1))
        except ValueError:
            return None
    return None


def _format_allocation_details(details: dict[str, Any], filter_role_prefix: Optional[str] = None) -> str:
    lines = [
        f"### Allocation for {details['allocation_date']} ({details['rotation_mode'].title()} Rotation)",
        f"- **Status:** {details['status'].title()} | **Fairness Index:** {details['fairness_score']:.4f}",
        "",
    ]
    for slot in details["slots"]:
        if filter_role_prefix and not slot["role"].startswith(filter_role_prefix):
            continue
        label = ALLOCATION_ROLES.get(slot["role"], {}).get("label", slot["role"])
        override_tag = " *(Manual Override)*" if slot["is_override"] else ""
        lines.append(
            f"- **{label} #{slot['slot_order']}:** {slot['name']} (`{slot['register_number']}`){override_tag} — _{slot['explanation']}_"
        )
    return "\n".join(lines)


def run_allocation_agent(
    db: Session,
    query: str,
    actor: Optional[User] = None,
) -> dict[str, Any]:
    """Answer allocation lookups, rotation forecasts, and fairness explanation queries."""
    q = query.lower()
    target_dt = _extract_target_date(query)

    # Check next eligible in rotation
    if "next eligible" in q or "who is next" in q or "next in rotation" in q:
        role = "talk_main"
        if "tamil news" in q:
            role = "tamil_news_sub" if "sub" in q else "tamil_news_main"
        elif "english news" in q:
            role = "english_news_sub" if "sub" in q else "english_news_main"
        elif "backup" in q or "talk sub" in q:
            role = "talk_sub"
        candidates = get_next_eligible_for_role(
            db, role=role, target_date=target_dt or date.today(), limit=7
        )
        if not candidates:
            return {
                "agent": "Allocation Assistant Agent",
                "answer": "No eligible students found in the active roster for that role.",
                "citations": [],
                "confidence": 0.95,
            }
        role_label = ALLOCATION_ROLES[role]["label"]
        rows = "\n".join(
            f"{c['rank']}. **{c['name']}** (`{c['register_number']}`) — Role count: {c['role_count']}, Total: {c['total_count']}, Attendance: {c['attendance_status']}"
            for c in candidates
        )
        return {
            "agent": "Allocation Assistant Agent",
            "answer": f"### Next Eligible Students for {role_label}\n{rows}",
            "citations": [{"source": "SQLite: allocations, allocation_slots, attendance", "page": "-"}],
            "confidence": 0.97,
        }

    # Check last month's history
    if "last month" in q or "history" in q or "previous" in q:
        today = date.today()
        first_this_month = today.replace(day=1)
        last_month_end = first_this_month - timedelta(days=1)
        last_month_start = last_month_end.replace(day=1)
        allocs = (
            list_allocations(db, start_date=last_month_start, end_date=last_month_end)
            if "last month" in q
            else list_allocations(db)[:10]
        )
        if not allocs:
            return {
                "agent": "Allocation Assistant Agent",
                "answer": "No allocation records were found for the requested historical period.",
                "citations": [{"source": "SQLite: allocations", "page": "-"}],
                "confidence": 0.95,
            }
        summary_lines = [
            f"- **{a.allocation_date.isoformat()}** | {a.rotation_mode.title()} | Status: {a.status} | Fairness: {a.fairness_score:.4f}"
            for a in allocs[:15]
        ]
        return {
            "agent": "Allocation Assistant Agent",
            "answer": "### Allocation History\n" + "\n".join(summary_lines),
            "citations": [{"source": "SQLite: allocations", "page": "-"}],
            "confidence": 0.96,
        }

    # Check fairness / improvement suggestions
    if "improve" in q or "suggestion" in q or "fair" in q:
        students = list(db.execute(select(Student)).scalars().all())
        slots = list(db.execute(select(AllocationSlot)).scalars().all())
        report = compute_fairness_report(students, slots)
        lines = [
            f"### Allocation Fairness Analysis",
            f"- **Overall Jain's Fairness Index:** {report['overall_fairness_index']:.4f} (1.0000 = perfectly equal)",
            f"- **Active Students:** {report['active_student_count']} | **Min-Max Total Slots:** {report['overall_min']} – {report['overall_max']}",
            "",
            "**Role Cycle Progress:**",
        ]
        for _r, m in report["role_metrics"].items():
            lines.append(
                f"- {m['label']}: {m['cycle_completion_pct']}% cycle complete (Fairness: {m['fairness_index']:.4f}, spread: {m['spread']})"
            )
        return {
            "agent": "Allocation Assistant Agent",
            "answer": "\n".join(lines),
            "citations": [{"source": "SQLite: allocation_slots", "page": "-"}],
            "confidence": 0.96,
        }

    # Specific date or latest allocation lookup
    if target_dt is not None:
        details = get_allocation_details(db, target_dt)
        if not details:
            return {
                "agent": "Allocation Assistant Agent",
                "answer": (
                    f"No confirmed allocation exists yet for **{target_dt.isoformat()}**. "
                    "You can simulate and confirm it in the Allocation Center."
                ),
                "citations": [{"source": "SQLite: allocations", "page": "-"}],
                "confidence": 0.96,
            }
    else:
        allocs = list_allocations(db)
        if not allocs:
            return {
                "agent": "Allocation Assistant Agent",
                "answer": "No allocations have been confirmed yet. Open the Allocation Center to run and confirm your first daily allocation.",
                "citations": [],
                "confidence": 0.95,
            }
        details = get_allocation_details(db, allocs[0].allocation_date)

    role_prefix = None
    if "tamil news" in q:
        role_prefix = "tamil_news"
    elif "english news" in q:
        role_prefix = "english_news"
    elif "talk" in q or "speaker" in q:
        role_prefix = "talk_"

    return {
        "agent": "Allocation Assistant Agent",
        "answer": _format_allocation_details(details, filter_role_prefix=role_prefix),
        "citations": [{"source": f"SQLite: allocation ({details['allocation_date']})", "page": "-"}],
        "confidence": 0.98,
    }
