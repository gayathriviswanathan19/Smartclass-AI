"""Agent 1: Student Information Agent (SQL-backed student profiles & participation)."""

from __future__ import annotations

import re
from typing import Any, Optional

from sqlalchemy.orm import Session

from database.models import Student, User
from database.repository import get_student_profile_data, list_students


def _find_matching_student(db: Session, query: str) -> Optional[Student]:
    """Match a student by register number or name mentioned in the query."""
    students = list_students(db)
    if not students:
        return None
    q_upper = query.upper()
    for stu in students:
        if stu.register_number.upper() in q_upper:
            return stu
    q_lower = query.lower()
    # Sort longest name first to avoid partial short matches
    for stu in sorted(students, key=lambda s: len(s.name), reverse=True):
        if stu.name.lower() in q_lower:
            return stu
    # Token overlap fallback for partial names (>= 4 chars)
    tokens = [t for t in re.findall(r"[a-zA-Z]{4,}", q_lower)]
    for stu in students:
        name_parts = set(stu.name.lower().split())
        if any(t in name_parts for t in tokens):
            return stu
    return None


def run_student_agent(
    db: Session,
    query: str,
    actor: Optional[User],
) -> dict[str, Any]:
    """Retrieve structured student details, attendance summary, and participation counts."""
    students = list_students(db)
    if not students:
        return {
            "agent": "Student Information Agent",
            "answer": "No students are currently registered in the database. Please add or import students in Student Management.",
            "citations": [],
            "confidence": 1.0,
        }

    matched = _find_matching_student(db, query)

    # RBAC safeguard: Student role can only inspect their own linked profile details
    if actor and actor.role == "Student":
        if matched and actor.linked_student_id != matched.id:
            return {
                "agent": "Student Information Agent",
                "answer": "Access restricted: Student accounts can only query their own linked student record.",
                "citations": [],
                "confidence": 1.0,
            }
        if not matched and actor.linked_student_id:
            matched = next((s for s in students if s.id == actor.linked_student_id), None)

    if matched:
        profile = get_student_profile_data(db, matched.id)
        att = profile["attendance_summary"]
        parts = profile["participations"]
        role_breakdown: dict[str, int] = {}
        for p in parts:
            role_breakdown[p.role] = role_breakdown.get(p.role, 0) + 1

        breakdown_str = (
            ", ".join(f"{r}: {c}" for r, c in sorted(role_breakdown.items()))
            if role_breakdown
            else "None yet"
        )
        recent_lines = [
            f"- {p.date.isoformat()}: `{p.role}` ({p.status})"
            for p in parts[:5]
        ]
        recent_block = "\n".join(recent_lines) if recent_lines else "- No participation entries yet."

        answer = (
            f"### Student Record: {matched.name} (`{matched.register_number}`)\n"
            f"- **Department / Year / Section:** {matched.department} | Year {matched.year} | Section {matched.section}\n"
            f"- **Status:** {'Active' if matched.is_active else 'Inactive'}\n"
            f"- **Attendance:** {att['percentage']}% ({att['present']} Present, {att['absent']} Absent, {att['on_duty']} On-Duty out of {att['total_days']} recorded days)\n"
            f"- **Total Participations:** {len(parts)} ({breakdown_str})\n\n"
            f"**Recent Participation History:**\n{recent_block}"
        )
        return {
            "agent": "Student Information Agent",
            "answer": answer,
            "citations": [{"source": "SQLite: students, attendance, participation", "page": "-"}],
            "confidence": 0.98,
        }

    # Aggregate class overview when no specific student was named
    active_cnt = sum(1 for s in students if s.is_active)
    depts = sorted({s.department for s in students})
    answer = (
        f"### Class Roster Summary\n"
        f"- **Total Registered Students:** {len(students)} ({active_cnt} Active, {len(students) - active_cnt} Inactive)\n"
        f"- **Departments:** {', '.join(depts)}\n\n"
        "Tip: Mention a student's name or register number (e.g., *'How many times has 24CS01 participated?'*) for individual details."
    )
    return {
        "agent": "Student Information Agent",
        "answer": answer,
        "citations": [{"source": "SQLite: students", "page": "-"}],
        "confidence": 0.92,
    }
