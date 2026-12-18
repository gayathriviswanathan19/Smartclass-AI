"""Agent 4: Analytics Agent (Attendance trends, participation comparisons, anomalies)."""

from __future__ import annotations

from typing import Any, Optional

from sqlalchemy.orm import Session

from database.models import User
from services.analytics_service import (
    get_dashboard_kpis,
    get_participation_dataframe,
    get_predictive_insights,
)


def run_analytics_agent(
    db: Session,
    query: str,
    actor: Optional[User] = None,
) -> dict[str, Any]:
    """Analyze attendance trends, student participation distribution, and anomalies."""
    q = query.lower()
    kpis = get_dashboard_kpis(db)
    df = get_participation_dataframe(db)
    insights = get_predictive_insights(db)

    if df.empty:
        return {
            "agent": "Analytics Agent",
            "answer": "No student analytics data is available yet because no students have been added.",
            "citations": [],
            "confidence": 1.0,
        }

    if actor and actor.role == "Student":
        return {
            "agent": "Analytics Agent",
            "answer": (
                f"### Class Summary\n"
                f"- **Total Active Students:** {kpis['active_students']}\n"
                f"- **Total Allocations Logged:** {kpis['total_allocations']}\n"
                f"- **Overall Fairness Index:** {kpis['fairness_index']:.4f}\n"
                "*(Detailed individual student comparisons are restricted to Faculty and Admin roles.)*"
            ),
            "citations": [{"source": "SQLite: aggregate analytics", "page": "-"}],
            "confidence": 0.95,
        }

    active_df = df[df["is_active"]]
    top_part = active_df.sort_values(
        by=["total_allocations", "attendance_pct"], ascending=[False, False]
    ).head(5)
    low_part = active_df.sort_values(
        by=["total_allocations", "attendance_pct"], ascending=[True, False]
    ).head(5)

    lines = [
        "### Classroom Analytics & Participation Comparison",
        f"- **Active Students:** {kpis['active_students']} / {kpis['total_students']} | **Total Daily Allocations:** {kpis['total_allocations']}",
        f"- **Overall Fairness Index:** {kpis['fairness_index']:.4f}",
        f"- **Today's Attendance Snapshot:** {kpis['present_students']} Present, {kpis['absent_students']} Absent, {kpis['onduty_students']} On-Duty",
        "",
        "**Highest Participation (Top 5):**",
    ]
    for _, row in top_part.iterrows():
        lines.append(
            f"- {row['name']} (`{row['register_number']}`): {int(row['total_allocations'])} slots | Attendance: {row['attendance_pct']}%"
        )

    lines.append("\n**Lowest Participation / Catch-up Queue (Bottom 5):**")
    for _, row in low_part.iterrows():
        lines.append(
            f"- {row['name']} (`{row['register_number']}`): {int(row['total_allocations'])} slots | Attendance: {row['attendance_pct']}%"
        )

    if insights["frequently_skipped"] or "skipped" in q or "unusual" in q or "trend" in q:
        lines.append("\n**Frequently Skipped Due to Absence / On-Duty (Informational):**")
        if insights["frequently_skipped"]:
            for item in insights["frequently_skipped"][:5]:
                lines.append(
                    f"- {item['name']} (`{item['register_number']}`): {item['missed_days']} missed days, {item['total_allocations']} slots"
                )
        else:
            lines.append("- No significant absence-skipping anomalies detected.")

    return {
        "agent": "Analytics Agent",
        "answer": "\n".join(lines),
        "citations": [{"source": "SQLite: students, attendance, allocation_slots", "page": "-"}],
        "confidence": 0.96,
    }
