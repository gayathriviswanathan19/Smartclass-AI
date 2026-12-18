"""Fairness scoring and rotation-progress metrics for student allocations."""

from __future__ import annotations

from collections import Counter
from typing import Any

from config import ALLOCATION_ROLES
from database.models import AllocationSlot, Student


def compute_jains_fairness_index(counts: list[int]) -> float:
    """Compute Jain's Fairness Index in [0.0, 1.0]; 1.0 means perfectly equal distribution."""
    if not counts:
        return 1.0
    total = sum(counts)
    if total == 0:
        return 1.0
    n = len(counts)
    sum_sq = sum(c * c for c in counts)
    if sum_sq == 0:
        return 1.0
    return round((total * total) / (n * sum_sq), 4)


def compute_fairness_report(
    students: list[Student],
    all_slots: list[AllocationSlot],
) -> dict[str, Any]:
    """Compute overall and role-wise fairness metrics across active students."""
    active_students = [s for s in students if s.is_active]
    active_ids = {s.id for s in active_students}

    total_counts: Counter[int] = Counter()
    role_counts: dict[str, Counter[int]] = {role: Counter() for role in ALLOCATION_ROLES}

    for slot in all_slots:
        if slot.student_id in active_ids:
            total_counts[slot.student_id] += 1
            if slot.role in role_counts:
                role_counts[slot.role][slot.student_id] += 1

    overall_vector = [total_counts[s.id] for s in active_students]
    overall_fairness = compute_jains_fairness_index(overall_vector)

    role_metrics: dict[str, dict[str, Any]] = {}
    for role, meta in ALLOCATION_ROLES.items():
        vec = [role_counts[role][s.id] for s in active_students]
        min_c = min(vec) if vec else 0
        max_c = max(vec) if vec else 0
        completed_in_cycle = sum(1 for c in vec if c > min_c) if vec else 0
        # If everyone is at the same count > 0, a full cycle just completed
        if vec and min_c > 0 and min_c == max_c:
            completed_in_cycle = len(vec)
        cycle_pct = (
            round((completed_in_cycle / len(vec)) * 100, 1) if vec else 0.0
        )
        role_metrics[role] = {
            "label": meta["label"],
            "fairness_index": compute_jains_fairness_index(vec),
            "min_count": min_c,
            "max_count": max_c,
            "spread": max_c - min_c,
            "cycle_completion_pct": cycle_pct,
        }

    return {
        "active_student_count": len(active_students),
        "overall_fairness_index": overall_fairness,
        "overall_min": min(overall_vector) if overall_vector else 0,
        "overall_max": max(overall_vector) if overall_vector else 0,
        "role_metrics": role_metrics,
        "student_total_counts": {s.id: total_counts[s.id] for s in active_students},
    }
