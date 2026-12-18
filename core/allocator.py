"""Deterministic, constraint-based, fair and explainable classroom allocation engine."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Optional

from sqlalchemy import asc, desc, select
from sqlalchemy.orm import Session

from config import ALLOCATION_ROLES
from core.audit import log_audit_event
from core.fairness import compute_fairness_report, compute_jains_fairness_index
from core.validation import ValidationError, natural_register_key, require_role
from database.models import (
    Allocation,
    AllocationSlot,
    Attendance,
    Participation,
    Student,
    User,
)

# Deterministic allocation role order (Main roles prioritized before substitutes/backups)
ROLE_EXECUTION_ORDER = [
    "tamil_news_main",
    "english_news_main",
    "tamil_news_sub",
    "english_news_sub",
    "talk_main",
    "talk_sub",
]


@dataclass
class SimulatedSlot:
    role: str
    role_label: str
    slot_order: int
    student_id: int
    register_number: str
    name: str
    department: str
    role_prev_count: int
    total_prev_count: int
    attendance_status: str
    explanation: str


@dataclass
class AllocationSimulation:
    target_date: date
    rotation_mode: str
    eligible_count: int
    excluded_absent: list[dict[str, str]]
    excluded_onduty: list[dict[str, str]]
    unmarked_attendance_count: int
    conflicts: list[str]
    warnings: list[str]
    slots: list[SimulatedSlot] = field(default_factory=list)
    projected_fairness_score: float = 1.0
    is_valid: bool = True


def _ordered_active_students(
    students: list[Student], rotation_mode: str
) -> list[Student]:
    """Sort active students in forward (1->58) or reverse (58->1) register order."""
    active = [s for s in students if s.is_active]
    reverse = rotation_mode.lower() == "reverse"
    active.sort(key=lambda s: natural_register_key(s.register_number), reverse=reverse)
    return active


def _rotation_distance(
    reg_key: tuple,
    ordered_keys: list[tuple],
    last_reg_key: Optional[tuple],
) -> int:
    """Return circular wrap-around distance after last_reg_key in ordered_keys."""
    if not ordered_keys:
        return 0
    idx = ordered_keys.index(reg_key)
    if last_reg_key is None or last_reg_key not in ordered_keys:
        return idx
    last_idx = ordered_keys.index(last_reg_key)
    return (idx - last_idx - 1) % len(ordered_keys)


def simulate_allocation(
    db: Session,
    target_date: date,
    rotation_mode: str = "forward",
    *,
    require_attendance_marked: bool = False,
) -> AllocationSimulation:
    """Simulate a deterministic, fair allocation for target_date without persisting."""
    mode = rotation_mode.lower().strip()
    if mode not in {"forward", "reverse"}:
        raise ValidationError("rotation_mode must be 'forward' or 'reverse'.")

    conflicts: list[str] = []
    warnings: list[str] = []

    existing_alloc = db.execute(
        select(Allocation).where(Allocation.allocation_date == target_date)
    ).scalar_one_or_none()
    if existing_alloc is not None:
        conflicts.append(
            f"An allocation already exists for {target_date.isoformat()} (Allocation ID {existing_alloc.id})."
        )

    all_students = list(db.execute(select(Student)).scalars().all())
    ordered_active = _ordered_active_students(all_students, mode)

    if not ordered_active:
        conflicts.append("No active students found in the database.")
        return AllocationSimulation(
            target_date=target_date,
            rotation_mode=mode,
            eligible_count=0,
            excluded_absent=[],
            excluded_onduty=[],
            unmarked_attendance_count=0,
            conflicts=conflicts,
            warnings=warnings,
            slots=[],
            projected_fairness_score=0.0,
            is_valid=False,
        )

    # Load attendance for target_date
    att_rows = db.execute(
        select(Attendance).where(Attendance.date == target_date)
    ).scalars().all()
    att_map = {a.student_id: a.status for a in att_rows}

    eligible: list[Student] = []
    excluded_absent: list[dict[str, str]] = []
    excluded_onduty: list[dict[str, str]] = []
    unmarked_count = 0

    for stu in ordered_active:
        status = att_map.get(stu.id)
        if status is None:
            unmarked_count += 1
            if require_attendance_marked:
                continue
            eligible.append(stu)
        elif status == "Absent":
            excluded_absent.append(
                {"register_number": stu.register_number, "name": stu.name}
            )
        elif status == "On-Duty":
            excluded_onduty.append(
                {"register_number": stu.register_number, "name": stu.name}
            )
        else:
            eligible.append(stu)

    if unmarked_count > 0:
        msg = (
            f"Attendance is unmarked for {unmarked_count} active student(s) on {target_date.isoformat()}."
        )
        if require_attendance_marked:
            conflicts.append(msg + " Record attendance before confirming.")
        else:
            warnings.append(
                msg + " Unmarked students are treated as tentatively eligible in simulation."
            )

    total_required_slots = sum(ALLOCATION_ROLES[r]["count"] for r in ROLE_EXECUTION_ORDER)
    if len(eligible) < total_required_slots:
        conflicts.append(
            f"Insufficient eligible students ({len(eligible)}) to fill all {total_required_slots} daily slots."
        )

    # Historical slot counts per role and overall (separate history per role!)
    hist_rows = db.execute(
        select(AllocationSlot, Allocation, Student)
        .join(Allocation, AllocationSlot.allocation_id == Allocation.id)
        .join(Student, AllocationSlot.student_id == Student.id)
        .order_by(asc(Allocation.allocation_date), asc(AllocationSlot.slot_order))
    ).all()

    role_counts: dict[str, Counter[int]] = {r: Counter() for r in ROLE_EXECUTION_ORDER}
    total_counts: Counter[int] = Counter()
    last_reg_by_role: dict[str, Optional[tuple]] = {r: None for r in ROLE_EXECUTION_ORDER}

    for slot, _alloc, stu in hist_rows:
        total_counts[slot.student_id] += 1
        if slot.role in role_counts:
            role_counts[slot.role][slot.student_id] += 1
            last_reg_by_role[slot.role] = natural_register_key(stu.register_number)

    ordered_keys = [natural_register_key(s.register_number) for s in ordered_active]
    assigned_today: set[int] = set()
    simulated_slots: list[SimulatedSlot] = []

    for role in ROLE_EXECUTION_ORDER:
        needed = ALLOCATION_ROLES[role]["count"]
        role_label = ALLOCATION_ROLES[role]["label"]
        last_reg_key = last_reg_by_role.get(role)

        # Remaining pool excludes anyone already assigned a slot on target_date
        pool = [s for s in eligible if s.id not in assigned_today]
        if len(pool) < needed:
            break

        min_role_count = min(role_counts[role][s.id] for s in pool)

        # Deterministic ranking:
        # 1. Fewer previous assignments in THIS role (prevents repeating within cycle)
        # 2. Fewer total overall assignments across all roles (ensures fair workload & catch-up)
        # 3. Rotation order wrap-around from the last assigned register number in this role
        # 4. Deterministic natural register order
        ranked_pool = sorted(
            pool,
            key=lambda s: (
                role_counts[role][s.id],
                total_counts[s.id],
                _rotation_distance(
                    natural_register_key(s.register_number), ordered_keys, last_reg_key
                ),
                ordered_keys.index(natural_register_key(s.register_number)),
            ),
        )

        selected = ranked_pool[:needed]
        for idx, stu in enumerate(selected, start=1):
            assigned_today.add(stu.id)
            r_cnt = role_counts[role][stu.id]
            t_cnt = total_counts[stu.id]
            att_status = att_map.get(stu.id, "Unmarked (Tentative)")
            cycle_note = (
                "catching up in current cycle"
                if r_cnt == min_role_count
                else "next lowest count after cycle completion"
            )
            explanation = (
                f"Role count: {r_cnt} (min eligible: {min_role_count}, {cycle_note}) | "
                f"Total assignments: {t_cnt} | "
                f"{mode.capitalize()} rotation rank #{idx} | "
                f"Attendance: {att_status}"
            )
            simulated_slots.append(
                SimulatedSlot(
                    role=role,
                    role_label=role_label,
                    slot_order=idx,
                    student_id=stu.id,
                    register_number=stu.register_number,
                    name=stu.name,
                    department=stu.department,
                    role_prev_count=r_cnt,
                    total_prev_count=t_cnt,
                    attendance_status=att_status,
                    explanation=explanation,
                )
            )

    # Projected fairness index across active students after applying this allocation
    projected_totals = [
        total_counts[s.id] + (1 if s.id in assigned_today else 0)
        for s in ordered_active
    ]
    projected_fairness = compute_jains_fairness_index(projected_totals)

    is_valid = len(conflicts) == 0 and len(simulated_slots) == total_required_slots

    return AllocationSimulation(
        target_date=target_date,
        rotation_mode=mode,
        eligible_count=len(eligible),
        excluded_absent=excluded_absent,
        excluded_onduty=excluded_onduty,
        unmarked_attendance_count=unmarked_count,
        conflicts=conflicts,
        warnings=warnings,
        slots=simulated_slots,
        projected_fairness_score=projected_fairness,
        is_valid=is_valid,
    )


def confirm_allocation(
    db: Session,
    target_date: date,
    rotation_mode: str,
    actor: Optional[User],
    *,
    notes: Optional[str] = None,
    require_attendance_marked: bool = False,
) -> Allocation:
    """Validate, run deterministic allocation, and persist permanently."""
    require_role(actor, {"Admin", "Faculty"})
    sim = simulate_allocation(
        db,
        target_date,
        rotation_mode,
        require_attendance_marked=require_attendance_marked,
    )
    if not sim.is_valid:
        raise ValidationError("Cannot confirm allocation: " + "; ".join(sim.conflicts))

    # Double-check zero duplicate students across slots
    student_ids = [s.student_id for s in sim.slots]
    if len(student_ids) != len(set(student_ids)):
        raise ValidationError("Conflict detected: duplicate student in daily slots.")

    alloc = Allocation(
        allocation_date=target_date,
        rotation_mode=sim.rotation_mode,
        status="confirmed",
        fairness_score=sim.projected_fairness_score,
        notes=notes,
        created_by=actor.id if actor else None,
    )
    db.add(alloc)
    db.flush()

    for sim_slot in sim.slots:
        slot = AllocationSlot(
            allocation_id=alloc.id,
            student_id=sim_slot.student_id,
            role=sim_slot.role,
            slot_order=sim_slot.slot_order,
            explanation=sim_slot.explanation,
            is_override=False,
        )
        db.add(slot)
        db.flush()

        language = (
            "Tamil"
            if "tamil" in sim_slot.role
            else ("English" if "english" in sim_slot.role else "English/Tamil")
        )
        part = Participation(
            student_id=sim_slot.student_id,
            allocation_slot_id=slot.id,
            date=target_date,
            role=sim_slot.role,
            language=language,
            status="assigned",
            notes=f"Auto-allocated ({sim.rotation_mode} rotation)",
        )
        db.add(part)

    log_audit_event(
        db,
        action="ALLOCATION_CONFIRMED",
        entity_type="allocation",
        entity_id=str(alloc.id),
        details={
            "date": str(target_date),
            "rotation_mode": sim.rotation_mode,
            "slot_count": len(sim.slots),
            "fairness_score": sim.projected_fairness_score,
        },
        actor=actor,
    )
    db.flush()
    return alloc


def override_allocation_slot(
    db: Session,
    slot_id: int,
    new_student_id: int,
    reason: str,
    actor: Optional[User],
) -> AllocationSlot:
    """Manually override an allocated slot with strict eligibility & conflict checks + audit log."""
    require_role(actor, {"Admin", "Faculty"})
    cleaned_reason = (reason or "").strip()
    if len(cleaned_reason) < 5:
        raise ValidationError(
            "Manual override requires an explicit reason (at least 5 characters)."
        )

    slot = db.get(AllocationSlot, slot_id)
    if not slot:
        raise ValidationError("Allocation slot not found.")
    alloc = db.get(Allocation, slot.allocation_id)
    if not alloc:
        raise ValidationError("Parent allocation not found.")

    new_student = db.get(Student, new_student_id)
    if not new_student or not new_student.is_active:
        raise ValidationError("Replacement student must exist and be active.")

    # Check attendance exclusion
    att = db.execute(
        select(Attendance).where(
            Attendance.student_id == new_student_id,
            Attendance.date == alloc.allocation_date,
        )
    ).scalar_one_or_none()
    if att and att.status in {"Absent", "On-Duty"}:
        raise ValidationError(
            f"Cannot assign {new_student.name}: marked '{att.status}' on {alloc.allocation_date}."
        )

    # Check same-day duplicate slot constraint
    conflict_slot = db.execute(
        select(AllocationSlot).where(
            AllocationSlot.allocation_id == alloc.id,
            AllocationSlot.student_id == new_student_id,
            AllocationSlot.id != slot.id,
        )
    ).scalar_one_or_none()
    if conflict_slot:
        raise ValidationError(
            f"{new_student.name} is already assigned to '{conflict_slot.role}' on {alloc.allocation_date}."
        )

    old_student = db.get(Student, slot.student_id)
    old_student_label = (
        f"{old_student.register_number} ({old_student.name})"
        if old_student
        else str(slot.student_id)
    )

    slot.student_id = new_student.id
    slot.is_override = True
    slot.override_reason = cleaned_reason
    slot.overridden_by = actor.id if actor else None
    slot.explanation = (
        f"Manual Override by {actor.username if actor else 'admin'} | "
        f"Replaced {old_student_label} | Reason: {cleaned_reason}"
    )

    alloc.status = "overridden"

    # Update participation record
    part = db.execute(
        select(Participation).where(Participation.allocation_slot_id == slot.id)
    ).scalar_one_or_none()
    if part:
        part.student_id = new_student.id
        part.notes = f"Manual override: {cleaned_reason}"

    # Recompute fairness score
    students = list(db.execute(select(Student)).scalars().all())
    all_slots = list(db.execute(select(AllocationSlot)).scalars().all())
    report = compute_fairness_report(students, all_slots)
    alloc.fairness_score = report["overall_fairness_index"]

    log_audit_event(
        db,
        action="ALLOCATION_SLOT_OVERRIDDEN",
        entity_type="allocation_slot",
        entity_id=str(slot.id),
        details={
            "allocation_date": str(alloc.allocation_date),
            "role": slot.role,
            "old_student": old_student_label,
            "new_student": f"{new_student.register_number} ({new_student.name})",
            "reason": cleaned_reason,
        },
        actor=actor,
    )
    db.flush()
    return slot


def get_next_eligible_for_role(
    db: Session,
    role: str,
    target_date: Optional[date] = None,
    rotation_mode: str = "forward",
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Preview the next eligible candidates for a specific role in the rotation."""
    if role not in ALLOCATION_ROLES:
        raise ValidationError(f"Unknown role '{role}'.")
    check_date = target_date or date.today()
    students = list(db.execute(select(Student)).scalars().all())
    ordered_active = _ordered_active_students(students, rotation_mode)
    if not ordered_active:
        return []

    att_rows = db.execute(
        select(Attendance).where(Attendance.date == check_date)
    ).scalars().all()
    att_map = {a.student_id: a.status for a in att_rows}

    hist_rows = db.execute(
        select(AllocationSlot, Allocation, Student)
        .join(Allocation, AllocationSlot.allocation_id == Allocation.id)
        .join(Student, AllocationSlot.student_id == Student.id)
        .order_by(asc(Allocation.allocation_date), asc(AllocationSlot.slot_order))
    ).all()

    role_counts: Counter[int] = Counter()
    total_counts: Counter[int] = Counter()
    last_reg_key: Optional[tuple] = None
    for slot, _alloc, stu in hist_rows:
        total_counts[slot.student_id] += 1
        if slot.role == role:
            role_counts[slot.student_id] += 1
            last_reg_key = natural_register_key(stu.register_number)

    ordered_keys = [natural_register_key(s.register_number) for s in ordered_active]
    eligible = [
        s for s in ordered_active if att_map.get(s.id) not in {"Absent", "On-Duty"}
    ]
    ranked = sorted(
        eligible,
        key=lambda s: (
            role_counts[s.id],
            total_counts[s.id],
            _rotation_distance(
                natural_register_key(s.register_number), ordered_keys, last_reg_key
            ),
            ordered_keys.index(natural_register_key(s.register_number)),
        ),
    )

    return [
        {
            "rank": idx,
            "student_id": stu.id,
            "register_number": stu.register_number,
            "name": stu.name,
            "department": stu.department,
            "role_count": role_counts[stu.id],
            "total_count": total_counts[stu.id],
            "attendance_status": att_map.get(stu.id, "Unmarked"),
        }
        for idx, stu in enumerate(ranked[:limit], start=1)
    ]
