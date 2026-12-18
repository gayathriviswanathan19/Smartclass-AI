"""Deterministic Allocation Engine Tests (News, Talk, Exclusions, Rotation & Overrides)."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from core.allocator import (
    confirm_allocation,
    override_allocation_slot,
    simulate_allocation,
)
from core.validation import AttendanceEntryInput, ValidationError
from database.repository import get_allocation_details, upsert_attendance_bulk


def _mark_all_present(db_session, students, target_date, actor, absent_indices=(), od_indices=()):
    entries = []
    for idx, stu in enumerate(students):
        status = "Present"
        if idx in absent_indices:
            status = "Absent"
        elif idx in od_indices:
            status = "On-Duty"
        entries.append(
            AttendanceEntryInput(student_id=stu.id, target_date=target_date, status=status)
        )
    upsert_attendance_bulk(db_session, entries, actor)


def test_allocation_slot_counts_news_and_talk_separation(db_session, admin_user, seeded_58_students):
    day1 = date(2026, 12, 18)
    _mark_all_present(db_session, seeded_58_students, day1, admin_user)

    alloc = confirm_allocation(db_session, day1, "forward", admin_user)
    details = get_allocation_details(db_session, day1)
    assert details is not None
    slots = details["slots"]

    # Exact slot counts: 1 + 1 + 1 + 1 + 7 + 3 = 14
    assert len(slots) == 14
    by_role = {}
    for s in slots:
        by_role.setdefault(s["role"], []).append(s)

    assert len(by_role["tamil_news_main"]) == 1
    assert len(by_role["english_news_main"]) == 1
    assert len(by_role["tamil_news_sub"]) == 1
    assert len(by_role["english_news_sub"]) == 1
    assert len(by_role["talk_main"]) == 7
    assert len(by_role["talk_sub"]) == 3

    # No duplicate student slots on the same day
    assigned_ids = [s["student_id"] for s in slots]
    assert len(assigned_ids) == len(set(assigned_ids))

    # Main and substitute students must be distinct
    main_ids = {
        by_role["tamil_news_main"][0]["student_id"],
        by_role["english_news_main"][0]["student_id"],
        *[s["student_id"] for s in by_role["talk_main"]],
    }
    sub_ids = {
        by_role["tamil_news_sub"][0]["student_id"],
        by_role["english_news_sub"][0]["student_id"],
        *[s["student_id"] for s in by_role["talk_sub"]],
    }
    assert main_ids.isdisjoint(sub_ids)
    assert alloc.fairness_score > 0.0


def test_absent_and_onduty_exclusion_and_catchup_eligibility(db_session, admin_user, seeded_58_students):
    day1 = date(2026, 12, 19)
    # Mark Student 01 Absent and Student 02 On-Duty
    _mark_all_present(
        db_session,
        seeded_58_students,
        day1,
        admin_user,
        absent_indices={0},
        od_indices={1},
    )

    sim = simulate_allocation(db_session, day1, "forward")
    assert sim.is_valid is True
    assert len(sim.excluded_absent) == 1
    assert len(sim.excluded_onduty) == 1

    excluded_ids = {seeded_58_students[0].id, seeded_58_students[1].id}
    sim_ids = {s.student_id for s in sim.slots}
    assert sim_ids.isdisjoint(excluded_ids)

    confirm_allocation(db_session, day1, "forward", admin_user)

    # Over Days 2-5 when Student 01 and 02 are Present, they remain eligible and catch up
    # before the full 58-student rotation completes (5 days * 14 slots = 70 >= 58).
    caught_up_ids: set[int] = set()
    for offset in range(1, 5):
        next_day = day1 + timedelta(days=offset)
        _mark_all_present(db_session, seeded_58_students, next_day, admin_user)
        confirm_allocation(db_session, next_day, "forward", admin_user)
        details = get_allocation_details(db_session, next_day)
        for slot in details["slots"]:
            caught_up_ids.add(slot["student_id"])

    assert seeded_58_students[0].id in caught_up_ids
    assert seeded_58_students[1].id in caught_up_ids


def test_forward_and_reverse_register_ordering(db_session, admin_user, seeded_58_students):
    day_fwd = date(2026, 12, 21)
    _mark_all_present(db_session, seeded_58_students, day_fwd, admin_user)
    sim_fwd = simulate_allocation(db_session, day_fwd, "forward")
    # Forward first slot (tamil_news_main) picks TEST24CS01
    assert sim_fwd.slots[0].register_number == "TEST24CS01"

    day_rev = date(2026, 12, 22)
    _mark_all_present(db_session, seeded_58_students, day_rev, admin_user)
    sim_rev = simulate_allocation(db_session, day_rev, "reverse")
    # Reverse first slot (tamil_news_main) picks TEST24CS58
    assert sim_rev.slots[0].register_number == "TEST24CS58"


def test_fair_rotation_no_repeat_within_role_cycle(db_session, admin_user, seeded_58_students):
    # Run 8 consecutive days of forward rotation for talk_main (7 * 8 = 56 unique speakers <= 58)
    seen_talk_main: list[int] = []
    start = date(2026, 12, 1)
    for offset in range(8):
        d = start + timedelta(days=offset)
        _mark_all_present(db_session, seeded_58_students, d, admin_user)
        confirm_allocation(db_session, d, "forward", admin_user)
        details = get_allocation_details(db_session, d)
        for slot in details["slots"]:
            if slot["role"] == "talk_main":
                seen_talk_main.append(slot["student_id"])

    # Zero repeats in 8 days (56 unique talk_main speakers out of 58)!
    assert len(seen_talk_main) == 56
    assert len(set(seen_talk_main)) == 56


def test_duplicate_date_prevention_and_manual_override(db_session, admin_user, seeded_58_students):
    d = date(2026, 12, 25)
    _mark_all_present(db_session, seeded_58_students, d, admin_user, absent_indices={55})
    confirm_allocation(db_session, d, "forward", admin_user)

    with pytest.raises(ValidationError, match="already exists"):
        confirm_allocation(db_session, d, "forward", admin_user)

    details = get_allocation_details(db_session, d)
    first_slot = details["slots"][0]

    # Overriding with an Absent student must fail
    with pytest.raises(ValidationError, match="Absent"):
        override_allocation_slot(
            db_session,
            slot_id=first_slot["slot_id"],
            new_student_id=seeded_58_students[55].id,
            reason="Testing invalid override",
            actor=admin_user,
        )

    # Overriding with an unassigned Present student succeeds
    assigned_ids = {s["student_id"] for s in details["slots"]}
    free_student = next(s for s in seeded_58_students if s.id not in assigned_ids and s.id != seeded_58_students[55].id)
    updated_slot = override_allocation_slot(
        db_session,
        slot_id=first_slot["slot_id"],
        new_student_id=free_student.id,
        reason="Speaker requested medical reschedule",
        actor=admin_user,
    )
    assert updated_slot.is_override is True
    assert updated_slot.student_id == free_student.id
