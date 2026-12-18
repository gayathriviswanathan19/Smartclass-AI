"""Database, Student CRUD, Duplicate Prevention & Attendance Audit Tests."""

from __future__ import annotations

from datetime import date

import pytest

from core.validation import AttendanceEntryInput, StudentInput, ValidationError
from database.models import AuditLog
from database.repository import (
    bulk_import_students,
    create_student,
    get_attendance_for_date,
    get_student_profile_data,
    list_students,
    set_student_active,
    upsert_attendance_bulk,
)
from sqlalchemy import select


def test_student_creation_and_duplicate_register_prevention(db_session, admin_user):
    s1 = create_student(
        db_session,
        StudentInput(
            register_number="test01",
            name="Student Alpha",
            department="CSE",
            year="II",
            section="A",
        ),
        admin_user,
    )
    assert s1.register_number == "TEST01"

    with pytest.raises(ValidationError, match="Duplicate register number"):
        create_student(
            db_session,
            StudentInput(
                register_number="TEST01",
                name="Student Beta",
                department="CSE",
                year="II",
                section="A",
            ),
            admin_user,
        )


def test_bulk_csv_import_and_58_student_capacity(db_session, admin_user):
    rows = ["register_number,name,department,year,section"]
    for i in range(1, 59):
        rows.append(f"BULK{i:02d},Bulk Student {i:02d},IT,III,B")
    csv_bytes = "\n".join(rows).encode("utf-8")

    result = bulk_import_students(db_session, csv_bytes, "roster.csv", admin_user)
    assert result["inserted"] == 58
    assert result["errors"] == []
    assert len(list_students(db_session, active_only=True)) == 58

    # 59th active student should be blocked by capacity constraint
    with pytest.raises(ValidationError, match="capacity of 58"):
        create_student(
            db_session,
            StudentInput(
                register_number="BULK59",
                name="Extra Student",
                department="IT",
                year="III",
                section="B",
            ),
            admin_user,
        )

    # Deactivating one allows adding a replacement active student
    first = list_students(db_session)[0]
    set_student_active(db_session, first.id, False, admin_user)
    replacement = create_student(
        db_session,
        StudentInput(
            register_number="BULK59",
            name="Replacement Student",
            department="IT",
            year="III",
            section="B",
        ),
        admin_user,
    )
    assert replacement.is_active is True


def test_attendance_updates_and_correction_audit_log(db_session, admin_user, seeded_58_students):
    target_day = date(2026, 12, 17)
    entries = [
        AttendanceEntryInput(
            student_id=s.id,
            target_date=target_day,
            status="Present",
        )
        for s in seeded_58_students
    ]
    res1 = upsert_attendance_bulk(db_session, entries, admin_user)
    assert res1["created"] == 58
    assert res1["updated"] == 0

    # Correct first student to On-Duty with reason
    corrected_entries = [
        AttendanceEntryInput(
            student_id=seeded_58_students[0].id,
            target_date=target_day,
            status="On-Duty",
            remarks="Symposium OD",
        )
    ]
    res2 = upsert_attendance_bulk(
        db_session,
        corrected_entries,
        admin_user,
        correction_reason="Approved OD certificate",
    )
    assert res2["updated"] == 1

    att_map = get_attendance_for_date(db_session, target_day)
    assert att_map[seeded_58_students[0].id].status == "On-Duty"

    logs = db_session.execute(
        select(AuditLog).where(AuditLog.action == "ATTENDANCE_CORRECTED")
    ).scalars().all()
    assert len(logs) == 1
    assert "Approved OD certificate" in logs[0].details_json

    profile = get_student_profile_data(db_session, seeded_58_students[0].id)
    assert profile["attendance_summary"]["on_duty"] == 1
