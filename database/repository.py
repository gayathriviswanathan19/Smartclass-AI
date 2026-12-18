"""Repository layer with backend RBAC enforcement, parameterized ORM queries, and audit logging."""

from __future__ import annotations

import io
import shutil
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from sqlalchemy import asc, desc, func, select
from sqlalchemy.orm import Session

from config import BACKUP_DIR, DATA_DIR, TARGET_CLASS_SIZE, logger, settings
from core.audit import log_audit_event
from core.validation import (
    AttendanceEntryInput,
    StudentInput,
    UserCreateInput,
    ValidationError,
    natural_register_key,
    require_role,
)
from database.connection import hash_password, verify_password
from database.models import (
    Allocation,
    AllocationSlot,
    Attendance,
    AuditLog,
    Conversation,
    Document,
    DocumentChunkMetadata,
    Feedback,
    Message,
    Notification,
    Participation,
    Student,
    SystemSetting,
    User,
)


# ---------------------------------------------------------------------------
# Authentication & User Management
# ---------------------------------------------------------------------------


def authenticate_user(db: Session, username: str, password: str) -> Optional[User]:
    """Authenticate a user by username and password; update last_login_at and audit log."""
    cleaned = (username or "").strip().lower()
    user = db.execute(select(User).where(User.username == cleaned)).scalar_one_or_none()
    if not user or not user.is_active:
        log_audit_event(
            db,
            action="LOGIN_FAILED",
            entity_type="user",
            entity_id=cleaned,
            details={"reason": "user_not_found_or_inactive"},
        )
        return None
    if not verify_password(password, user.password_hash):
        log_audit_event(
            db,
            action="LOGIN_FAILED",
            entity_type="user",
            entity_id=str(user.id),
            details={"username": cleaned, "reason": "invalid_password"},
            actor=user,
        )
        return None
    user.last_login_at = datetime.now(timezone.utc)
    log_audit_event(
        db,
        action="LOGIN_SUCCESS",
        entity_type="user",
        entity_id=str(user.id),
        details={"username": user.username, "role": user.role},
        actor=user,
    )
    db.flush()
    return user


def create_user(db: Session, payload: UserCreateInput, actor: Optional[User]) -> User:
    """Create a new user (Admin only)."""
    require_role(actor, {"Admin"})
    existing = db.execute(
        select(User).where(
            (User.username == payload.username) | (User.email == payload.email)
        )
    ).scalar_one_or_none()
    if existing:
        raise ValidationError("Username or email already exists.")
    if payload.linked_student_id is not None:
        student = db.get(Student, payload.linked_student_id)
        if not student:
            raise ValidationError("Linked student ID does not exist.")
    user = User(
        username=payload.username,
        email=payload.email,
        full_name=payload.full_name.strip(),
        role=payload.role,
        password_hash=hash_password(payload.password),
        linked_student_id=payload.linked_student_id,
        is_active=True,
    )
    db.add(user)
    db.flush()
    log_audit_event(
        db,
        action="USER_CREATED",
        entity_type="user",
        entity_id=str(user.id),
        details={"username": user.username, "role": user.role},
        actor=actor,
    )
    return user


def list_users(db: Session, actor: Optional[User]) -> list[User]:
    """List users (Admin only)."""
    require_role(actor, {"Admin"})
    return list(db.execute(select(User).order_by(asc(User.id))).scalars().all())


def update_user_status(
    db: Session, user_id: int, is_active: bool, actor: Optional[User]
) -> User:
    """Activate or deactivate a user account (Admin only)."""
    require_role(actor, {"Admin"})
    user = db.get(User, user_id)
    if not user:
        raise ValidationError("User not found.")
    if actor and actor.id == user.id and not is_active:
        raise ValidationError("You cannot deactivate your own Admin account.")
    user.is_active = is_active
    log_audit_event(
        db,
        action="USER_STATUS_UPDATED",
        entity_type="user",
        entity_id=str(user.id),
        details={"is_active": is_active},
        actor=actor,
    )
    db.flush()
    return user


def change_password(
    db: Session, user_id: int, new_password: str, actor: Optional[User]
) -> None:
    """Change password for self or by Admin."""
    require_role(actor, {"Admin", "Faculty", "Student"})
    if actor.role != "Admin" and actor.id != user_id:
        raise PermissionError("You can only change your own password.")
    if len(new_password) < 8:
        raise ValidationError("Password must be at least 8 characters long.")
    user = db.get(User, user_id)
    if not user:
        raise ValidationError("User not found.")
    user.password_hash = hash_password(new_password)
    log_audit_event(
        db,
        action="PASSWORD_CHANGED",
        entity_type="user",
        entity_id=str(user.id),
        details={"target_username": user.username},
        actor=actor,
    )
    db.flush()


# ---------------------------------------------------------------------------
# Student Management (58 students capacity, real data only)
# ---------------------------------------------------------------------------


def list_students(
    db: Session,
    *,
    active_only: bool = False,
    department: Optional[str] = None,
    search: Optional[str] = None,
) -> list[Student]:
    """Return students sorted by natural register number."""
    stmt = select(Student)
    if active_only:
        stmt = stmt.where(Student.is_active.is_(True))
    if department and department != "All":
        stmt = stmt.where(Student.department == department)
    if search:
        term = f"%{search.strip()}%"
        stmt = stmt.where(
            (Student.name.ilike(term)) | (Student.register_number.ilike(term))
        )
    rows = list(db.execute(stmt).scalars().all())
    rows.sort(key=lambda s: natural_register_key(s.register_number))
    return rows


def get_student(db: Session, student_id: int) -> Optional[Student]:
    """Fetch a single student by ID."""
    return db.get(Student, student_id)


def get_student_by_register(db: Session, register_number: str) -> Optional[Student]:
    """Fetch a student by normalized register number."""
    norm = (register_number or "").strip().upper()
    return db.execute(
        select(Student).where(Student.register_number == norm)
    ).scalar_one_or_none()


def create_student(
    db: Session, payload: StudentInput, actor: Optional[User]
) -> Student:
    """Create a student after duplicate register number and class capacity checks."""
    require_role(actor, {"Admin", "Faculty"})
    existing = get_student_by_register(db, payload.register_number)
    if existing:
        raise ValidationError(
            f"Duplicate register number '{payload.register_number}' already exists for {existing.name}."
        )
    active_count = db.execute(
        select(func.count(Student.id)).where(Student.is_active.is_(True))
    ).scalar_one()
    if payload.is_active and active_count >= TARGET_CLASS_SIZE:
        raise ValidationError(
            f"Active class capacity of {TARGET_CLASS_SIZE} students reached. Deactivate an existing student before adding another active record."
        )
    student = Student(
        register_number=payload.register_number,
        name=payload.name,
        department=payload.department,
        year=payload.year,
        section=payload.section,
        is_active=payload.is_active,
    )
    db.add(student)
    db.flush()
    log_audit_event(
        db,
        action="STUDENT_CREATED",
        entity_type="student",
        entity_id=str(student.id),
        details={
            "register_number": student.register_number,
            "name": student.name,
            "department": student.department,
        },
        actor=actor,
    )
    return student


def update_student(
    db: Session, student_id: int, payload: StudentInput, actor: Optional[User]
) -> Student:
    """Update student fields with duplicate register number validation."""
    require_role(actor, {"Admin", "Faculty"})
    student = db.get(Student, student_id)
    if not student:
        raise ValidationError("Student not found.")

    dup = db.execute(
        select(Student).where(
            Student.register_number == payload.register_number,
            Student.id != student_id,
        )
    ).scalar_one_or_none()
    if dup:
        raise ValidationError(
            f"Register number '{payload.register_number}' is already assigned to {dup.name}."
        )

    if not student.is_active and payload.is_active:
        active_count = db.execute(
            select(func.count(Student.id)).where(Student.is_active.is_(True))
        ).scalar_one()
        if active_count >= TARGET_CLASS_SIZE:
            raise ValidationError(
                f"Cannot reactivate: active class capacity of {TARGET_CLASS_SIZE} students is full."
            )

    student.register_number = payload.register_number
    student.name = payload.name
    student.department = payload.department
    student.year = payload.year
    student.section = payload.section
    student.is_active = payload.is_active
    db.flush()
    log_audit_event(
        db,
        action="STUDENT_UPDATED",
        entity_type="student",
        entity_id=str(student.id),
        details={"register_number": student.register_number, "is_active": student.is_active},
        actor=actor,
    )
    return student


def set_student_active(
    db: Session, student_id: int, is_active: bool, actor: Optional[User]
) -> Student:
    """Activate or deactivate a student."""
    require_role(actor, {"Admin", "Faculty"})
    student = db.get(Student, student_id)
    if not student:
        raise ValidationError("Student not found.")
    if is_active and not student.is_active:
        active_count = db.execute(
            select(func.count(Student.id)).where(Student.is_active.is_(True))
        ).scalar_one()
        if active_count >= TARGET_CLASS_SIZE:
            raise ValidationError(
                f"Active class capacity of {TARGET_CLASS_SIZE} students is already reached."
            )
    student.is_active = is_active
    db.flush()
    log_audit_event(
        db,
        action="STUDENT_ACTIVATED" if is_active else "STUDENT_DEACTIVATED",
        entity_type="student",
        entity_id=str(student.id),
        details={"register_number": student.register_number, "name": student.name},
        actor=actor,
    )
    return student


def bulk_import_students(
    db: Session,
    file_bytes: bytes,
    filename: str,
    actor: Optional[User],
) -> dict[str, Any]:
    """Import students from CSV or Excel with strict validation and duplicate prevention."""
    require_role(actor, {"Admin", "Faculty"})
    ext = Path(filename).suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(io.BytesIO(file_bytes), dtype=str)
    elif ext in {".xlsx", ".xls"}:
        df = pd.read_excel(io.BytesIO(file_bytes), dtype=str)
    else:
        raise ValidationError("Bulk import only supports .csv, .xlsx, or .xls files.")

    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    alias_map = {
        "reg_no": "register_number",
        "regno": "register_number",
        "register_no": "register_number",
        "student_name": "name",
        "dept": "department",
        "sec": "section",
        "status": "is_active",
    }
    df = df.rename(columns=alias_map)

    required = {"register_number", "name", "department", "year", "section"}
    missing = required - set(df.columns)
    if missing:
        raise ValidationError(
            f"Missing required columns: {', '.join(sorted(missing))}. Required: register_number, name, department, year, section."
        )

    inserted = 0
    errors: list[str] = []
    seen_in_file: set[str] = set()

    for idx, row in df.iterrows():
        row_num = int(idx) + 2
        if row.isna().all():
            continue
        raw_active = str(row.get("is_active", "true")).strip().lower()
        is_active = raw_active not in {"false", "0", "inactive", "no"}
        try:
            payload = StudentInput(
                register_number=str(row.get("register_number", "") or ""),
                name=str(row.get("name", "") or ""),
                department=str(row.get("department", "") or ""),
                year=str(row.get("year", "") or ""),
                section=str(row.get("section", "") or ""),
                is_active=is_active,
            )
            if payload.register_number in seen_in_file:
                raise ValidationError(
                    f"Duplicate register number '{payload.register_number}' inside uploaded file."
                )
            seen_in_file.add(payload.register_number)
            create_student(db, payload, actor)
            inserted += 1
        except Exception as exc:
            errors.append(f"Row {row_num}: {exc}")

    log_audit_event(
        db,
        action="STUDENTS_BULK_IMPORTED",
        entity_type="student",
        details={"filename": filename, "inserted": inserted, "error_count": len(errors)},
        actor=actor,
    )
    return {"inserted": inserted, "errors": errors}


# ---------------------------------------------------------------------------
# Attendance Management
# ---------------------------------------------------------------------------


def upsert_attendance_bulk(
    db: Session,
    entries: list[AttendanceEntryInput],
    actor: Optional[User],
    correction_reason: Optional[str] = None,
) -> dict[str, int]:
    """Create or update attendance records with audit logging for corrections."""
    require_role(actor, {"Admin", "Faculty"})
    created_count = 0
    updated_count = 0

    for item in entries:
        student = db.get(Student, item.student_id)
        if not student:
            raise ValidationError(f"Student ID {item.student_id} does not exist.")

        existing = db.execute(
            select(Attendance).where(
                Attendance.student_id == item.student_id,
                Attendance.date == item.target_date,
            )
        ).scalar_one_or_none()

        if existing is None:
            record = Attendance(
                student_id=item.student_id,
                date=item.target_date,
                status=item.status,
                remarks=item.remarks,
                recorded_by=actor.id if actor else None,
                updated_by=actor.id if actor else None,
            )
            db.add(record)
            created_count += 1
        else:
            if existing.status != item.status or (item.remarks or "") != (existing.remarks or ""):
                old_status = existing.status
                existing.status = item.status
                existing.remarks = item.remarks
                existing.updated_by = actor.id if actor else None
                updated_count += 1
                log_audit_event(
                    db,
                    action="ATTENDANCE_CORRECTED",
                    entity_type="attendance",
                    entity_id=str(existing.id),
                    details={
                        "student_id": item.student_id,
                        "register_number": student.register_number,
                        "date": str(item.target_date),
                        "old_status": old_status,
                        "new_status": item.status,
                        "reason": correction_reason or item.remarks or "Manual update",
                    },
                    actor=actor,
                )

    db.flush()
    if created_count > 0:
        log_audit_event(
            db,
            action="ATTENDANCE_RECORDED",
            entity_type="attendance",
            details={
                "date": str(entries[0].target_date) if entries else None,
                "created": created_count,
                "updated": updated_count,
            },
            actor=actor,
        )
    return {"created": created_count, "updated": updated_count}


def get_attendance_for_date(db: Session, target_date: date) -> dict[int, Attendance]:
    """Return mapping student_id -> Attendance for a given date."""
    rows = db.execute(
        select(Attendance).where(Attendance.date == target_date)
    ).scalars().all()
    return {r.student_id: r for r in rows}


def get_attendance_history(
    db: Session,
    *,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    student_id: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Return joined attendance history rows."""
    stmt = (
        select(Attendance, Student)
        .join(Student, Attendance.student_id == Student.id)
        .order_by(desc(Attendance.date), asc(Student.register_number))
    )
    if start_date:
        stmt = stmt.where(Attendance.date >= start_date)
    if end_date:
        stmt = stmt.where(Attendance.date <= end_date)
    if student_id:
        stmt = stmt.where(Attendance.student_id == student_id)
    results = []
    for att, stu in db.execute(stmt).all():
        results.append(
            {
                "attendance_id": att.id,
                "student_id": stu.id,
                "register_number": stu.register_number,
                "name": stu.name,
                "department": stu.department,
                "date": att.date,
                "status": att.status,
                "remarks": att.remarks or "",
                "updated_at": att.updated_at,
            }
        )
    return results


def get_student_profile_data(db: Session, student_id: int) -> dict[str, Any]:
    """Aggregate student profile, attendance metrics, participation history, and timeline."""
    student = db.get(Student, student_id)
    if not student:
        raise ValidationError("Student not found.")

    att_rows = list(
        db.execute(
            select(Attendance)
            .where(Attendance.student_id == student_id)
            .order_by(desc(Attendance.date))
        )
        .scalars()
        .all()
    )
    total_days = len(att_rows)
    present_days = sum(1 for a in att_rows if a.status == "Present")
    absent_days = sum(1 for a in att_rows if a.status == "Absent")
    onduty_days = sum(1 for a in att_rows if a.status == "On-Duty")
    attendance_pct = round((present_days / total_days) * 100, 1) if total_days else 0.0

    part_rows = list(
        db.execute(
            select(Participation)
            .where(Participation.student_id == student_id)
            .order_by(desc(Participation.date))
        )
        .scalars()
        .all()
    )

    slot_rows = list(
        db.execute(
            select(AllocationSlot, Allocation)
            .join(Allocation, AllocationSlot.allocation_id == Allocation.id)
            .where(AllocationSlot.student_id == student_id)
            .order_by(desc(Allocation.allocation_date))
        ).all()
    )

    timeline: list[dict[str, Any]] = []
    for slot, alloc in slot_rows:
        timeline.append(
            {
                "date": alloc.allocation_date,
                "type": "Allocation",
                "title": f"Assigned {slot.role}",
                "detail": slot.explanation,
            }
        )
    for att in att_rows[:30]:
        timeline.append(
            {
                "date": att.date,
                "type": "Attendance",
                "title": f"Marked {att.status}",
                "detail": att.remarks or "Daily attendance record",
            }
        )
    timeline.sort(key=lambda item: item["date"], reverse=True)

    return {
        "student": student,
        "attendance_summary": {
            "total_days": total_days,
            "present": present_days,
            "absent": absent_days,
            "on_duty": onduty_days,
            "percentage": attendance_pct,
        },
        "attendance_records": att_rows,
        "participations": part_rows,
        "allocation_slots": slot_rows,
        "timeline": timeline,
    }


# ---------------------------------------------------------------------------
# Allocations & Participation Queries
# ---------------------------------------------------------------------------


def get_allocation_by_date(db: Session, target_date: date) -> Optional[Allocation]:
    """Fetch allocation header for a specific date."""
    return db.execute(
        select(Allocation).where(Allocation.allocation_date == target_date)
    ).scalar_one_or_none()


def get_allocation_details(db: Session, target_date: date) -> Optional[dict[str, Any]]:
    """Return full allocation with joined student slot records for a date."""
    alloc = get_allocation_by_date(db, target_date)
    if not alloc:
        return None
    rows = db.execute(
        select(AllocationSlot, Student)
        .join(Student, AllocationSlot.student_id == Student.id)
        .where(AllocationSlot.allocation_id == alloc.id)
        .order_by(asc(AllocationSlot.role), asc(AllocationSlot.slot_order))
    ).all()
    slots = []
    for slot, student in rows:
        slots.append(
            {
                "slot_id": slot.id,
                "role": slot.role,
                "slot_order": slot.slot_order,
                "student_id": student.id,
                "register_number": student.register_number,
                "name": student.name,
                "department": student.department,
                "explanation": slot.explanation,
                "is_override": slot.is_override,
                "override_reason": slot.override_reason,
            }
        )
    return {
        "allocation_id": alloc.id,
        "allocation_date": alloc.allocation_date,
        "rotation_mode": alloc.rotation_mode,
        "status": alloc.status,
        "fairness_score": alloc.fairness_score,
        "notes": alloc.notes,
        "created_at": alloc.created_at,
        "slots": slots,
    }


def list_allocations(
    db: Session, *, start_date: Optional[date] = None, end_date: Optional[date] = None
) -> list[Allocation]:
    """List saved allocations ordered newest first."""
    stmt = select(Allocation).order_by(desc(Allocation.allocation_date))
    if start_date:
        stmt = stmt.where(Allocation.allocation_date >= start_date)
    if end_date:
        stmt = stmt.where(Allocation.allocation_date <= end_date)
    return list(db.execute(stmt).scalars().all())


# ---------------------------------------------------------------------------
# Documents & Chunk Metadata
# ---------------------------------------------------------------------------


def list_documents(db: Session, category: Optional[str] = None) -> list[Document]:
    """List uploaded RAG documents."""
    stmt = select(Document).order_by(desc(Document.created_at))
    if category and category != "All":
        stmt = stmt.where(Document.category == category)
    return list(db.execute(stmt).scalars().all())


def get_document(db: Session, document_id: int) -> Optional[Document]:
    return db.get(Document, document_id)


def delete_document_record(
    db: Session, document_id: int, actor: Optional[User]
) -> Optional[str]:
    """Delete a document record and return its stored filename."""
    require_role(actor, {"Admin", "Faculty"})
    doc = db.get(Document, document_id)
    if not doc:
        return None
    filename = doc.filename
    original = doc.original_filename
    db.delete(doc)
    db.flush()
    log_audit_event(
        db,
        action="DOCUMENT_DELETED",
        entity_type="document",
        entity_id=str(document_id),
        details={"filename": original},
        actor=actor,
    )
    return filename


# ---------------------------------------------------------------------------
# Conversations, Messages & Feedback
# ---------------------------------------------------------------------------


def create_conversation(db: Session, user_id: int, title: str = "New Chat") -> Conversation:
    conv = Conversation(user_id=user_id, title=title[:200])
    db.add(conv)
    db.flush()
    return conv


def list_conversations(db: Session, user_id: int) -> list[Conversation]:
    return list(
        db.execute(
            select(Conversation)
            .where(Conversation.user_id == user_id)
            .order_by(desc(Conversation.updated_at))
        )
        .scalars()
        .all()
    )


def get_conversation_messages(db: Session, conversation_id: int) -> list[Message]:
    return list(
        db.execute(
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(asc(Message.id))
        )
        .scalars()
        .all()
    )


def add_chat_message(
    db: Session,
    *,
    conversation_id: int,
    role: str,
    content: str,
    agent_used: Optional[str] = None,
    citations_json: Optional[str] = None,
    confidence: Optional[float] = None,
) -> Message:
    msg = Message(
        conversation_id=conversation_id,
        role=role,
        content=content,
        agent_used=agent_used,
        citations_json=citations_json,
        confidence=confidence,
    )
    db.add(msg)
    conv = db.get(Conversation, conversation_id)
    if conv:
        conv.updated_at = datetime.now(timezone.utc)
        if conv.title == "New Chat" and role == "user":
            conv.title = content.strip().splitlines()[0][:80] or "New Chat"
    db.flush()
    return msg


def save_message_feedback(
    db: Session, message_id: int, user_id: int, rating: int, comment: Optional[str] = None
) -> Feedback:
    if rating not in {-1, 1}:
        raise ValidationError("Feedback rating must be 1 or -1.")
    fb = Feedback(message_id=message_id, user_id=user_id, rating=rating, comment=comment)
    db.add(fb)
    db.flush()
    return fb


# ---------------------------------------------------------------------------
# Notifications, System Settings, Audit Logs, Backup & Restore
# ---------------------------------------------------------------------------


def save_notification(
    db: Session,
    *,
    notification_type: str,
    recipient_label: str,
    message_text: str,
    target_date: Optional[date] = None,
    student_id: Optional[int] = None,
    delivery_status: str = "generated",
    actor: Optional[User] = None,
) -> Notification:
    notif = Notification(
        notification_type=notification_type,
        target_date=target_date,
        student_id=student_id,
        recipient_label=recipient_label,
        message_text=message_text,
        delivery_status=delivery_status,
        created_by=actor.id if actor else None,
    )
    db.add(notif)
    db.flush()
    return notif


def list_notifications(db: Session, limit: int = 50) -> list[Notification]:
    return list(
        db.execute(select(Notification).order_by(desc(Notification.created_at)).limit(limit))
        .scalars()
        .all()
    )


def get_system_settings(db: Session) -> dict[str, str]:
    rows = db.execute(select(SystemSetting)).scalars().all()
    return {r.key: r.value for r in rows}


def update_system_settings(
    db: Session, updates: dict[str, str], actor: Optional[User]
) -> dict[str, str]:
    require_role(actor, {"Admin"})
    for key, value in updates.items():
        row = db.get(SystemSetting, key)
        if row:
            row.value = str(value)
        else:
            db.add(SystemSetting(key=key, value=str(value)))
    log_audit_event(
        db,
        action="SETTINGS_UPDATED",
        entity_type="system_settings",
        details={"keys": list(updates.keys())},
        actor=actor,
    )
    db.flush()
    return get_system_settings(db)


def list_audit_logs(
    db: Session, actor: Optional[User], limit: int = 200
) -> list[AuditLog]:
    """Audit logs are restricted to Admin and Faculty."""
    require_role(actor, {"Admin", "Faculty"})
    return list(
        db.execute(select(AuditLog).order_by(desc(AuditLog.created_at)).limit(limit))
        .scalars()
        .all()
    )


def create_database_backup(db: Session, actor: Optional[User]) -> Path:
    """Create a timestamped SQLite database backup (Admin only)."""
    require_role(actor, {"Admin"})
    db_path = DATA_DIR / "smartclass.db"
    if not db_path.exists():
        raise ValidationError("SQLite database file not found.")
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup_path = BACKUP_DIR / f"smartclass_backup_{ts}.db"
    shutil.copy2(db_path, backup_path)
    log_audit_event(
        db,
        action="DATABASE_BACKUP_CREATED",
        entity_type="database",
        entity_id=backup_path.name,
        actor=actor,
    )
    db.flush()
    return backup_path


def restore_database_backup(
    db: Session, backup_bytes: bytes, filename: str, actor: Optional[User]
) -> None:
    """Restore SQLite database from a validated SQLite backup file (Admin only)."""
    require_role(actor, {"Admin"})
    if not filename.lower().endswith(".db"):
        raise ValidationError("Backup file must have a .db extension.")
    if not backup_bytes.startswith(b"SQLite format 3\x00"):
        raise ValidationError("Invalid SQLite database header.")
    db_path = DATA_DIR / "smartclass.db"
    pre_restore = BACKUP_DIR / f"pre_restore_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.db"
    if db_path.exists():
        shutil.copy2(db_path, pre_restore)
    db.close()
    db_path.write_bytes(backup_bytes)
    logger.warning("Database restored from %s by %s", filename, actor.username if actor else "unknown")


def apply_data_retention(db: Session, days: int, actor: Optional[User]) -> dict[str, int]:
    """Prune old audit logs/notifications older than retention window (Admin only)."""
    require_role(actor, {"Admin"})
    if days < 30:
        raise ValidationError("Minimum retention window is 30 days.")
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    old_notifs = db.execute(
        select(Notification).where(Notification.created_at < cutoff)
    ).scalars().all()
    deleted_notifs = len(old_notifs)
    for item in old_notifs:
        db.delete(item)
    log_audit_event(
        db,
        action="DATA_RETENTION_APPLIED",
        entity_type="system",
        details={"retention_days": days, "notifications_pruned": deleted_notifs},
        actor=actor,
    )
    db.flush()
    return {"notifications_pruned": deleted_notifs}
