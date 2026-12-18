"""Smart notification generator (WhatsApp-ready formatting & optional Cloud API)."""

from __future__ import annotations

from datetime import date
from typing import Any, Optional

import httpx
from sqlalchemy.orm import Session

from config import ALLOCATION_ROLES, logger, settings
from core.validation import ValidationError, require_role
from database.models import User
from database.repository import get_allocation_details, get_attendance_for_date, list_students, save_notification


def build_allocation_whatsapp_message(allocation_details: dict[str, Any]) -> str:
    """Format a clean WhatsApp-ready announcement for a confirmed allocation."""
    alloc_date = allocation_details["allocation_date"]
    lines = [
        f"*SMARTCLASS AI - Daily Allocation ({alloc_date})*",
        f"Rotation: {str(allocation_details['rotation_mode']).title()} | Fairness Score: {allocation_details['fairness_score']:.2f}",
        "",
        "*NEWS READING*",
    ]

    grouped: dict[str, list[dict[str, Any]]] = {}
    for slot in allocation_details["slots"]:
        grouped.setdefault(slot["role"], []).append(slot)

    for role in ("tamil_news_main", "english_news_main", "tamil_news_sub", "english_news_sub"):
        label = ALLOCATION_ROLES[role]["label"]
        for item in grouped.get(role, []):
            lines.append(f"- {label}: *{item['name']}* ({item['register_number']})")

    lines.append("")
    lines.append("*THREE-MINUTE TALK (Main Speakers)*")
    for item in grouped.get("talk_main", []):
        lines.append(f"{item['slot_order']}. *{item['name']}* ({item['register_number']})")

    lines.append("")
    lines.append("*THREE-MINUTE TALK (Backup Speakers)*")
    for item in grouped.get("talk_sub", []):
        lines.append(f"{item['slot_order']}. *{item['name']}* ({item['register_number']})")

    lines.append("")
    lines.append("Please prepare your topics and arrive 5 minutes early.")
    return "\n".join(lines)


def build_student_role_reminder(
    *,
    student_name: str,
    register_number: str,
    role_label: str,
    target_date: date,
) -> str:
    """Format a personalized WhatsApp-ready student role reminder."""
    return (
        f"Hello *{student_name}* ({register_number}),\n"
        f"Reminder: You are assigned as *{role_label}* on *{target_date.isoformat()}*.\n"
        "Please prepare accordingly using the SMARTCLASS Talk/News Assistant if needed."
    )


def build_substitute_notification(
    *,
    substitute_name: str,
    register_number: str,
    role_label: str,
    target_date: date,
    reason: str = "Primary speaker unavailable",
) -> str:
    """Format a substitute activation WhatsApp message."""
    return (
        f"*Substitute Activation Notice*\n"
        f"Hi *{substitute_name}* ({register_number}),\n"
        f"You have been activated for *{role_label}* on *{target_date.isoformat()}* ({reason}).\n"
        "Thank you for stepping in!"
    )


def build_attendance_reminder(target_date: date, unmarked_count: int, total_active: int) -> str:
    """Format an attendance completion or missing-attendance warning message."""
    if unmarked_count > 0:
        return (
            f"*SMARTCLASS Attendance Warning ({target_date.isoformat()})*\n"
            f"{unmarked_count} of {total_active} active students still have unmarked attendance.\n"
            "Please complete attendance entry before running final allocations."
        )
    return (
        f"*SMARTCLASS Attendance Completed ({target_date.isoformat()})*\n"
        f"All {total_active} active students have recorded attendance. Ready for daily allocation."
    )


def generate_and_store_notifications(
    db: Session,
    *,
    notification_type: str,
    target_date: date,
    actor: Optional[User],
) -> list[dict[str, Any]]:
    """Generate notifications for a target date and persist them in SQLite."""
    require_role(actor, {"Admin", "Faculty"})
    generated: list[dict[str, Any]] = []

    if notification_type == "allocation_summary":
        details = get_allocation_details(db, target_date)
        if not details:
            raise ValidationError(f"No confirmed allocation found for {target_date}.")
        text = build_allocation_whatsapp_message(details)
        rec = save_notification(
            db,
            notification_type="allocation_generated",
            target_date=target_date,
            recipient_label="Class Group Broadcast",
            message_text=text,
            actor=actor,
        )
        generated.append({"id": rec.id, "recipient": rec.recipient_label, "text": text})

    elif notification_type == "student_reminders":
        details = get_allocation_details(db, target_date)
        if not details:
            raise ValidationError(f"No confirmed allocation found for {target_date}.")
        for slot in details["slots"]:
            role_label = ALLOCATION_ROLES.get(slot["role"], {}).get("label", slot["role"])
            text = build_student_role_reminder(
                student_name=slot["name"],
                register_number=slot["register_number"],
                role_label=role_label,
                target_date=target_date,
            )
            rec = save_notification(
                db,
                notification_type="student_role_reminder",
                target_date=target_date,
                student_id=slot["student_id"],
                recipient_label=f"{slot['name']} ({slot['register_number']})",
                message_text=text,
                actor=actor,
            )
            generated.append({"id": rec.id, "recipient": rec.recipient_label, "text": text})

    elif notification_type == "substitute_alerts":
        details = get_allocation_details(db, target_date)
        if not details:
            raise ValidationError(f"No confirmed allocation found for {target_date}.")
        sub_slots = [s for s in details["slots"] if s["role"].endswith("_sub")]
        for slot in sub_slots:
            role_label = ALLOCATION_ROLES.get(slot["role"], {}).get("label", slot["role"])
            text = build_substitute_notification(
                substitute_name=slot["name"],
                register_number=slot["register_number"],
                role_label=role_label,
                target_date=target_date,
            )
            rec = save_notification(
                db,
                notification_type="substitute_notification",
                target_date=target_date,
                student_id=slot["student_id"],
                recipient_label=f"{slot['name']} ({slot['register_number']})",
                message_text=text,
                actor=actor,
            )
            generated.append({"id": rec.id, "recipient": rec.recipient_label, "text": text})

    elif notification_type == "attendance_check":
        active = list_students(db, active_only=True)
        att_map = get_attendance_for_date(db, target_date)
        unmarked = sum(1 for s in active if s.id not in att_map)
        text = build_attendance_reminder(target_date, unmarked, len(active))
        notif_kind = "missing_attendance_warning" if unmarked > 0 else "attendance_completion_reminder"
        rec = save_notification(
            db,
            notification_type=notif_kind,
            target_date=target_date,
            recipient_label="Faculty / Class Coordinator",
            message_text=text,
            actor=actor,
        )
        generated.append({"id": rec.id, "recipient": rec.recipient_label, "text": text})
    else:
        raise ValidationError(f"Unknown notification type '{notification_type}'.")

    return generated


def send_via_whatsapp_business_api(recipient_phone: str, message_text: str) -> dict[str, Any]:
    """Send a message using an authorized WhatsApp Business Cloud API configuration."""
    if not settings.whatsapp_configured:
        return {
            "sent": False,
            "reason": (
                "WhatsApp Business API credentials are not configured in .env. "
                "Use Copy / Download WhatsApp-ready messages instead."
            ),
        }
    url = f"{settings.whatsapp_api_url.rstrip('/')}/{settings.whatsapp_phone_number_id}/messages"
    headers = {
        "Authorization": f"Bearer {settings.whatsapp_access_token}",
        "Content-Type": "application/json",
    }
    payload = {
        "messaging_product": "whatsapp",
        "to": recipient_phone.strip(),
        "type": "text",
        "text": {"body": message_text},
    }
    try:
        resp = httpx.post(url, headers=headers, json=payload, timeout=10.0)
        if resp.status_code in {200, 201}:
            return {"sent": True, "response": resp.json()}
        return {"sent": False, "reason": f"API error {resp.status_code}: {resp.text}"}
    except Exception as exc:
        logger.error("WhatsApp Business API request failed: %s", exc)
        return {"sent": False, "reason": str(exc)}
