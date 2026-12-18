"""Centralized audit logging helper."""

from __future__ import annotations

import json
from typing import Any, Optional

from sqlalchemy.orm import Session

from database.models import AuditLog, User


def log_audit_event(
    db: Session,
    *,
    action: str,
    entity_type: str,
    entity_id: Optional[str] = None,
    details: Optional[dict[str, Any]] = None,
    actor: Optional[User] = None,
) -> AuditLog:
    """Persist an immutable audit log entry inside the active transaction."""
    entry = AuditLog(
        user_id=actor.id if actor else None,
        username=actor.username if actor else "system",
        user_role=actor.role if actor else "System",
        action=action,
        entity_type=entity_type,
        entity_id=str(entity_id) if entity_id is not None else None,
        details_json=json.dumps(details or {}, default=str, ensure_ascii=False),
    )
    db.add(entry)
    return entry
