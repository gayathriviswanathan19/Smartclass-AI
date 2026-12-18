"""Database package for SMARTCLASS AI."""

from database.connection import SessionLocal, engine, get_db, init_db
from database.models import (
    Allocation,
    AllocationSlot,
    Attendance,
    AuditLog,
    Base,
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

__all__ = [
    "Base",
    "engine",
    "SessionLocal",
    "get_db",
    "init_db",
    "User",
    "Student",
    "Attendance",
    "Allocation",
    "AllocationSlot",
    "Participation",
    "Document",
    "DocumentChunkMetadata",
    "Conversation",
    "Message",
    "Notification",
    "AuditLog",
    "Feedback",
    "SystemSetting",
]
