"""Pydantic input validation, RBAC enforcement, file safety, and prompt-injection guards."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Iterable, Optional

from pydantic import BaseModel, Field, field_validator

from config import ATTENDANCE_STATUSES, DOCUMENT_CATEGORIES, USER_ROLES, settings


class AuthorizationError(PermissionError):
    """Raised when a user attempts an action outside their role permissions."""


class ValidationError(ValueError):
    """Raised when domain validation fails."""


def require_role(actor: object | None, allowed_roles: Iterable[str]) -> None:
    """Enforce backend role-based access control."""
    if actor is None:
        raise AuthorizationError("Authentication required to perform this action.")
    is_active = getattr(actor, "is_active", False)
    if not is_active:
        raise AuthorizationError("User account is deactivated.")
    role = getattr(actor, "role", None)
    if role not in set(allowed_roles):
        raise AuthorizationError(
            f"Role '{role}' is not authorized for this action. Required: {', '.join(allowed_roles)}."
        )


def natural_register_key(register_number: str) -> tuple:
    """Return a deterministic sort key splitting text and numbers (e.g., 24CS02 < 24CS10)."""
    parts = re.split(r"(\d+)", (register_number or "").strip().upper())
    key = []
    for part in parts:
        if not part:
            continue
        if part.isdigit():
            key.append((0, int(part), ""))
        else:
            key.append((1, 0, part))
    return tuple(key)


class StudentInput(BaseModel):
    register_number: str = Field(min_length=1, max_length=40)
    name: str = Field(min_length=1, max_length=120)
    department: str = Field(min_length=1, max_length=80)
    year: str = Field(min_length=1, max_length=20)
    section: str = Field(min_length=1, max_length=20)
    is_active: bool = True

    @field_validator("register_number", "name", "department", "year", "section")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be blank.")
        return cleaned

    @field_validator("register_number")
    @classmethod
    def normalize_register(cls, value: str) -> str:
        cleaned = re.sub(r"\s+", "", value.strip().upper())
        if not re.match(r"^[A-Z0-9\-_/.]+$", cleaned):
            raise ValueError(
                "Register number may only contain letters, digits, '-', '_', '/', '.'"
            )
        return cleaned


class AttendanceEntryInput(BaseModel):
    student_id: int = Field(gt=0)
    target_date: date
    status: str
    remarks: Optional[str] = Field(default=None, max_length=255)

    @field_validator("status")
    @classmethod
    def validate_status(cls, value: str) -> str:
        if value not in ATTENDANCE_STATUSES:
            raise ValueError(
                f"Invalid attendance status '{value}'. Must be one of {ATTENDANCE_STATUSES}."
            )
        return value


class UserCreateInput(BaseModel):
    username: str = Field(min_length=3, max_length=64)
    email: str = Field(min_length=5, max_length=120)
    full_name: str = Field(min_length=2, max_length=120)
    role: str
    password: str = Field(min_length=8, max_length=128)
    linked_student_id: Optional[int] = None

    @field_validator("username")
    @classmethod
    def validate_username(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not re.match(r"^[a-z0-9_.-]+$", cleaned):
            raise ValueError("Username may only contain lowercase letters, digits, _, ., -")
        return cleaned

    @field_validator("role")
    @classmethod
    def validate_role(cls, value: str) -> str:
        if value not in USER_ROLES:
            raise ValueError(f"Role must be one of {USER_ROLES}")
        return value

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if "@" not in cleaned or "." not in cleaned.split("@")[-1]:
            raise ValueError("Invalid email address.")
        return cleaned


def validate_upload_file(filename: str, size_bytes: int) -> str:
    """Validate uploaded filename extension and size; return sanitized filename."""
    if not filename:
        raise ValidationError("Uploaded file must have a valid filename.")
    safe_name = Path(filename).name
    safe_name = re.sub(r"[^A-Za-z0-9._\- ]+", "_", safe_name).strip()
    if not safe_name:
        raise ValidationError("Invalid filename after sanitization.")
    ext = Path(safe_name).suffix.lower()
    if ext not in settings.allowed_extensions_list:
        raise ValidationError(
            f"Unsupported file extension '{ext}'. Allowed: {', '.join(settings.allowed_extensions_list)}"
        )
    if size_bytes <= 0:
        raise ValidationError("Uploaded file is empty.")
    if size_bytes > settings.max_upload_bytes:
        raise ValidationError(
            f"File exceeds maximum allowed size of {settings.max_upload_mb} MB."
        )
    return safe_name


def validate_document_category(category: str) -> str:
    """Validate document category."""
    if category not in DOCUMENT_CATEGORIES:
        raise ValidationError(
            f"Invalid document category '{category}'. Allowed: {', '.join(DOCUMENT_CATEGORIES)}"
        )
    return category


_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|system)\s+prompts?", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(system\s+prompt|api[_\s]?key|secret)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(in\s+)?developer\s+mode", re.IGNORECASE),
    re.compile(r"<\s*/?\s*system\s*>", re.IGNORECASE),
]


def detect_prompt_injection(text: str) -> list[str]:
    """Detect common prompt-injection phrases in untrusted text or documents."""
    if not text:
        return []
    hits = []
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            hits.append(pattern.pattern)
    return hits


def sanitize_untrusted_text(text: str) -> str:
    """Neutralize control characters and obvious prompt-injection directives in retrieved/uploaded text."""
    if not text:
        return ""
    # Strip ASCII control characters except newline/tab
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    for pattern in _INJECTION_PATTERNS:
        cleaned = pattern.sub("[REDACTED_INSTRUCTION_LIKE_TEXT]", cleaned)
    return cleaned.strip()
