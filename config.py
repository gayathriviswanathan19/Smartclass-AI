"""Centralized configuration and logging setup for SMARTCLASS AI."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
BACKUP_DIR = DATA_DIR / "backups"
CHROMA_DIR = DATA_DIR / "chroma_db"

# Ensure core directories exist
for _directory in (DATA_DIR, UPLOAD_DIR, BACKUP_DIR, CHROMA_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

load_dotenv(BASE_DIR / ".env")


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Gemini AI
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_chat_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_CHAT_MODEL")
    gemini_embedding_model: str = Field(
        default="gemini-embedding-001", alias="GEMINI_EMBEDDING_MODEL"
    )

    # Persistence
    database_url: str = Field(
        default=f"sqlite:///{(DATA_DIR / 'smartclass.db').as_posix()}",
        alias="DATABASE_URL",
    )
    chroma_persist_dir: str = Field(
        default=str(CHROMA_DIR), alias="CHROMA_PERSIST_DIR"
    )
    chroma_collection_name: str = Field(
        default="smartclass_knowledge", alias="CHROMA_COLLECTION_NAME"
    )

    # Security & Auth
    app_secret_key: str = Field(
        default="smartclass-dev-secret-change-in-production",
        alias="APP_SECRET_KEY",
    )
    default_admin_username: str = Field(default="admin", alias="DEFAULT_ADMIN_USERNAME")
    default_admin_password: str = Field(
        default="ChangeMe@2026!", alias="DEFAULT_ADMIN_PASSWORD"
    )
    default_admin_email: str = Field(
        default="admin@smartclass.local", alias="DEFAULT_ADMIN_EMAIL"
    )

    # Upload & Retention
    max_upload_mb: int = Field(default=20, alias="MAX_UPLOAD_MB")
    allowed_upload_extensions: str = Field(
        default=".pdf,.docx,.txt,.md,.csv,.xlsx,.xls",
        alias="ALLOWED_UPLOAD_EXTENSIONS",
    )
    data_retention_days: int = Field(default=365, alias="DATA_RETENTION_DAYS")

    # RAG Configuration
    rag_top_k: int = Field(default=5, alias="RAG_TOP_K")
    rag_chunk_size: int = Field(default=900, alias="RAG_CHUNK_SIZE")
    rag_chunk_overlap: int = Field(default=150, alias="RAG_CHUNK_OVERLAP")
    rag_relevance_threshold: float = Field(default=0.25, alias="RAG_RELEVANCE_THRESHOLD")
    rag_hybrid_alpha: float = Field(default=0.65, alias="RAG_HYBRID_ALPHA")

    # FastAPI optional layer
    api_host: str = Field(default="127.0.0.1", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")

    # Optional WhatsApp Business Cloud API
    whatsapp_api_url: str = Field(default="", alias="WHATSAPP_API_URL")
    whatsapp_access_token: str = Field(default="", alias="WHATSAPP_ACCESS_TOKEN")
    whatsapp_phone_number_id: str = Field(default="", alias="WHATSAPP_PHONE_NUMBER_ID")

    # Logging
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    @property
    def allowed_extensions_list(self) -> List[str]:
        return [
            ext.strip().lower()
            for ext in self.allowed_upload_extensions.split(",")
            if ext.strip()
        ]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def has_gemini_key(self) -> bool:
        key = (self.gemini_api_key or "").strip()
        return bool(key) and key != "your_gemini_api_key_here"

    @property
    def whatsapp_configured(self) -> bool:
        return bool(
            self.whatsapp_api_url.strip()
            and self.whatsapp_access_token.strip()
            and self.whatsapp_phone_number_id.strip()
        )


settings = Settings()

# Class size target (58 students capacity)
TARGET_CLASS_SIZE = 58

# Allocation role schema (14 slots/day total)
ALLOCATION_ROLES = {
    "tamil_news_main": {"label": "Tamil News Reader (Main)", "count": 1, "category": "News"},
    "english_news_main": {"label": "English News Reader (Main)", "count": 1, "category": "News"},
    "tamil_news_sub": {"label": "Tamil News Substitute", "count": 1, "category": "News"},
    "english_news_sub": {"label": "English News Substitute", "count": 1, "category": "News"},
    "talk_main": {"label": "Three-Minute Talk Speaker (Main)", "count": 7, "category": "Talk"},
    "talk_sub": {"label": "Three-Minute Talk Backup", "count": 3, "category": "Talk"},
}

ATTENDANCE_STATUSES = ("Present", "Absent", "On-Duty")
USER_ROLES = ("Admin", "Faculty", "Student")
DOCUMENT_CATEGORIES = (
    "College Guidelines",
    "Class Timetable",
    "Attendance Policy",
    "Student Handbook",
    "Talk Guidelines",
    "News Article",
    "Subject Reference",
    "Classroom Announcement",
    "Allocation Report",
)


def configure_logging() -> logging.Logger:
    """Configure application-wide structured logging."""
    level_name = os.getenv("LOG_LEVEL", settings.log_level).upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger("smartclass")


logger = configure_logging()
