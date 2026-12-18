"""SQLite + SQLAlchemy connection and controlled schema initialization."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Generator

import bcrypt
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from config import logger, settings
from database.models import Base, SystemSetting, User

_connect_args = (
    {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
)

engine: Engine = create_engine(
    settings.database_url,
    connect_args=_connect_args,
    future=True,
    pool_pre_ping=True,
)


@event.listens_for(engine, "connect")
def _set_sqlite_pragmas(dbapi_connection, connection_record) -> None:
    """Enable foreign keys and WAL mode on SQLite connections."""
    if settings.database_url.startswith("sqlite"):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.close()


SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
    expire_on_commit=False,
)


@contextmanager
def get_db() -> Generator[Session, None, None]:
    """Yield a transactional SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def hash_password(plain_password: str) -> str:
    """Hash a password securely using bcrypt."""
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(plain_password.encode("utf-8"), salt).decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    if not plain_password or not password_hash:
        return False
    try:
        return bcrypt.checkpw(
            plain_password.encode("utf-8"), password_hash.encode("utf-8")
        )
    except Exception:
        return False


def init_db(target_engine: Engine | None = None, seed_admin: bool = True) -> None:
    """Initialize database schema, default settings, and initial admin user if absent."""
    eng = target_engine or engine
    Base.metadata.create_all(bind=eng)

    if not seed_admin:
        return

    local_session_maker = sessionmaker(
        autocommit=False, autoflush=False, bind=eng, expire_on_commit=False
    )
    with local_session_maker() as db:
        admin_exists = db.query(User).filter(User.role == "Admin").first()
        if not admin_exists:
            admin_user = User(
                username=settings.default_admin_username,
                email=settings.default_admin_email,
                full_name="System Administrator",
                role="Admin",
                password_hash=hash_password(settings.default_admin_password),
                is_active=True,
            )
            db.add(admin_user)
            logger.info(
                "Seeded initial Admin user '%s'. Please change default password after first login.",
                settings.default_admin_username,
            )

        default_settings = {
            "gemini_chat_model": settings.gemini_chat_model,
            "gemini_embedding_model": settings.gemini_embedding_model,
            "rag_top_k": str(settings.rag_top_k),
            "rag_chunk_size": str(settings.rag_chunk_size),
            "rag_chunk_overlap": str(settings.rag_chunk_overlap),
            "rag_relevance_threshold": str(settings.rag_relevance_threshold),
            "rag_hybrid_alpha": str(settings.rag_hybrid_alpha),
            "data_retention_days": str(settings.data_retention_days),
        }
        for key, value in default_settings.items():
            existing = db.query(SystemSetting).filter(SystemSetting.key == key).first()
            if not existing:
                db.add(SystemSetting(key=key, value=value))

        db.commit()


def check_db_health() -> bool:
    """Verify database connectivity."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
