"""Isolated Pytest fixtures using temporary SQLite DB and ephemeral ChromaDB."""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from core.validation import StudentInput
from database.connection import hash_password, init_db
from database.models import Base, User
from database.repository import create_student


@pytest.fixture()
def db_session(tmp_path):
    """Create an isolated temporary SQLite database per test."""
    db_file = tmp_path / "test_smartclass.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    init_db(target_engine=engine, seed_admin=False)
    SessionMaker = sessionmaker(
        autocommit=False, autoflush=False, bind=engine, expire_on_commit=False
    )
    with SessionMaker() as session:
        yield session
    engine.dispose()


@pytest.fixture()
def admin_user(db_session) -> User:
    user = User(
        username="test_admin",
        email="admin@test.local",
        full_name="Test Admin",
        role="Admin",
        password_hash=hash_password("AdminPass123!"),
        is_active=True,
    )
    db_session.add(user)
    db_session.flush()
    return user


@pytest.fixture()
def faculty_user(db_session) -> User:
    user = User(
        username="test_faculty",
        email="faculty@test.local",
        full_name="Test Faculty",
        role="Faculty",
        password_hash=hash_password("FacultyPass123!"),
        is_active=True,
    )
    db_session.add(user)
    db_session.flush()
    return user


@pytest.fixture()
def student_user(db_session) -> User:
    user = User(
        username="test_student",
        email="student@test.local",
        full_name="Test Student",
        role="Student",
        password_hash=hash_password("StudentPass123!"),
        is_active=True,
    )
    db_session.add(user)
    db_session.flush()
    return user


@pytest.fixture()
def seeded_58_students(db_session, admin_user):
    """Seed an isolated test-only roster of 58 numbered test students."""
    students = []
    for i in range(1, 59):
        stu = create_student(
            db_session,
            StudentInput(
                register_number=f"TEST24CS{i:02d}",
                name=f"Test Student {i:02d}",
                department="CSE",
                year="II",
                section="A",
                is_active=True,
            ),
            admin_user,
        )
        students.append(stu)
    db_session.flush()
    return students
