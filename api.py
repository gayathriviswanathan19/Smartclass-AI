"""Optional FastAPI REST service layer for SMARTCLASS AI."""

from __future__ import annotations

from datetime import date
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel

from config import settings
from core.allocator import simulate_allocation
from core.validation import AuthorizationError, StudentInput, ValidationError, require_role
from database.connection import SessionLocal, check_db_health, init_db
from database.models import User
from database.repository import (
    authenticate_user,
    create_student,
    get_allocation_details,
    get_attendance_history,
    list_students,
)
from rag.rag_pipeline import query_rag

init_db()

app = FastAPI(
    title="SMARTCLASS AI REST API",
    version="1.0.0",
    description="Optional REST API layer for classroom automation, allocations, and hybrid RAG.",
)
security = HTTPBasic()


def get_current_api_user(
    credentials: HTTPBasicCredentials = Depends(security),
) -> User:
    with SessionLocal() as db:
        user = authenticate_user(db, credentials.username, credentials.password)
        db.commit()
        if not user:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid credentials",
                headers={"WWW-Authenticate": "Basic"},
            )
        return user


class RAGQueryRequest(BaseModel):
    question: str
    category: Optional[str] = None
    top_k: int = 5


@app.get("/health")
def health():
    return {
        "status": "ok" if check_db_health() else "degraded",
        "gemini_configured": settings.has_gemini_key,
    }


@app.get("/api/students")
def api_list_students(
    active_only: bool = False,
    user: User = Depends(get_current_api_user),
):
    with SessionLocal() as db:
        students = list_students(db, active_only=active_only)
        if user.role == "Student" and user.linked_student_id:
            students = [s for s in students if s.id == user.linked_student_id]
        return [
            {
                "id": s.id,
                "register_number": s.register_number,
                "name": s.name,
                "department": s.department,
                "year": s.year,
                "section": s.section,
                "is_active": s.is_active,
            }
            for s in students
        ]


@app.post("/api/students", status_code=status.HTTP_201_CREATED)
def api_create_student(
    payload: StudentInput,
    user: User = Depends(get_current_api_user),
):
    with SessionLocal() as db:
        try:
            require_role(user, {"Admin", "Faculty"})
            stu = create_student(db, payload, user)
            db.commit()
            return {"id": stu.id, "register_number": stu.register_number, "name": stu.name}
        except AuthorizationError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))
        except ValidationError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


@app.get("/api/attendance/{target_date}")
def api_attendance(
    target_date: date,
    user: User = Depends(get_current_api_user),
):
    with SessionLocal() as db:
        require_role(user, {"Admin", "Faculty"})
        return get_attendance_history(db, start_date=target_date, end_date=target_date)


@app.get("/api/allocations/{target_date}")
def api_get_allocation(
    target_date: date,
    user: User = Depends(get_current_api_user),
):
    with SessionLocal() as db:
        details = get_allocation_details(db, target_date)
        if not details:
            raise HTTPException(status_code=404, detail="Allocation not found for date.")
        return details


@app.get("/api/allocations/simulate/{target_date}")
def api_simulate_allocation(
    target_date: date,
    rotation_mode: str = "forward",
    user: User = Depends(get_current_api_user),
):
    try:
        require_role(user, {"Admin", "Faculty"})
    except AuthorizationError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    with SessionLocal() as db:
        sim = simulate_allocation(db, target_date, rotation_mode)
        return {
            "target_date": str(sim.target_date),
            "rotation_mode": sim.rotation_mode,
            "is_valid": sim.is_valid,
            "conflicts": sim.conflicts,
            "warnings": sim.warnings,
            "projected_fairness_score": sim.projected_fairness_score,
            "slots": [s.__dict__ for s in sim.slots],
        }


@app.post("/api/rag/query")
def api_rag_query(
    payload: RAGQueryRequest,
    user: User = Depends(get_current_api_user),
):
    res = query_rag(
        payload.question,
        category_filter=payload.category,
        top_k=payload.top_k,
    )
    return {
        "answer": res.answer,
        "confidence": res.confidence,
        "has_reliable_context": res.has_reliable_context,
        "citations": [c.__dict__ for c in res.citations],
    }
