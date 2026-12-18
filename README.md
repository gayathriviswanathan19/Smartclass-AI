# SMARTCLASS AI
**Intelligent Classroom Management, Student Engagement & Automated Allocation System**

SMARTCLASS AI is a production-grade classroom automation platform combining deterministic fairness algorithms, SQLite + SQLAlchemy persistence, ChromaDB + BM25 Hybrid RAG, a LangGraph multi-agent assistant, Plotly analytics, and a modern Navy & White Streamlit SaaS interface.

---

## System Architecture

```text
SmartClass_AI/
├── app.py                   # Streamlit router, auth gate & st.navigation
├── api.py                   # Optional FastAPI REST service layer
├── config.py                # Pydantic settings (.env) & logging
├── database/                # SQLAlchemy ORM (13 normalized tables) & RBAC repository
├── core/                    # Deterministic allocator, fairness scoring, validation & audit
├── rag/                     # PyMuPDF/DOCX ingestion, chunking, ChromaDB, BM25+RRF, reranker
├── agents/                  # 5 specialized agents + LangGraph StateGraph orchestrator
├── services/                # Gemini service, chatbot memory, analytics, notifications, UI helpers
├── pages/                   # 11 Streamlit modules
├── assets/style.css         # Custom Navy & White SaaS styling
├── .streamlit/config.toml   # Light & Dark mode Navy theme tokens
└── tests/                   # Isolated Pytest suite (never modifies production DB)
```

### Key Architectural Guarantees
- **Zero Fake Student Data:** Production database starts with an empty student roster; administrators add or bulk-import real students (up to 58 active).
- **100% Deterministic Allocation:** News readers (Tamil Main/Sub, English Main/Sub) and Three-Minute Talk speakers (7 Main, 3 Backup) are assigned strictly by validated Python rotation & fairness algorithms—never by an LLM.
- **Strict Attendance Exclusion:** `Absent` and `On-Duty` students on the target date are automatically excluded, while remaining eligible for fair catch-up in subsequent allocations.
- **Backend RBAC Enforcement:** `Admin`, `Faculty`, and `Student` permissions are enforced inside `database/repository.py`, `core/allocator.py`, `rag/rag_pipeline.py`, and `api.py`.

---

## Windows VS Code Installation

1. Open the project folder in **VS Code** (`File -> Open Folder`).
2. Open a PowerShell terminal (`Ctrl + ~`) and create/activate a virtual environment (or use your Python 3.11+ interpreter):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
   *(Note: If Windows Smart App Control blocks SQLAlchemy Cython wheels on Python 3.14, install pure-Python SQLAlchemy: `pip install --no-binary sqlalchemy sqlalchemy==2.0.59`.)*

---

## `.env` Configuration

1. Copy `.env.example` to `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Edit `.env` and set:
   - `GEMINI_API_KEY`: Your Google Gemini API key from Google AI Studio.
   - `APP_SECRET_KEY`: A strong random string.
   - `DEFAULT_ADMIN_USERNAME` / `DEFAULT_ADMIN_PASSWORD`: Initial admin credentials (change after first login in **Admin settings**).

---

## Running the Application

### 1. Start the Streamlit Dashboard
```powershell
streamlit run app.py
```
Open the URL printed in the terminal (default `http://localhost:8501`).

### 2. Start the Optional FastAPI REST Service
```powershell
uvicorn api:app --host 127.0.0.1 --port 8000 --reload
```
Interactive Swagger docs are available at `http://127.0.0.1:8000/docs`.

#### Core REST Endpoints (HTTP Basic Auth)
- `GET /health` — Database & Gemini readiness status
- `GET /api/students` — List students (filtered by RBAC for Student accounts)
- `POST /api/students` — Add a student (Admin/Faculty)
- `GET /api/attendance/{YYYY-MM-DD}` — View date attendance (Admin/Faculty)
- `GET /api/allocations/{YYYY-MM-DD}` — Retrieve confirmed allocation & explainability
- `GET /api/allocations/simulate/{YYYY-MM-DD}?rotation_mode=forward` — Dry-run simulation
- `POST /api/rag/query` — Query Hybrid RAG knowledge base

---

## Running Automated Tests

```powershell
pytest -v
```

---

## Final Testing Checklist

1. **Authentication & RBAC:** Sign in as Admin, create Faculty and Student accounts, verify Student cannot modify records or access Admin Settings.
2. **Student Roster:** Add a student manually, test duplicate register number rejection, bulk-import CSV/Excel roster, inspect Student Profile & Timeline.
3. **Attendance:** Mark `Present`, `Absent`, and `On-Duty` for today; correct one record with a reason and verify `ATTENDANCE_CORRECTED` appears in Audit Logs.
4. **Allocation Engine:** Simulate Forward (`1 -> 58`) and Reverse (`58 -> 1`), verify Absent/On-Duty students are excluded, confirm 14 unique slots (1 Tamil Main, 1 English Main, 1 Tamil Sub, 1 English Sub, 7 Talk Main, 3 Talk Backup), test manual override with reason, and verify database persistence after app restart.
5. **RAG Knowledge Base:** Upload a PDF/TXT policy document, run a query in Search & Ask, verify source document + page citation, test unrelated query for no-answer refusal, and run RAG Evaluation.
6. **AI Assistant & Generators:** Ask SQL queries (*"Who is assigned Tamil news tomorrow?"*) and policy queries in AI Classroom Assistant; generate a bilingual 3-minute talk and a verified news reading script.
7. **Backup & Restore:** Create and download a `.db` backup from Admin Settings.
