"""Page 11: Advanced Admin Panel — RBAC, Users, AI/RAG Config, Audit Logs, Backup & Restore."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import USER_ROLES, settings
from core.validation import UserCreateInput
from database.connection import SessionLocal
from database.repository import (
    apply_data_retention,
    change_password,
    create_database_backup,
    create_user,
    get_system_settings,
    list_audit_logs,
    list_students,
    list_users,
    restore_database_backup,
    update_system_settings,
    update_user_status,
)
from rag.vector_store import ChromaVectorStore
from services.ui_helpers import render_hero, require_ui_roles

user = require_ui_roles({"Admin", "Faculty"})
is_admin = user.role == "Admin"

render_hero(
    "ADMINISTRATION & GOVERNANCE",
    "Admin Control Panel",
    "Manage role-based access control, AI/RAG parameters, vector store diagnostics, audit trails, and SQLite backups.",
)

tabs = st.tabs(
    [
        ":material/manage_accounts: Users & RBAC",
        ":material/tune: AI & RAG settings",
        ":material/database: Vector DB & backups",
        ":material/policy: Audit logs",
    ]
)

# Tab 1: Users & RBAC
with tabs[0]:
    if is_admin:
        with SessionLocal() as db:
            users_list = list_users(db, user)
            students = list_students(db)

        st.subheader("Registered accounts", anchor=False)
        st.dataframe(
            [
                {
                    "ID": u.id,
                    "Username": u.username,
                    "Full Name": u.full_name,
                    "Email": u.email,
                    "Role": u.role,
                    "Active": u.is_active,
                    "Last Login": str(u.last_login_at or "Never"),
                }
                for u in users_list
            ],
            hide_index=True,
            width="stretch",
        )

        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                st.subheader("Create user account", anchor=False)
                stu_opts = {"None": None}
                for s in students:
                    stu_opts[f"{s.register_number} — {s.name}"] = s.id

                with st.form("create_user_form"):
                    u_name = st.text_input("Username*")
                    u_email = st.text_input("Email*")
                    u_full = st.text_input("Full name*")
                    u_role = st.selectbox("Role", list(USER_ROLES))
                    u_pass = st.text_input("Password* (min 8 chars)", type="password")
                    u_stu = st.selectbox("Link student record (optional)", list(stu_opts.keys()))
                    u_sub = st.form_submit_button("Create user", type="primary", icon=":material/person_add:")

                if u_sub:
                    try:
                        payload = UserCreateInput(
                            username=u_name,
                            email=u_email,
                            full_name=u_full,
                            role=u_role,
                            password=u_pass,
                            linked_student_id=stu_opts[u_stu],
                        )
                        with SessionLocal() as db:
                            create_user(db, payload, user)
                            db.commit()
                        st.success(f"Created user `{payload.username}` ({payload.role}).")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not create user: {exc}")

        with c2:
            with st.container(border=True):
                st.subheader("Activate / deactivate & password reset", anchor=False)
                user_map = {f"{u.username} ({u.role})": u for u in users_list}
                sel_u_lbl = st.selectbox("Target account", list(user_map.keys()), key="adm_u_sel")
                sel_u = user_map[sel_u_lbl]

                new_status = not sel_u.is_active
                if st.button(
                    "Activate account" if new_status else "Deactivate account",
                    icon=":material/toggle_on:",
                ):
                    try:
                        with SessionLocal() as db:
                            update_user_status(db, sel_u.id, new_status, user)
                            db.commit()
                        st.success("Account status updated.")
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))

                new_pw = st.text_input("New password (min 8 chars)", type="password", key="adm_pw_reset")
                if st.button("Reset password", icon=":material/password:"):
                    try:
                        with SessionLocal() as db:
                            change_password(db, sel_u.id, new_pw, user)
                            db.commit()
                        st.success(f"Password updated for `{sel_u.username}`.")
                    except Exception as exc:
                        st.error(str(exc))
    else:
        st.info("User account creation & role administration is restricted to Admin accounts.")
        with st.container(border=True):
            st.subheader("Change your password", anchor=False)
            my_pw = st.text_input("New password (min 8 chars)", type="password", key="fac_pw")
            if st.button("Update my password", type="primary"):
                try:
                    with SessionLocal() as db:
                        change_password(db, user.id, my_pw, user)
                        db.commit()
                    st.success("Password updated.")
                except Exception as exc:
                    st.error(str(exc))

# Tab 2: AI & RAG Settings
with tabs[1]:
    with SessionLocal() as db:
        sys_cfg = get_system_settings(db)

    st.metric(
        "Gemini API status",
        "Configured" if settings.has_gemini_key else "Offline Fallback (Key Missing)",
        border=True,
    )

    if is_admin:
        with st.form("ai_rag_cfg_form"):
            c1, c2 = st.columns(2)
            chat_model = c1.text_input(
                "Gemini chat model",
                value=sys_cfg.get("gemini_chat_model", settings.gemini_chat_model),
            )
            emb_model = c2.text_input(
                "Gemini embedding model",
                value=sys_cfg.get("gemini_embedding_model", settings.gemini_embedding_model),
            )
            r1, r2, r3, r4 = st.columns(4)
            top_k = r1.number_input("RAG Top-K", 1, 20, int(sys_cfg.get("rag_top_k", settings.rag_top_k)))
            chunk_sz = r2.number_input("Chunk size", 200, 3000, int(sys_cfg.get("rag_chunk_size", settings.rag_chunk_size)))
            overlap = r3.number_input("Chunk overlap", 0, 500, int(sys_cfg.get("rag_chunk_overlap", settings.rag_chunk_overlap)))
            thresh = r4.number_input(
                "Relevance threshold",
                0.0,
                0.95,
                float(sys_cfg.get("rag_relevance_threshold", settings.rag_relevance_threshold)),
                step=0.05,
            )
            alpha = st.slider(
                "Hybrid search alpha (Dense weight)",
                0.0,
                1.0,
                float(sys_cfg.get("rag_hybrid_alpha", settings.rag_hybrid_alpha)),
                0.05,
            )
            ret_days = st.number_input(
                "Data retention window (days)",
                30,
                3650,
                int(sys_cfg.get("data_retention_days", settings.data_retention_days)),
            )
            saved = st.form_submit_button("Save settings", type="primary", icon=":material/save:")

        if saved:
            with SessionLocal() as db:
                update_system_settings(
                    db,
                    {
                        "gemini_chat_model": chat_model.strip(),
                        "gemini_embedding_model": emb_model.strip(),
                        "rag_top_k": str(top_k),
                        "rag_chunk_size": str(chunk_sz),
                        "rag_chunk_overlap": str(overlap),
                        "rag_relevance_threshold": str(thresh),
                        "rag_hybrid_alpha": str(alpha),
                        "data_retention_days": str(ret_days),
                    },
                    user,
                )
                db.commit()
            st.success("System settings saved persistently.")
    else:
        st.json(sys_cfg)

# Tab 3: Vector DB & Database Backup/Restore
with tabs[2]:
    vs = ChromaVectorStore()
    with st.container(horizontal=True):
        st.metric("ChromaDB collection", vs.collection_name, border=True)
        st.metric("Indexed vector chunks", vs.count(), border=True)
        st.metric("Database engine", "SQLite (WAL + FK)", border=True)

    if is_admin:
        b1, b2 = st.columns(2)
        with b1:
            with st.container(border=True):
                st.subheader("Database backup", anchor=False)
                if st.button("Create SQLite backup", type="primary", icon=":material/backup:"):
                    with SessionLocal() as db:
                        bp = create_database_backup(db, user)
                        db.commit()
                    st.session_state["latest_backup_bytes"] = bp.read_bytes()
                    st.session_state["latest_backup_name"] = bp.name
                    st.success(f"Created backup `{bp.name}`.")
                if "latest_backup_bytes" in st.session_state:
                    st.download_button(
                        "Download backup (.db)",
                        data=st.session_state["latest_backup_bytes"],
                        file_name=st.session_state["latest_backup_name"],
                        mime="application/octet-stream",
                        icon=":material/download:",
                    )

        with b2:
            with st.container(border=True):
                st.subheader("Restore & retention", anchor=False)
                up_db = st.file_uploader("Upload `.db` backup file", type=["db"], key="db_restore_up")
                if up_db is not None and st.button("Restore database", icon=":material/restore:"):
                    try:
                        with SessionLocal() as db:
                            restore_database_backup(db, up_db.getvalue(), up_db.name, user)
                        st.success("Database restored! Please refresh/restart session.")
                    except Exception as exc:
                        st.error(f"Restore failed: {exc}")

                if st.button("Run data retention cleanup", icon=":material/cleaning_services:"):
                    with SessionLocal() as db:
                        days = int(get_system_settings(db).get("data_retention_days", 365))
                        res = apply_data_retention(db, days, user)
                        db.commit()
                    st.success(f"Pruned {res['notifications_pruned']} expired notification(s).")

# Tab 4: Audit Logs
with tabs[3]:
    with SessionLocal() as db:
        logs = list_audit_logs(db, user, limit=250)
    if logs:
        df_logs = pd.DataFrame(
            [
                {
                    "Timestamp (UTC)": str(l.created_at),
                    "User": l.username,
                    "Role": l.user_role,
                    "Action": l.action,
                    "Entity": l.entity_type,
                    "Entity ID": l.entity_id or "-",
                    "Details": l.details_json or "{}",
                }
                for l in logs
            ]
        )
        st.dataframe(df_logs, hide_index=True, width="stretch")
    else:
        st.info("No audit logs recorded yet.")
