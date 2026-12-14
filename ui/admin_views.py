"""Streamlit Admin Panel views upgraded for GenRAG ingestion, benchmarking, and audit."""

from __future__ import annotations

import random
import string
import time
from pathlib import Path
from typing import Any

import streamlit as st
from streamlit_option_menu import option_menu

from api.deps import ServiceContainer
from genrag.evaluation.benchmark import (
    BenchmarkRunner,
    load_eval_summaries,
    save_eval_summary,
)
from genrag.evaluation.datasets import get_or_create_golden_dataset
from genrag.providers.llm import _run_sync
from genrag.retrieval.sparse import invalidate_bm25_cache
from genrag.security import audit_chain
from ui.persistence import (
    create_room,
    delete_room_db,
    get_admin_profile,
    get_room_student_counts,
    get_room_visits_data,
    load_admin_logins,
    load_rooms,
    load_student_analytics,
    load_uploads,
    load_users,
    record_upload,
    update_admin_profile,
)


def render_admin_panel(container: ServiceContainer, cookie_manager: Any) -> None:
    admin_email = st.session_state.get("username", "")
    is_super_admin = admin_email == "orbis.pvt.ltd@gmail.com"

    base_options = [
        "Manage Rooms",
        "Retrieval Quality (RAGAS)",
        "Security Audit Trail",
        "Student Analytics",
        "Room Reports",
        "Admin Profile",
    ]
    base_icons = [
        "house",
        "graph-up-arrow",
        "shield-check",
        "mortarboard",
        "bar-chart",
        "person",
    ]

    if is_super_admin:
        menu_options = [
            "Manage Rooms",
            "Retrieval Quality (RAGAS)",
            "Security Audit Trail",
            "Student Analytics",
            "Room Reports",
            "All Users",
            "All Uploads",
            "Admin Login History",
            "Admin Profile",
        ]
        menu_icons = [
            "house",
            "graph-up-arrow",
            "shield-check",
            "mortarboard",
            "bar-chart",
            "people",
            "cloud-upload",
            "clock-history",
            "person",
        ]
    else:
        menu_options = base_options
        menu_icons = base_icons

    with st.sidebar:
        menu = option_menu(
            "Admin Panel",
            menu_options,
            icons=menu_icons,
            menu_icon="cast",
            default_index=0,
        )

    if st.sidebar.button("Log out"):
        try:
            if cookie_manager:
                cookie_manager.delete("auth_username")
        except Exception:
            pass
        st.session_state.clear()
        st.rerun()

    if menu == "Manage Rooms":
        _render_manage_rooms(container, admin_email)
    elif menu == "Retrieval Quality (RAGAS)":
        _render_ragas_dashboard(container, admin_email)
    elif menu == "Security Audit Trail":
        _render_audit_trail()
    elif menu == "Student Analytics":
        _render_student_analytics(admin_email)
    elif menu == "All Users":
        st.title("User Management")
        users = load_users()
        st.table(users) if users else st.write("No users found.")
    elif menu == "All Uploads":
        st.title("Upload History")
        uploads = load_uploads()
        if uploads:
            st.table([{"Filename": u[0], "Size (Bytes)": u[2], "Date": u[3]} for u in uploads])
        else:
            st.write("No uploads found.")
    elif menu == "Admin Login History":
        st.title("Admin Login History")
        logins = load_admin_logins()
        st.table(logins) if logins else st.write("No admin logins found.")
    elif menu == "Admin Profile":
        st.title("Admin Profile")
        current_name = get_admin_profile(admin_email)
        with st.form("admin_profile_form"):
            name = st.text_input("Name", value=current_name)
            if st.form_submit_button("Update Profile"):
                update_admin_profile(admin_email, name)
                st.success("Profile updated!")
    elif menu == "Room Reports":
        st.title("Room Reports")
        st.subheader("Current Students in Rooms")
        counts = get_room_student_counts(admin_email)
        st.table(counts) if counts else st.write("No rooms found or no students joined.")
        st.subheader("Room Visiting Trends")
        timeframe = st.selectbox("Timeframe", ["Daily", "Weekly", "Monthly"])
        visits_df = get_room_visits_data(admin_email, timeframe)
        st.line_chart(visits_df) if not visits_df.empty else st.write("No visit data available yet.")


def _render_manage_rooms(container: ServiceContainer, admin_email: str) -> None:
    st.title("Manage Study Rooms (GenRAG)")
    st.write("Create rooms, upload materials (.pdf, .txt, .md, .docx), scan guardrails, and build hierarchical AI memory.")

    with st.expander("➕ Create a New Room", expanded=True):
        if "new_room_input" not in st.session_state:
            st.session_state["new_room_input"] = ""

        def _gen_code() -> None:
            st.session_state["new_room_input"] = "".join(
                random.choices(string.ascii_uppercase + string.digits, k=6)
            )

        col1, col2 = st.columns([3, 1])
        with col1:
            new_room_code = st.text_input("Room ID (e.g., DQZ4QX)", key="new_room_input")
        with col2:
            st.write("")
            st.write("")
            st.button("🎲 Generate Random ID", use_container_width=True, on_click=_gen_code)

        if st.button("Create Room", type="primary"):
            clean_code = new_room_code.strip().upper()
            if not clean_code:
                st.warning("Please enter a Room ID.")
            elif not clean_code.isalnum():
                st.warning("Room ID must contain letters and numbers only (e.g., DQZ4QX).")
            elif create_room(clean_code, admin_email):
                st.success(f"Room '{clean_code}' created successfully!")
            else:
                st.error("Room ID already exists.")

    st.markdown("---")
    rooms = load_rooms(admin_email=admin_email)
    if not rooms:
        st.info("No rooms created yet.")
        return

    selected_room = st.selectbox("Select Room to Manage", rooms)
    if not selected_room:
        return

    st.header(f"Room: {selected_room}")
    try:
        existing_files = container.blob_store.list_room_files(selected_room)
    except Exception as exc:
        st.error(f"Failed to load files: {exc}")
        existing_files = []

    def _rebuild_room(room_code: str, force: bool = True):
        pipeline = container.get_ingestion_pipeline()
        report = _run_sync(pipeline.ingest_room_from_blob_store(room_code=room_code, force=force))
        invalidate_bm25_cache(room_code)
        # Also keep legacy baseline index updated if possible for comparison
        try:
            import tempfile
            from rag_study_assistant import ingest as legacy_ingest

            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir)
                container.blob_store.download_all_room_files(room_code, tmp_path)
                if any(tmp_path.glob("*.pdf")) or any(tmp_path.glob("*.txt")):
                    legacy_ingest(study_dir=tmp_path, room_code=room_code)
        except Exception:
            pass
        return report

    if existing_files:
        st.subheader("Current Materials")
        for fname in existing_files:
            col1, col2 = st.columns([4, 1])
            col1.write(f"📄 {fname}")
            if col2.button("✕ Remove", key=f"del_{fname}"):
                container.blob_store.delete_room_file(selected_room, fname)
                container.vector_store.delete_document(selected_room, fname)
                invalidate_bm25_cache(selected_room)
                audit_chain.record_audit_event(
                    admin_email, "REMOVE_FILE", {"room_code": selected_room, "filename": fname}
                )
                st.rerun()

    docs_meta = container.vector_store.get_document_summaries(selected_room)
    if docs_meta:
        with st.expander(f"📑 Indexed Document Summaries ({len(docs_meta)} documents)"):
            for dm in docs_meta:
                st.markdown(f"**{dm.source}** ({dm.doc_type.upper()})")
                st.caption(dm.summary or "No summary")
                if dm.keywords:
                    st.caption("Keywords: " + ", ".join(dm.keywords[:8]))

    st.subheader("Upload New Materials")
    uploaded_files = st.file_uploader(
        "Upload PDF, TXT, Markdown, or DOCX files",
        type=["pdf", "txt", "md", "docx"],
        accept_multiple_files=True,
        key="admin_upload",
    )

    if st.button("Upload to Room", type="primary") and uploaded_files:
        with st.spinner("Uploading, scanning all formats for prompt injections, & indexing hierarchically..."):
            uploaded_names = []
            for f in uploaded_files:
                file_bytes = f.getvalue()
                container.blob_store.upload_room_file(selected_room, f.name, file_bytes)
                record_upload(f.name, f.name, len(file_bytes))
                uploaded_names.append(f.name)

            try:
                report = _rebuild_room(selected_room, force=False)
                if report.security_warnings:
                    flat_warns = [
                        f"[{src}] {w}"
                        for src, ws in report.security_warnings.items()
                        for w in ws[:2]
                    ]
                    st.warning("⚠️ Security Guardrail Notice:\n" + "\n".join(flat_warns[:5]))
                audit_chain.record_audit_event(
                    admin_email,
                    "UPLOAD_MATERIALS",
                    {"room_code": selected_room, "files": uploaded_names, "chunks": report.total_chunks},
                )
                st.success(
                    f"Indexed {report.files_processed} files ({report.parent_chunks} parent / {report.child_chunks} child chunks)."
                )
            except Exception as exc:
                st.warning(f"Uploaded files, indexing notice: {exc}")
            time.sleep(1.0)
            st.rerun()

    st.markdown("---")
    st.subheader("Build AI Memory")
    if st.button("Analyze & Rebuild Hierarchical Index", type="primary"):
        with st.spinner("Rebuilding GenRAG hierarchical index..."):
            try:
                report = _rebuild_room(selected_room, force=True)
                audit_chain.record_audit_event(
                    admin_email, "REBUILD_INDEX", {"room_code": selected_room, "chunks": report.total_chunks}
                )
                st.success(
                    f"Index rebuilt: {report.files_processed} files, {report.total_chunks} total chunks!"
                )
            except Exception as exc:
                st.warning(f"⚠️ {exc}")

    st.markdown("---")
    st.subheader("Danger Zone")
    if st.button(f"🗑️ Delete Room '{selected_room}'", type="primary"):
        with st.spinner("Deleting room..."):
            container.blob_store.delete_all_room_files(selected_room)
            container.vector_store.delete_room(selected_room)
            invalidate_bm25_cache(selected_room)
            delete_room_db(selected_room, actor=admin_email)
        st.success(f"Room '{selected_room}' deleted!")
        st.rerun()


def _render_ragas_dashboard(container: ServiceContainer, admin_email: str) -> None:
    st.title("🎯 Retrieval Quality & Benchmark Dashboard (RAGAS)")
    st.write(
        "Compares **Baseline RAG** vs **GenRAG (LangGraph Adaptive)** on the same golden Q&A dataset, "
        "measuring Faithfulness, Answer Relevancy, Context Precision, Context Recall, Latency, Tokens, and Cost."
    )
    rooms = load_rooms(admin_email=admin_email)
    if not rooms:
        st.info("No study rooms available to evaluate.")
        return

    col1, col2 = st.columns([2, 2])
    with col1:
        eval_room = st.selectbox("Select Study Room", rooms, key="ragas_eval_room")
    with col2:
        eval_mode = st.radio("Retrieval Mode", ["hybrid", "dense"], horizontal=True)

    if st.button("🚀 Run Baseline vs GenRAG Comparison", type="primary"):
        with st.spinner(f"Benchmarking room '{eval_room}' ({eval_mode})..."):
            try:
                orch = container.get_orchestrator()
                dataset = _run_sync(
                    get_or_create_golden_dataset(
                        room_code=eval_room,
                        vector_store=container.vector_store,
                        llm=orch.reasoning_llm,
                        count=4,
                    )
                )
                runner = BenchmarkRunner(
                    settings=container.settings,
                    orchestrator=orch,
                    vector_store=container.vector_store,
                    embedder=container.embedder,
                    llm=orch.llm,
                )
                report = _run_sync(
                    runner.compare_baseline_vs_genrag(
                        room_code=eval_room, dataset=dataset, mode=eval_mode
                    )
                )
                save_eval_summary(report.model_dump())
                audit_chain.record_audit_event(
                    admin_email,
                    "RUN_RAGAS_COMPARISON",
                    {
                        "room_code": eval_room,
                        "mode": eval_mode,
                        "genrag_score": report.genrag.overall_quality_score,
                        "baseline_score": report.baseline.overall_quality_score,
                    },
                )
                st.success("Comparison benchmark completed!")
            except Exception as exc:
                st.error(f"Evaluation failed: {exc}")

    st.markdown("---")
    history = load_eval_summaries(room_code=eval_room)
    if not history:
        st.info("No benchmark runs recorded yet for this room.")
        return

    latest = history[0]
    if "genrag" in latest and "baseline" in latest:
        g = latest["genrag"]
        b = latest["baseline"]
        d = latest.get("deltas", {})
        st.subheader("Latest GenRAG vs Baseline RAG Comparison")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Faithfulness", f"{(g.get('faithfulness') or 0)*100:.1f}%", delta=f"{(d.get('faithfulness') or 0)*100:+.1f}%")
        m2.metric("Answer Relevancy", f"{(g.get('answer_relevancy') or 0)*100:.1f}%", delta=f"{(d.get('answer_relevancy') or 0)*100:+.1f}%")
        m3.metric("Context Precision", f"{(g.get('context_precision') or 0)*100:.1f}%", delta=f"{(d.get('context_precision') or 0)*100:+.1f}%")
        m4.metric("Context Recall", f"{(g.get('context_recall') or 0)*100:.1f}%", delta=f"{(d.get('context_recall') or 0)*100:+.1f}%")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("GenRAG Avg E2E Latency", f"{g.get('avg_e2e_latency_ms', 0):.0f} ms")
        c2.metric("Baseline Avg E2E Latency", f"{b.get('avg_e2e_latency_ms', 0):.0f} ms")
        c3.metric("GenRAG Avg Tokens/Q", f"{g.get('avg_tokens_per_query', 0):.0f}")
        c4.metric("GenRAG Avg Cost/Q", f"${g.get('avg_cost_per_query_usd', 0):.6f}")
        st.caption(f"Metric Engine: `{g.get('metric_backend')}` | Timestamp: {latest.get('timestamp', '')[:19]}")


def _render_audit_trail() -> None:
    st.title("🛡️ Tamper-Evident Security Audit Trail")
    col1, col2 = st.columns([2, 1])
    with col1:
        if st.button("🔐 Verify Cryptographic Chain Integrity", type="primary"):
            ver = audit_chain.verify_chain_integrity()
            st.success(ver["message"]) if ver["is_valid"] else st.error(ver["message"])
    with col2:
        st.caption("Algorithm: SHA-256 Chained Hash Blocks")

    chain = audit_chain.get_audit_chain()
    if not chain:
        st.info("No audit events logged yet.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Chain Blocks", len(chain))
    c2.metric("Genesis Linked", "Yes")
    c3.metric("Latest Block #", chain[-1].get("index", 0))

    table_data = [
        {
            "Block #": b.get("index"),
            "Timestamp (UTC)": b.get("timestamp", "")[:19],
            "Actor": b.get("admin"),
            "Action": b.get("action"),
            "Details": str(b.get("details", ""))[:45],
            "SHA-256 Hash": b.get("hash", "")[:16] + "...",
        }
        for b in reversed(chain)
    ]
    st.table(table_data)


def _render_student_analytics(admin_email: str) -> None:
    import pandas as pd

    st.title("📊 Student Learning Analytics")
    rooms = load_rooms(admin_email=admin_email)
    selected_ana_room = st.selectbox("Filter by Room", ["All Rooms"] + rooms)
    room_filter = None if selected_ana_room == "All Rooms" else selected_ana_room
    analytics = load_student_analytics(room_code=room_filter)

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Student Questions", analytics["total_queries"])
    col2.metric("Frequent Core Topics", len(analytics["top_topics"]))
    col3.metric("Detected Weak Areas", len(analytics["repeated_inquiries"]))

    st.subheader("🔥 Top Asked Topics")
    if analytics["top_topics"]:
        df = pd.DataFrame(analytics["top_topics"], columns=["Topic / Keyword", "Frequency"])
        st.bar_chart(df.set_index("Topic / Keyword"))
    else:
        st.write("No student queries recorded yet.")

    if analytics["repeated_inquiries"]:
        st.subheader("⚠️ Repeated Inquiries (Weak Areas)")
        for req in analytics["repeated_inquiries"]:
            st.warning(f"📌 '{req}'")
