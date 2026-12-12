"""ResearchFlow AI — Streamlit Dashboard for the Multi-Source Research Agent."""

from __future__ import annotations

import logging
import queue
import time
import uuid
from typing import Any

import streamlit as st
from langchain_core.messages import HumanMessage

from config import Settings
from graph import build_graph
from logger import configure_logging, log_event
from ui.components import (
    inspect_archive_status,
    rebuild_archive_with_logging,
    render_logs_viewer,
    render_source_explorer,
    save_uploaded_archive_files,
)
from ui.monitoring import (
    RunMonitorState,
    drain_event_queue,
    render_graph_visualization,
    render_memory_dashboard,
    render_performance_dashboard,
    render_source_cards,
)
from ui.styles import CUSTOM_CSS, RESEARCHFLOW_SVG_LOGO

st.set_page_config(
    page_title="ResearchFlow AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

EXAMPLE_QUESTIONS = [
    "What is Retrieval-Augmented Generation (RAG) and when should it be used over fine-tuning?",
    "Compare LangGraph parallel fan-out/fan-in with sequential chains.",
    "ما هي مميزات وقيود البحث النصي باستخدام SQLite FTS5؟",
]

NAV_SECTIONS = ["Research", "Sources", "Memory", "Archive", "Logs"]


def _init_session_state(settings: Settings) -> None:
    if "initialized" in st.session_state:
        return

    logger = configure_logging(settings)
    thread_id = f"session-{uuid.uuid4().hex[:8]}"
    st.session_state.initialized = True
    st.session_state.thread_id = thread_id
    st.session_state.graph = build_graph(settings)
    st.session_state.chat_history = []
    st.session_state.latest_result = None
    st.session_state.latest_monitor = RunMonitorState()
    st.session_state.memory_info = {
        "estimated_tokens": 0,
        "summarized": False,
        "summarization_count": 0,
    }
    st.session_state.summary = ""
    st.session_state.message_count = 0
    st.session_state.nav_section = "Research"
    st.session_state.pending_prompt = None
    st.session_state.groq_verified = "Unverified"
    st.session_state.tavily_verified = "Unverified"
    st.session_state.upload_feedback = None
    st.session_state.index_feedback = None

    log_event(logger, "app_startup", session_id=thread_id, details={"mode": "streamlit"})
    log_event(logger, "conversation_created", session_id=thread_id)


def _reset_conversation(settings: Settings) -> None:
    logger = configure_logging(settings)
    new_thread_id = f"session-{uuid.uuid4().hex[:8]}"
    st.session_state.thread_id = new_thread_id
    st.session_state.chat_history = []
    st.session_state.latest_result = None
    st.session_state.latest_monitor = RunMonitorState()
    st.session_state.memory_info = {
        "estimated_tokens": 0,
        "summarized": False,
        "summarization_count": 0,
    }
    st.session_state.summary = ""
    st.session_state.message_count = 0
    st.session_state.pending_prompt = None
    log_event(logger, "conversation_reset", session_id=new_thread_id)


def _execute_research(prompt: str, settings: Settings) -> None:
    logger = configure_logging(settings)
    thread_id = st.session_state.thread_id
    request_id = f"req-{uuid.uuid4().hex[:8]}"
    event_queue: queue.Queue = queue.Queue()
    monitor = RunMonitorState(request_id=request_id)
    st.session_state.latest_monitor = monitor

    log_event(logger, "request_started", session_id=thread_id, request_id=request_id)
    st.session_state.chat_history.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        status_box = st.status("Running multi-source research...", expanded=True)
        with status_box:
            cards_placeholder = st.empty()
            graph_placeholder = st.empty()
            with cards_placeholder.container():
                render_source_cards(monitor)
            with graph_placeholder.container():
                render_graph_visualization(monitor)

        t0 = time.perf_counter()
        config = {
            "configurable": {
                "thread_id": thread_id,
                "request_id": request_id,
                "event_sink": event_queue,
            }
        }
        try:
            for _chunk in st.session_state.graph.stream(
                {
                    "messages": [HumanMessage(content=prompt)],
                    "question": prompt,
                    "request_id": request_id,
                },
                config=config,
                stream_mode="updates",
            ):
                if drain_event_queue(event_queue, monitor):
                    with cards_placeholder.container():
                        render_source_cards(monitor)
                    with graph_placeholder.container():
                        render_graph_visualization(monitor)

            drain_event_queue(event_queue, monitor)
            total_ms = (time.perf_counter() - t0) * 1000.0
            snapshot = st.session_state.graph.get_state(config)
            final_state: dict[str, Any] = dict(snapshot.values) if snapshot and snapshot.values else {}
            monitor.finalize_from_result(final_state, total_ms)

            with cards_placeholder.container():
                render_source_cards(monitor)
            with graph_placeholder.container():
                render_graph_visualization(monitor)

            status_box.update(
                label=f"Research completed in {total_ms / 1000.0:.2f}s",
                state="complete",
                expanded=False,
            )

            # Update verified API status from actual execution outcomes
            llm_st = (final_state.get("llm_result") or {}).get("status")
            web_st = (final_state.get("web_result") or {}).get("status")
            if llm_st == "ok":
                st.session_state.groq_verified = "Verified"
            elif llm_st == "error":
                st.session_state.groq_verified = "Error"
            if web_st in {"ok", "empty"}:
                st.session_state.tavily_verified = "Verified"
            elif web_st == "error":
                st.session_state.tavily_verified = "Error"

            answer = final_state.get("final_answer") or "Answer:\n(No answer produced.)"
            st.markdown(answer)

            st.session_state.chat_history.append({"role": "assistant", "content": answer})
            st.session_state.latest_result = final_state
            st.session_state.latest_monitor = monitor
            st.session_state.memory_info = final_state.get("memory_info") or {}
            st.session_state.summary = final_state.get("summary") or ""
            st.session_state.message_count = len(final_state.get("messages") or [])

            log_event(
                logger,
                "request_completed",
                session_id=thread_id,
                request_id=request_id,
                status="ok",
                duration_ms=total_ms,
            )
        except Exception as exc:
            total_ms = (time.perf_counter() - t0) * 1000.0
            log_event(
                logger,
                "unexpected_exception",
                level=logging.ERROR,
                session_id=thread_id,
                request_id=request_id,
                status="error",
                duration_ms=total_ms,
                error_type=exc.__class__.__name__,
                error_message=str(exc),
                secrets=(settings.groq_api_key, settings.tavily_api_key),
            )
            status_box.update(label="Research failed", state="error", expanded=True)
            err_notice = "An unexpected error occurred while running the research workflow. Check the Logs tab for sanitized details."
            st.error(err_notice)
            st.session_state.chat_history.append({"role": "assistant", "content": err_notice})


def _render_sidebar(settings: Settings, config_error: str | None) -> None:
    with st.sidebar:
        st.markdown(
            f'<div class="rf-brand">{RESEARCHFLOW_SVG_LOGO}'
            '<div><p class="rf-brand-title">ResearchFlow AI</p>'
            '<p class="rf-brand-sub">Multi-Source LangGraph Workspace</p></div></div>',
            unsafe_allow_html=True,
        )

        if st.button("New Conversation", use_container_width=True, type="primary"):
            _reset_conversation(settings)
            st.rerun()

        st.caption(f"Thread ID: `{st.session_state.thread_id}`")

        st.radio(
            "Navigation",
            NAV_SECTIONS,
            key="nav_section",
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("**Model & API Status**")
        st.caption(f"LLM Model: `{settings.llm_model or 'Not configured'}`")
        st.caption(
            f"Context Window: `{settings.model_context_tokens:,}`"
            if settings.model_context_tokens
            else "Context Window: `Not set`"
        )
        groq_cfg = "Configured" if settings.groq_api_key else "Missing"
        tavily_cfg = "Configured" if settings.tavily_api_key else "Missing"
        st.caption(f"Groq: `{groq_cfg}` ({st.session_state.groq_verified})")
        st.caption(f"Tavily: `{tavily_cfg}` ({st.session_state.tavily_verified})")
        if config_error:
            st.error(config_error)

        st.divider()
        st.markdown("**Memory Budget**")
        est = int(st.session_state.memory_info.get("estimated_tokens") or 0)
        budget = max(1, settings.memory_budget_tokens)
        st.progress(min(1.0, est / budget))
        st.caption(f"{est:,} / {budget:,} est. tokens (threshold {settings.memory_summary_threshold:,})")

        st.divider()
        st.markdown("**Local Archive**")
        arc_info = inspect_archive_status(settings.archive_dir, settings.archive_db)
        st.caption(
            f"Files: `{arc_info['file_count']}` · Indexed chunks: `{arc_info['indexed_chunks']}`"
        )

        uploaded = st.file_uploader(
            "Upload PDF / TXT / MD",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
            key="sidebar_archive_uploader",
        )
        if uploaded and st.button("Save Uploaded Files", use_container_width=True):
            res = save_uploaded_archive_files(
                uploaded,
                settings.archive_dir,
                settings.max_upload_size_mb,
                session_id=st.session_state.thread_id,
                settings=settings,
            )
            st.session_state.upload_feedback = res

        if st.button("Rebuild Archive Index", use_container_width=True):
            try:
                stats = rebuild_archive_with_logging(
                    settings, session_id=st.session_state.thread_id
                )
                st.session_state.index_feedback = (
                    "success",
                    f"Indexed {stats.files_indexed} file(s), {stats.chunks_indexed} chunk(s).",
                )
            except Exception as exc:
                st.session_state.index_feedback = ("error", f"Indexing failed: {exc}")

        if st.session_state.upload_feedback:
            fb = st.session_state.upload_feedback
            if fb["saved"]:
                st.success(f"Saved: {', '.join(fb['saved'])}")
            if fb["skipped_duplicates"]:
                st.warning(f"Skipped duplicates: {', '.join(fb['skipped_duplicates'])}")
            if fb["rejected"]:
                st.error(f"Rejected: {', '.join(fb['rejected'])}")

        if st.session_state.index_feedback:
            lvl, msg = st.session_state.index_feedback
            if lvl == "success":
                st.success(msg)
            else:
                st.error(msg)


def _render_archive_tab(settings: Settings) -> None:
    st.subheader("Archive Manager")
    st.caption(
        "Supports text-based PDF, TXT, and MD files using local SQLite FTS5 (BM25). "
        "Scanned/image-only PDFs are unsupported without external OCR. "
        "Documents are never sent in full to external APIs—only retrieved chunks within context limits."
    )
    info = inspect_archive_status(settings.archive_dir, settings.archive_db)
    c1, c2, c3 = st.columns(3)
    c1.metric("Archive Files", info["file_count"])
    c2.metric("Indexed Chunks", info["indexed_chunks"])
    c3.metric("Search Engine", "SQLite FTS5" if info["fts5_enabled"] else "Stdlib Fallback")

    if info["files"]:
        st.markdown("**Files in `archive/`**")
        for fname in info["files"]:
            st.markdown(f"- `{fname}`")
    else:
        st.info("No documents found in `archive/`. Upload PDF, TXT, or MD files in the sidebar.")


def main() -> None:
    settings = Settings.from_env()
    config_error: str | None = None
    try:
        settings.validate(require_live_credentials=True)
    except ValueError as exc:
        config_error = str(exc)

    _init_session_state(settings)
    _render_sidebar(settings, config_error)

    st.markdown(
        '<div class="rf-hero">'
        "<h1>ResearchFlow AI</h1>"
        "<p>Concurrent multi-source research across LLM knowledge, Tavily web search, "
        "and your local SQLite FTS5 document archive — with live LangGraph observability.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    section = st.session_state.nav_section

    if section == "Research":
        if not st.session_state.chat_history:
            st.markdown("**Suggested Research Questions**")
            q_cols = st.columns(len(EXAMPLE_QUESTIONS))
            for idx, (col, q_text) in enumerate(zip(q_cols, EXAMPLE_QUESTIONS)):
                if col.button(q_text, key=f"example_q_{idx}", use_container_width=True):
                    st.session_state.pending_prompt = q_text
                    st.rerun()

        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_prompt = st.chat_input(
            "Ask a research question in English or Arabic...",
            disabled=bool(config_error),
        )
        pending = st.session_state.pending_prompt
        if pending:
            st.session_state.pending_prompt = None
            user_prompt = pending

        if user_prompt:
            if config_error:
                st.error(f"Cannot run research: {config_error}")
            else:
                _execute_research(user_prompt.strip(), settings)

        st.divider()
        with st.expander("Research Monitoring Panel (Latest Execution)", expanded=True):
            mon_tab1, mon_tab2, mon_tab3 = st.tabs(
                ["Source Cards & Graph", "Performance", "Memory"]
            )
            with mon_tab1:
                render_source_cards(st.session_state.latest_monitor)
                st.markdown("**LangGraph Execution Flow**")
                render_graph_visualization(st.session_state.latest_monitor)
            with mon_tab2:
                render_performance_dashboard(st.session_state.latest_monitor)
            with mon_tab3:
                render_memory_dashboard(
                    settings,
                    st.session_state.memory_info,
                    st.session_state.summary,
                    st.session_state.message_count,
                )

    elif section == "Sources":
        render_source_explorer(st.session_state.latest_result)

    elif section == "Memory":
        render_memory_dashboard(
            settings,
            st.session_state.memory_info,
            st.session_state.summary,
            st.session_state.message_count,
        )

    elif section == "Archive":
        _render_archive_tab(settings)

    elif section == "Logs":
        render_logs_viewer(settings, st.session_state.thread_id)


if __name__ == "__main__":
    main()
