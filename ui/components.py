"""UI components for Archive Manager, Source Explorer, and Live Logs Viewer."""

from __future__ import annotations

import html
import json
import logging
import re
import sqlite3
from pathlib import Path
from typing import Any

import streamlit as st

from archive import SUPPORTED_EXTENSIONS, build_archive_index
from config import Settings
from logger import get_logger, log_event, read_log_records

_UNSAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._\-\u0600-\u06FF ]+")


def sanitize_upload_filename(raw_name: str) -> str:
    """Return a safe single-segment filename without directory traversal."""
    base = Path(raw_name).name.strip()
    cleaned = _UNSAFE_FILENAME_RE.sub("_", base).strip(". ")
    return cleaned or "uploaded_document"


def inspect_archive_status(archive_dir: Path, db_path: Path) -> dict[str, Any]:
    """Read archive directory and SQLite index metadata without rebuilding the index."""
    archive_dir = Path(archive_dir)
    db_path = Path(db_path)
    files = (
        sorted(
            p.name
            for p in archive_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if archive_dir.exists()
        else []
    )
    info: dict[str, Any] = {
        "files": files,
        "file_count": len(files),
        "db_exists": db_path.exists(),
        "indexed_chunks": 0,
        "fts5_enabled": False,
    }
    if not db_path.exists():
        return info

    conn = sqlite3.connect(str(db_path))
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        if "chunks_fts" in tables:
            info["fts5_enabled"] = True
            info["indexed_chunks"] = int(
                conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
            )
        elif "chunks_plain" in tables:
            info["indexed_chunks"] = int(
                conn.execute("SELECT COUNT(*) FROM chunks_plain").fetchone()[0]
            )
    except sqlite3.Error:
        pass
    finally:
        conn.close()
    return info


def save_uploaded_archive_files(
    uploaded_files: list[Any],
    archive_dir: Path,
    max_upload_size_mb: int,
    *,
    session_id: str | None = None,
    settings: Settings | None = None,
) -> dict[str, list[str]]:
    """Validate and save uploaded files safely into archive_dir without overwriting duplicates."""
    archive_dir = Path(archive_dir)
    archive_dir.mkdir(parents=True, exist_ok=True)
    max_bytes = max_upload_size_mb * 1024 * 1024
    logger = get_logger(settings)

    saved: list[str] = []
    skipped_duplicates: list[str] = []
    rejected: list[str] = []

    for uf in uploaded_files:
        raw_name = str(getattr(uf, "name", "") or "")
        safe_name = sanitize_upload_filename(raw_name)
        suffix = Path(safe_name).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            rejected.append(f"{raw_name} (unsupported extension)")
            continue

        data = uf.getvalue() if hasattr(uf, "getvalue") else uf.read()
        if len(data) > max_bytes:
            rejected.append(f"{safe_name} (exceeds {max_upload_size_mb} MB limit)")
            continue

        target = (archive_dir / safe_name).resolve()
        if target.parent != archive_dir.resolve():
            rejected.append(f"{raw_name} (unsafe path)")
            continue

        if target.exists():
            skipped_duplicates.append(safe_name)
            continue

        target.write_bytes(data)
        saved.append(safe_name)
        log_event(
            logger,
            "archive_file_uploaded",
            session_id=session_id,
            details={"filename": safe_name, "bytes": len(data)},
        )

    return {
        "saved": saved,
        "skipped_duplicates": skipped_duplicates,
        "rejected": rejected,
    }


def rebuild_archive_with_logging(
    settings: Settings, *, session_id: str | None = None
):
    """Rebuild SQLite archive index with structured logging."""
    logger = get_logger(settings)
    log_event(logger, "archive_indexing_started", session_id=session_id, status="running")
    stats = build_archive_index(settings.archive_dir, settings.archive_db)
    log_event(
        logger,
        "archive_indexing_completed",
        session_id=session_id,
        status="ok",
        result_count=stats.chunks_indexed,
        details={"files_indexed": stats.files_indexed, "fts5": stats.fts5_enabled},
    )
    return stats


def render_source_explorer(result: dict[str, Any] | None) -> None:
    """Render the dedicated Sources tab separated into LLM, Web, and Archive."""
    if not result:
        st.info("Run a research query to inspect retrieved sources.")
        return

    evidence = result.get("evidence") or []
    llm_items = (result.get("llm_result") or {}).get("items") or []
    web_items = [item for item in evidence if item.get("source") == "web"]
    archive_items = [item for item in evidence if item.get("source") == "archive"]

    t_web, t_arc, t_llm = st.tabs(["Web Sources", "Archive Sources", "LLM Knowledge"])

    with t_web:
        if not web_items:
            st.caption("No web sources were retrieved for the latest query.")
        for item in web_items:
            score = item.get("score")
            score_line = f" · Relevance score: `{score:.3f}`" if isinstance(score, (int, float)) else ""
            st.markdown(f"**[{item['id']}] {item.get('title', 'Untitled')}**{score_line}")
            if item.get("url"):
                st.markdown(f"[{item['url']}]({item['url']})")
            st.markdown(f'<div class="rf-bidi">{html.escape(item.get("text") or "")}</div>', unsafe_allow_html=True)
            st.divider()

    with t_arc:
        if not archive_items:
            st.caption("No local archive chunks matched the latest query.")
        for item in archive_items:
            page = item.get("page")
            page_str = f"Page {page}" if page is not None else "Text/Markdown document"
            st.markdown(f"**[{item['id']}] {item.get('filename', 'unknown')}** — {page_str}")
            st.markdown(f'<div class="rf-bidi">{html.escape(item.get("text") or "")}</div>', unsafe_allow_html=True)
            st.divider()

    with t_llm:
        st.warning(
            "Model-generated background knowledge only — NOT an independently verified external source."
        )
        if not llm_items:
            st.caption("No LLM background knowledge was returned for the latest query.")
        else:
            st.markdown(
                f'<div class="rf-bidi">{html.escape(llm_items[0].get("text") or "")}</div>',
                unsafe_allow_html=True,
            )


def render_logs_viewer(settings: Settings, current_session_id: str) -> None:
    """Render the Live Logs Viewer with session isolation, filters, and downloads."""
    log_path = Path(settings.log_dir) / "research_agent.log"

    col_r, col_d1, col_d2 = st.columns([1, 1.4, 1.4])
    with col_r:
        st.button("Refresh Logs", key="refresh_logs_btn", use_container_width=True)

    records = read_log_records(
        log_path,
        session_id=current_session_id,
        max_records=settings.ui_max_log_records,
    )

    levels = sorted({str(r.get("level") or "") for r in records if r.get("level")})
    nodes = sorted({str(r.get("node") or "") for r in records if r.get("node")})
    requests_ids = sorted({str(r.get("request_id") or "") for r in records if r.get("request_id")})

    f1, f2, f3, f4 = st.columns(4)
    sel_level = f1.selectbox("Level", ["All"] + levels, key="log_filter_level")
    sel_node = f2.selectbox("Node", ["All"] + nodes, key="log_filter_node")
    sel_req = f3.selectbox("Request ID", ["All"] + requests_ids, key="log_filter_req")
    search_txt = f4.text_input("Search", placeholder="event, error...", key="log_filter_text").strip().lower()

    filtered = []
    for rec in records:
        if sel_level != "All" and rec.get("level") != sel_level:
            continue
        if sel_node != "All" and rec.get("node") != sel_node:
            continue
        if sel_req != "All" and rec.get("request_id") != sel_req:
            continue
        if search_txt and search_txt not in json.dumps(rec, ensure_ascii=False).lower():
            continue
        filtered.append(rec)

    with col_d1:
        st.download_button(
            "Download Session Logs",
            data="\n".join(json.dumps(r, ensure_ascii=False) for r in records),
            file_name=f"{current_session_id}_logs.jsonl",
            mime="application/x-ndjson",
            use_container_width=True,
            disabled=not records,
        )
    with col_d2:
        st.download_button(
            "Download Filtered Logs",
            data="\n".join(json.dumps(r, ensure_ascii=False) for r in filtered),
            file_name=f"{current_session_id}_filtered_logs.jsonl",
            mime="application/x-ndjson",
            use_container_width=True,
            disabled=not filtered,
        )

    st.caption(
        f"Showing {len(filtered)} of {len(records)} recent records for session `{current_session_id}` "
        f"(limit {settings.ui_max_log_records})."
    )

    if not filtered:
        st.info("No matching log records found for this session.")
        return

    level_colors = {
        "ERROR": "#EF4444",
        "CRITICAL": "#EF4444",
        "WARNING": "#F59E0B",
        "INFO": "#22D3EE",
        "DEBUG": "#94A3B8",
    }
    lines_html = []
    for rec in reversed(filtered):
        lvl = str(rec.get("level") or "INFO")
        color = level_colors.get(lvl, "#F1F5F9")
        ts = html.escape(str(rec.get("timestamp") or ""))
        ev = html.escape(str(rec.get("event") or ""))
        node = html.escape(str(rec.get("node") or "-"))
        dur = f"{rec['duration_ms']}ms" if rec.get("duration_ms") is not None else "-"
        err = rec.get("error_message")
        err_part = f' <span style="color:#FCA5A5;">| err={html.escape(str(err))}</span>' if err else ""
        lines_html.append(
            f'<div class="rf-log-line">'
            f'<span style="color:#64748B;">{ts}</span> '
            f'<span style="color:{color};font-weight:700;">[{html.escape(lvl)}]</span> '
            f'<span style="color:#F1F5F9;">{ev}</span> '
            f'<span style="color:#94A3B8;">node={node} dur={html.escape(dur)}</span>'
            f"{err_part}</div>"
        )

    st.markdown(
        f'<div class="rf-logs-terminal">{"".join(lines_html)}</div>',
        unsafe_allow_html=True,
    )
