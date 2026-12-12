"""CLI entrypoint for the Multi-Source Research Agent."""

from __future__ import annotations

import argparse
import logging
import sys
import time
import uuid

from langchain_core.messages import HumanMessage

from archive import build_archive_index
from config import Settings
from graph import build_graph
from logger import configure_logging, log_event


def _format_source_status(label: str, result: dict, unit: str | None = None) -> str:
    status = str(result.get("status") or "empty").upper()
    elapsed_s = float(result.get("elapsed_ms") or 0.0) / 1000.0
    items = result.get("items") or []
    error = result.get("error")

    parts = [f"[{label}] {status}", f"{elapsed_s:.2f}s"]
    if status == "ERROR" and error:
        parts.append(str(error))
    elif unit is not None:
        parts.append(f"{len(items)} {unit}")
    return " | ".join(parts)


def run_index(settings: Settings) -> int:
    """Build or rebuild the local SQLite archive index."""
    logger = configure_logging(settings)
    settings.validate(require_live_credentials=False)
    log_event(logger, "archive_indexing_started", status="running")
    t0 = time.perf_counter()
    stats = build_archive_index(settings.archive_dir, settings.archive_db)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    log_event(
        logger,
        "archive_indexing_completed",
        status="ok",
        duration_ms=elapsed_ms,
        result_count=stats.chunks_indexed,
        details={"files_indexed": stats.files_indexed, "fts5": stats.fts5_enabled},
    )
    mode = "FTS5" if stats.fts5_enabled else "fallback"
    print(
        f"Indexed {stats.files_indexed} file(s), {stats.chunks_indexed} chunk(s) "
        f"into {stats.db_path} ({mode})."
    )
    return 0


def run_chat(settings: Settings) -> int:
    """Run the interactive CLI research loop."""
    logger = configure_logging(settings)
    log_event(logger, "app_startup", details={"mode": "cli"})
    try:
        warnings = settings.validate(require_live_credentials=True)
        log_event(logger, "config_validated", status="ok")
    except ValueError as exc:
        log_event(
            logger,
            "config_validated",
            level=logging.ERROR,
            status="error",
            error_type=exc.__class__.__name__,
            error_message=str(exc),
        )
        print(f"Configuration error: {exc}", file=sys.stderr)
        print(
            "Copy .env.example to .env and fill in GROQ_API_KEY, LLM_MODEL, "
            "MODEL_CONTEXT_TOKENS, and optionally TAVILY_API_KEY.",
            file=sys.stderr,
        )
        return 1

    for w in warnings:
        print(f"Warning: {w}")

    graph = build_graph(settings)
    session_num = 1
    thread_id = f"session-{session_num}"
    log_event(logger, "conversation_created", session_id=thread_id)
    print(
        f"Multi-Source Research Agent ready (thread: {thread_id}). "
        "Type /reset for a new thread or /exit to quit."
    )

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            return 0

        if not user_input:
            continue
        if user_input.lower() == "/exit":
            print("Exiting.")
            return 0
        if user_input.lower() == "/reset":
            session_num += 1
            thread_id = f"session-{session_num}"
            log_event(logger, "conversation_reset", session_id=thread_id)
            print(f"Started new conversation thread: {thread_id}")
            continue

        request_id = f"req-{uuid.uuid4().hex[:8]}"
        log_event(logger, "request_started", session_id=thread_id, request_id=request_id)
        t0 = time.perf_counter()
        result = graph.invoke(
            {
                "messages": [HumanMessage(content=user_input)],
                "question": user_input,
                "request_id": request_id,
            },
            config={"configurable": {"thread_id": thread_id, "request_id": request_id}},
        )
        total_elapsed = time.perf_counter() - t0
        log_event(
            logger,
            "request_completed",
            session_id=thread_id,
            request_id=request_id,
            status="ok",
            duration_ms=total_elapsed * 1000.0,
        )

        print(_format_source_status("LLM", result.get("llm_result") or {}))
        print(_format_source_status("WEB", result.get("web_result") or {}, "results"))
        print(_format_source_status("ARCHIVE", result.get("archive_result") or {}, "chunks"))

        mem = result.get("memory_info") or {}
        est_tokens = int(mem.get("estimated_tokens") or 0)
        summarized = "yes" if mem.get("summarized") else "no"
        print(f"[MEMORY] estimated tokens: {est_tokens} | summarized: {summarized}")
        if mem.get("warning"):
            print(f"[MEMORY WARNING] {mem['warning']}")

        print(result.get("final_answer") or "Answer:\n(No answer produced.)")
        print(f"Total elapsed: {total_elapsed:.2f}s")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-Source Research Agent CLI")
    parser.add_argument(
        "--index",
        action="store_true",
        help="Index local documents in ARCHIVE_DIR into SQLite before exiting.",
    )
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    if args.index:
        return run_index(settings)
    return run_chat(settings)


if __name__ == "__main__":
    raise SystemExit(main())
