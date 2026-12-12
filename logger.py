"""Centralized thread-safe structured JSON-lines logging for ResearchFlow AI."""

from __future__ import annotations

import json
import logging
import re
import threading
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from config import Settings

LOGGER_NAME = "research_agent"
_SETUP_LOCK = threading.Lock()

_SECRET_PATTERNS = (
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE),
    re.compile(r"\bgsk_[A-Za-z0-9]{10,}\b"),
    re.compile(r"\btvly-[A-Za-z0-9\-_]{10,}\b"),
    re.compile(r"(api_key[\"']?\s*[:=]\s*[\"']?)[^\"'\s,}]+", re.IGNORECASE),
)


def sanitize_log_text(text: str | None, secrets: tuple[str, ...] = ()) -> str | None:
    """Mask known secrets and common API key/token patterns before logging."""
    if text is None:
        return None
    cleaned = str(text)
    for secret in secrets:
        if secret and secret in cleaned:
            cleaned = cleaned.replace(secret, "***")
    for pattern in _SECRET_PATTERNS:
        if pattern.groups:
            cleaned = pattern.sub(r"\1***", cleaned)
        else:
            cleaned = pattern.sub("***", cleaned)
    if len(cleaned) > 400:
        cleaned = cleaned[:397] + "..."
    return cleaned


class JsonLinesFormatter(logging.Formatter):
    """Format log records as single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
            "level": record.levelname,
            "event": getattr(record, "event", record.getMessage()),
        }
        optional_fields = (
            "session_id",
            "request_id",
            "node",
            "source",
            "status",
            "duration_ms",
            "result_count",
            "error_type",
            "error_message",
            "details",
        )
        for field in optional_fields:
            val = getattr(record, field, None)
            if val is not None:
                payload[field] = val
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(settings: Settings | None = None) -> logging.Logger:
    """Configure rotating file handlers idempotently without duplicating handlers."""
    log_dir = settings.log_dir if settings else Path("logs")
    level_name = settings.log_level if settings else "INFO"
    max_bytes = settings.log_max_bytes if settings else 5_242_880
    backup_count = settings.log_backup_count if settings else 3

    level = getattr(logging, level_name.upper(), logging.INFO)
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    app_log_path = (log_dir / "research_agent.log").resolve()
    err_log_path = (log_dir / "errors.log").resolve()
    config_signature = (str(app_log_path), str(err_log_path), level, max_bytes, backup_count)

    with _SETUP_LOCK:
        logger = logging.getLogger(LOGGER_NAME)
        if getattr(logger, "_rf_config_sig", None) == config_signature and logger.handlers:
            return logger

        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass

        logger.setLevel(level)
        logger.propagate = False

        formatter = JsonLinesFormatter()

        app_handler = RotatingFileHandler(
            app_log_path,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        app_handler.setLevel(level)
        app_handler.setFormatter(formatter)

        err_handler = RotatingFileHandler(
            err_log_path,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        err_handler.setLevel(logging.ERROR)
        err_handler.setFormatter(formatter)

        logger.addHandler(app_handler)
        logger.addHandler(err_handler)
        logger._rf_config_sig = config_signature  # type: ignore[attr-defined]
        return logger


def get_logger(settings: Settings | None = None) -> logging.Logger:
    """Return the configured logger, initializing it if needed."""
    logger = logging.getLogger(LOGGER_NAME)
    if not logger.handlers:
        return configure_logging(settings)
    return logger


def log_event(
    logger: logging.Logger,
    event: str,
    *,
    level: int = logging.INFO,
    session_id: str | None = None,
    request_id: str | None = None,
    node: str | None = None,
    source: str | None = None,
    status: str | None = None,
    duration_ms: float | None = None,
    result_count: int | None = None,
    error_type: str | None = None,
    error_message: str | None = None,
    details: dict[str, Any] | None = None,
    secrets: tuple[str, ...] = (),
) -> None:
    """Emit a structured JSON log record safely."""
    extra = {
        "event": event,
        "session_id": session_id,
        "request_id": request_id,
        "node": node,
        "source": source,
        "status": status,
        "duration_ms": round(float(duration_ms), 2) if duration_ms is not None else None,
        "result_count": result_count,
        "error_type": error_type,
        "error_message": sanitize_log_text(error_message, secrets=secrets),
        "details": details,
    }
    logger.log(level, event, extra=extra)


def read_log_records(
    log_path: Path,
    *,
    session_id: str | None = None,
    max_records: int = 200,
    tail_bytes: int = 262_144,
) -> list[dict[str, Any]]:
    """Read recent structured JSON log records from the tail of log_path.

    When session_id is provided, only records matching that session_id (or global
    system records without a session_id) are returned so sessions remain isolated.
    """
    log_path = Path(log_path)
    if not log_path.exists() or max_records <= 0:
        return []

    file_size = log_path.stat().st_size
    read_start = max(0, file_size - tail_bytes)
    with log_path.open("rb") as fh:
        if read_start > 0:
            fh.seek(read_start)
        raw = fh.read()

    lines = raw.decode("utf-8", errors="replace").splitlines()
    if read_start > 0 and lines:
        # First line may be partial if we seeked mid-line.
        lines = lines[1:]

    records: list[dict[str, Any]] = []
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        if session_id is not None:
            rec_sid = obj.get("session_id")
            if rec_sid is not None and rec_sid != session_id:
                continue
        records.append(obj)
        if len(records) >= max_records:
            break

    records.reverse()
    return records
