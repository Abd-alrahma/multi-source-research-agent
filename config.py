"""Configuration loading and validation for the Multi-Source Research Agent."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def _parse_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}.") from exc


def _parse_optional_int(name: str) -> int | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}.") from exc


def _parse_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean (true/false), got {raw!r}.")


_VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    groq_api_key: str
    tavily_api_key: str
    llm_model: str
    model_context_tokens: int | None
    memory_budget_tokens: int
    memory_summary_threshold: int
    keep_recent_messages: int
    summary_target_tokens: int
    max_web_results: int
    max_archive_results: int
    max_output_tokens: int
    web_timeout_seconds: int
    llm_timeout_seconds: int
    archive_dir: Path
    archive_db: Path
    log_level: str = "INFO"
    log_dir: Path = Path("logs")
    log_max_bytes: int = 5242880
    log_backup_count: int = 3
    log_content_enabled: bool = False
    ui_max_log_records: int = 200
    max_upload_size_mb: int = 20

    @classmethod
    def from_env(cls, env_path: str | Path | None = None) -> Settings:
        """Load settings from .env (if present) and process environment."""
        load_dotenv(dotenv_path=env_path, override=False)
        return cls(
            groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
            tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip(),
            llm_model=os.getenv("LLM_MODEL", "").strip(),
            model_context_tokens=_parse_optional_int("MODEL_CONTEXT_TOKENS"),
            memory_budget_tokens=_parse_int("MEMORY_BUDGET_TOKENS", 4000),
            memory_summary_threshold=_parse_int("MEMORY_SUMMARY_THRESHOLD", 3000),
            keep_recent_messages=_parse_int("KEEP_RECENT_MESSAGES", 6),
            summary_target_tokens=_parse_int("SUMMARY_TARGET_TOKENS", 500),
            max_web_results=_parse_int("MAX_WEB_RESULTS", 3),
            max_archive_results=_parse_int("MAX_ARCHIVE_RESULTS", 3),
            max_output_tokens=_parse_int("MAX_OUTPUT_TOKENS", 800),
            web_timeout_seconds=_parse_int("WEB_TIMEOUT_SECONDS", 15),
            llm_timeout_seconds=_parse_int("LLM_TIMEOUT_SECONDS", 30),
            archive_dir=Path(os.getenv("ARCHIVE_DIR", "archive").strip() or "archive"),
            archive_db=Path(
                os.getenv("ARCHIVE_DB", "data/archive.db").strip() or "data/archive.db"
            ),
            log_level=(os.getenv("LOG_LEVEL", "INFO").strip() or "INFO").upper(),
            log_dir=Path(os.getenv("LOG_DIR", "logs").strip() or "logs"),
            log_max_bytes=_parse_int("LOG_MAX_BYTES", 5242880),
            log_backup_count=_parse_int("LOG_BACKUP_COUNT", 3),
            log_content_enabled=_parse_bool("LOG_CONTENT_ENABLED", False),
            ui_max_log_records=_parse_int("UI_MAX_LOG_RECORDS", 200),
            max_upload_size_mb=_parse_int("MAX_UPLOAD_SIZE_MB", 20),
        )

    def validate(self, require_live_credentials: bool = False) -> list[str]:
        """Validate numeric limits and optionally required live API settings.

        Returns a list of non-fatal warning strings; raises ValueError on invalid config.
        """
        if self.memory_budget_tokens <= 0:
            raise ValueError("MEMORY_BUDGET_TOKENS must be positive.")
        if self.memory_summary_threshold <= 0:
            raise ValueError("MEMORY_SUMMARY_THRESHOLD must be positive.")
        if self.memory_summary_threshold >= self.memory_budget_tokens:
            raise ValueError(
                "MEMORY_SUMMARY_THRESHOLD must be less than MEMORY_BUDGET_TOKENS."
            )
        if self.keep_recent_messages < 2:
            raise ValueError("KEEP_RECENT_MESSAGES must be at least 2.")
        if self.summary_target_tokens <= 0:
            raise ValueError("SUMMARY_TARGET_TOKENS must be positive.")
        if self.max_web_results <= 0:
            raise ValueError("MAX_WEB_RESULTS must be positive.")
        if self.max_archive_results <= 0:
            raise ValueError("MAX_ARCHIVE_RESULTS must be positive.")
        if self.max_output_tokens <= 0:
            raise ValueError("MAX_OUTPUT_TOKENS must be positive.")
        if self.web_timeout_seconds <= 0:
            raise ValueError("WEB_TIMEOUT_SECONDS must be positive.")
        if self.llm_timeout_seconds <= 0:
            raise ValueError("LLM_TIMEOUT_SECONDS must be positive.")
        if self.log_level not in _VALID_LOG_LEVELS:
            raise ValueError(
                f"LOG_LEVEL must be one of {sorted(_VALID_LOG_LEVELS)}, got {self.log_level!r}."
            )
        if self.log_max_bytes <= 0:
            raise ValueError("LOG_MAX_BYTES must be positive.")
        if self.log_backup_count < 0:
            raise ValueError("LOG_BACKUP_COUNT must be >= 0.")
        if self.ui_max_log_records <= 0:
            raise ValueError("UI_MAX_LOG_RECORDS must be positive.")
        if self.max_upload_size_mb <= 0:
            raise ValueError("MAX_UPLOAD_SIZE_MB must be positive.")

        if self.model_context_tokens is not None:
            if self.model_context_tokens <= 0:
                raise ValueError("MODEL_CONTEXT_TOKENS must be positive.")
            if self.memory_budget_tokens + self.max_output_tokens > self.model_context_tokens:
                raise ValueError(
                    "MEMORY_BUDGET_TOKENS + MAX_OUTPUT_TOKENS exceeds MODEL_CONTEXT_TOKENS."
                )

        warnings: list[str] = []
        if require_live_credentials:
            missing = []
            if not self.groq_api_key:
                missing.append("GROQ_API_KEY")
            if not self.llm_model:
                missing.append("LLM_MODEL")
            if self.model_context_tokens is None:
                missing.append("MODEL_CONTEXT_TOKENS")
            if missing:
                raise ValueError(
                    f"Missing required live configuration in .env: {', '.join(missing)}"
                )
            if not self.tavily_api_key:
                warnings.append(
                    "TAVILY_API_KEY is not set; web search will return an error status."
                )
        return warnings
