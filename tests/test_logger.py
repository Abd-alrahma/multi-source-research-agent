"""Offline unit tests for structured rotating logging and privacy sanitization."""

from __future__ import annotations

import json
import logging
import tempfile
import threading
import unittest
from pathlib import Path

from config import Settings
from logger import configure_logging, log_event, read_log_records, sanitize_log_text


def _log_settings(log_dir: Path, max_bytes: int = 5242880, backup_count: int = 3) -> Settings:
    return Settings(
        groq_api_key="gsk_supersecretkey12345",
        tavily_api_key="tvly-supersecretkey67890",
        llm_model="test-model",
        model_context_tokens=8192,
        memory_budget_tokens=4000,
        memory_summary_threshold=3000,
        keep_recent_messages=6,
        summary_target_tokens=500,
        max_web_results=3,
        max_archive_results=3,
        max_output_tokens=800,
        web_timeout_seconds=5,
        llm_timeout_seconds=5,
        archive_dir=Path("archive"),
        archive_db=Path("data/archive.db"),
        log_level="INFO",
        log_dir=log_dir,
        log_max_bytes=max_bytes,
        log_backup_count=backup_count,
    )


class TestStructuredLogging(unittest.TestCase):
    def test_creates_log_files_and_does_not_duplicate_handlers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "logs"
            settings = _log_settings(log_dir)

            logger1 = configure_logging(settings)
            logger2 = configure_logging(settings)
            self.assertIs(logger1, logger2)
            self.assertEqual(len(logger1.handlers), 2)

            log_event(
                logger1,
                "node_completed",
                session_id="s1",
                request_id="r1",
                node="web_search",
                duration_ms=123.45,
                result_count=3,
            )
            log_event(
                logger1,
                "node_failed",
                level=logging.ERROR,
                session_id="s1",
                request_id="r1",
                node="web_search",
                error_type="Timeout",
                error_message="Failed with gsk_supersecretkey12345 and tvly-supersecretkey67890",
                secrets=(settings.groq_api_key, settings.tavily_api_key),
            )

            app_log = log_dir / "research_agent.log"
            err_log = log_dir / "errors.log"
            self.assertTrue(app_log.exists())
            self.assertTrue(err_log.exists())

            app_text = app_log.read_text(encoding="utf-8")
            err_text = err_log.read_text(encoding="utf-8")
            self.assertNotIn("gsk_supersecretkey12345", app_text)
            self.assertNotIn("tvly-supersecretkey67890", err_text)
            self.assertIn("***", err_text)

            for handler in list(logger1.handlers):
                logger1.removeHandler(handler)
                handler.close()

    def test_rotation_and_parallel_thread_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "logs"
            settings = _log_settings(log_dir, max_bytes=400, backup_count=2)
            logger = configure_logging(settings)

            def worker(idx: int) -> None:
                for j in range(5):
                    log_event(
                        logger,
                        "parallel_step",
                        session_id=f"s-{idx}",
                        request_id=f"r-{j}",
                        node="llm_research",
                    )

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            app_log = log_dir / "research_agent.log"
            rotated = log_dir / "research_agent.log.1"
            self.assertTrue(app_log.exists())
            self.assertTrue(rotated.exists())

            # Every line in current log must be valid JSON.
            for line in app_log.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    self.assertEqual(obj["event"], "parallel_step")

            for handler in list(logger.handlers):
                logger.removeHandler(handler)
                handler.close()

    def test_read_log_records_isolates_sessions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "logs"
            settings = _log_settings(log_dir)
            logger = configure_logging(settings)

            log_event(logger, "app_startup")
            log_event(logger, "request_started", session_id="session-A", request_id="r1")
            log_event(logger, "request_started", session_id="session-B", request_id="r2")

            recs_a = read_log_records(log_dir / "research_agent.log", session_id="session-A")
            sids_a = {r.get("session_id") for r in recs_a}
            self.assertIn("session-A", sids_a)
            self.assertNotIn("session-B", sids_a)

            for handler in list(logger.handlers):
                logger.removeHandler(handler)
                handler.close()

    def test_sanitize_log_text_masks_bearer(self) -> None:
        masked = sanitize_log_text("Authorization: Bearer abcdef123456")
        self.assertNotIn("abcdef123456", masked or "")
        self.assertIn("Bearer ***", masked or "")


if __name__ == "__main__":
    unittest.main()
