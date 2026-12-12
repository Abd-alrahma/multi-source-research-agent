"""Offline tests for execution monitoring, archive upload safety, and Streamlit AppTest."""

from __future__ import annotations

import queue
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import requests
from langchain_core.messages import HumanMessage
from streamlit.testing.v1 import AppTest

from config import Settings
from graph import build_graph
from ui.components import (
    inspect_archive_status,
    rebuild_archive_with_logging,
    sanitize_upload_filename,
    save_uploaded_archive_files,
)
from ui.monitoring import RunMonitorState, compute_parallel_metrics, drain_event_queue


def _ui_test_settings(tmp_dir: Path) -> Settings:
    return Settings(
        groq_api_key="gsk_testsecret12345",
        tavily_api_key="tvly-testsecret67890",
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
        archive_dir=tmp_dir / "archive",
        archive_db=tmp_dir / "data" / "archive.db",
        log_level="INFO",
        log_dir=tmp_dir / "logs",
        log_max_bytes=5242880,
        log_backup_count=3,
        log_content_enabled=False,
        ui_max_log_records=200,
        max_upload_size_mb=1,
    )


class _FakeUpload:
    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


class TestMonitoringAndComponents(unittest.TestCase):
    def test_streaming_event_sink_tracks_parallel_and_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _ui_test_settings(Path(tmp))

            def fake_llm_factory(**kwargs):
                def invoke(messages):
                    time.sleep(0.25)
                    return SimpleNamespace(content="Mocked LLM output.")

                return SimpleNamespace(invoke=invoke)

            def timeout_post(url, json=None, timeout=None):
                time.sleep(0.25)
                raise requests.Timeout("Tavily timed out")

            graph = build_graph(
                settings, llm_factory=fake_llm_factory, http_post=timeout_post
            )
            ev_q: queue.Queue = queue.Queue()
            monitor = RunMonitorState(request_id="req-stream-1")
            cfg = {
                "configurable": {
                    "thread_id": "ui-mon-1",
                    "request_id": "req-stream-1",
                    "event_sink": ev_q,
                }
            }

            t0 = time.perf_counter()
            for _ in graph.stream(
                {
                    "messages": [HumanMessage(content="Test streaming")],
                    "question": "Test streaming",
                    "request_id": "req-stream-1",
                },
                config=cfg,
                stream_mode="updates",
            ):
                drain_event_queue(ev_q, monitor)
            drain_event_queue(ev_q, monitor)
            total_ms = (time.perf_counter() - t0) * 1000.0
            final_state = dict(graph.get_state(cfg).values)
            monitor.finalize_from_result(final_state, total_ms)

            self.assertEqual(monitor.sources["llm_research"]["status"], "Completed")
            self.assertEqual(monitor.sources["web_search"]["status"], "Timeout")
            self.assertEqual(monitor.sources["archive_search"]["status"], "No Results")
            self.assertEqual(monitor.nodes["summarize_memory"]["status"], "Skipped")

            perf = compute_parallel_metrics(monitor)
            self.assertEqual(perf["successful_sources"], 2)
            self.assertEqual(perf["failed_sources"], 1)
            self.assertIsNotNone(perf["parallel_wall_ms"])
            self.assertIsNotNone(perf["sequential_estimate_ms"])
            self.assertGreater(perf["speedup_estimate"], 1.0)

    def test_upload_validation_duplicate_and_path_sanitization(self) -> None:
        self.assertEqual(sanitize_upload_filename("../../secret/notes.txt"), "notes.txt")

        with tempfile.TemporaryDirectory() as tmp:
            settings = _ui_test_settings(Path(tmp))
            settings.archive_dir.mkdir(parents=True, exist_ok=True)

            uploads = [
                _FakeUpload("guide.txt", b"SQLite FTS5 guide."),
                _FakeUpload("bad.exe", b"MZ"),
                _FakeUpload("huge.md", b"A" * (2 * 1024 * 1024)),
            ]
            res1 = save_uploaded_archive_files(
                uploads,
                settings.archive_dir,
                settings.max_upload_size_mb,
                session_id="s1",
                settings=settings,
            )
            self.assertEqual(res1["saved"], ["guide.txt"])
            self.assertEqual(len(res1["rejected"]), 2)

            # Duplicate upload must not overwrite existing file
            res2 = save_uploaded_archive_files(
                [_FakeUpload("guide.txt", b"Overwritten!")],
                settings.archive_dir,
                settings.max_upload_size_mb,
                session_id="s1",
                settings=settings,
            )
            self.assertEqual(res2["skipped_duplicates"], ["guide.txt"])
            self.assertEqual(
                (settings.archive_dir / "guide.txt").read_text(encoding="utf-8"),
                "SQLite FTS5 guide.",
            )

            stats = rebuild_archive_with_logging(settings, session_id="s1")
            self.assertEqual(stats.files_indexed, 1)
            status = inspect_archive_status(settings.archive_dir, settings.archive_db)
            self.assertEqual(status["file_count"], 1)
            self.assertEqual(status["indexed_chunks"], 1)


class TestStreamlitAppSmoke(unittest.TestCase):
    def test_app_renders_and_controls_do_not_trigger_research(self) -> None:
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        at = AppTest.from_file(str(app_path), default_timeout=15)
        at.run()
        self.assertFalse(at.exception)

        initial_tid = at.session_state["thread_id"]
        self.assertTrue(initial_tid.startswith("session-"))

        # Click "New Conversation" in sidebar -> thread_id changes cleanly
        new_conv_btn = next(
            b for b in at.sidebar.button if b.label == "New Conversation"
        )
        new_conv_btn.click().run()
        self.assertFalse(at.exception)
        self.assertNotEqual(at.session_state["thread_id"], initial_tid)

        # Switch navigation to Logs -> no crash and no research triggered
        at.sidebar.radio[0].set_value("Logs").run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["chat_history"], [])


if __name__ == "__main__":
    unittest.main()
