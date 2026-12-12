"""Offline unit tests for rolling summary memory, query rewriting, and thread isolation."""

from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage

from config import Settings
from graph import build_graph


def _memory_settings(
    *,
    budget: int = 1200,
    threshold: int = 400,
    keep_recent: int = 2,
) -> Settings:
    return Settings(
        groq_api_key="test-groq-key",
        tavily_api_key="",
        llm_model="test-model",
        model_context_tokens=4096,
        memory_budget_tokens=budget,
        memory_summary_threshold=threshold,
        keep_recent_messages=keep_recent,
        summary_target_tokens=200,
        max_web_results=3,
        max_archive_results=3,
        max_output_tokens=300,
        web_timeout_seconds=5,
        llm_timeout_seconds=5,
        archive_dir=Path("archive"),
        archive_db=Path("data/nonexistent_mem.db"),
    )


class TestMemoryAndQueryRewriting(unittest.TestCase):
    def test_follow_up_rewrites_standalone_query(self) -> None:
        seen_queries: list[str] = []

        def fake_llm_factory(**kwargs):
            def invoke(messages):
                sys_text = messages[0].content
                if "Rewrite the latest user question" in sys_text:
                    return SimpleNamespace(
                        content="Which is better for private documents: RAG or fine-tuning?"
                    )
                if "research background assistant" in sys_text:
                    seen_queries.append(messages[-1].content)
                    return SimpleNamespace(content="RAG is usually preferred for private docs.")
                return SimpleNamespace(content="RAG is better for private documents.")

            return SimpleNamespace(invoke=invoke)

        graph = build_graph(_memory_settings(threshold=5000), llm_factory=fake_llm_factory)
        cfg = {"configurable": {"thread_id": "followup-thread"}}

        graph.invoke(
            {
                "messages": [HumanMessage(content="Compare RAG and fine-tuning.")],
                "question": "Compare RAG and fine-tuning.",
            },
            config=cfg,
        )
        res2 = graph.invoke(
            {
                "messages": [HumanMessage(content="Which is better for private documents?")],
                "question": "Which is better for private documents?",
            },
            config=cfg,
        )

        self.assertEqual(
            res2["research_query"],
            "Which is better for private documents: RAG or fine-tuning?",
        )
        self.assertIn(
            "Which is better for private documents: RAG or fine-tuning?",
            seen_queries,
        )

    def test_summary_threshold_removes_old_messages_and_retains_latest(self) -> None:
        def fake_llm_factory(**kwargs):
            def invoke(messages):
                sys_text = messages[0].content
                if "summarize conversation history" in sys_text:
                    return SimpleNamespace(content="User asked about Python and SQLite.")
                if "Rewrite the latest user question" in sys_text:
                    return SimpleNamespace(content="How does FTS5 work?")
                if "research background assistant" in sys_text:
                    return SimpleNamespace(content="FTS5 is a full-text search module.")
                return SimpleNamespace(content="FTS5 indexes tokens for fast BM25 search.")

            return SimpleNamespace(invoke=invoke)

        graph = build_graph(
            _memory_settings(budget=2000, threshold=250, keep_recent=2),
            llm_factory=fake_llm_factory,
        )
        cfg = {"configurable": {"thread_id": "sum-thread"}}

        # Turn 1
        graph.invoke(
            {
                "messages": [HumanMessage(content="Tell me about Python and SQLite " * 5)],
                "question": "Tell me about Python and SQLite",
            },
            config=cfg,
        )
        # Turn 2
        graph.invoke(
            {
                "messages": [HumanMessage(content="Explain SQLite virtual tables " * 5)],
                "question": "Explain SQLite virtual tables",
            },
            config=cfg,
        )
        # Turn 3 -> should exceed threshold=250 and trigger summarization
        res3 = graph.invoke(
            {
                "messages": [HumanMessage(content="How does FTS5 work?")],
                "question": "How does FTS5 work?",
            },
            config=cfg,
        )

        self.assertTrue(res3["memory_info"]["summarized"])
        self.assertEqual(res3["summary"], "User asked about Python and SQLite.")
        # Old messages were removed; latest question and its answer are retained.
        contents = [m.content for m in res3["messages"]]
        self.assertIn("How does FTS5 work?", contents)
        self.assertLess(len(res3["messages"]), 6)

    def test_summarization_failure_preserves_history_and_warns(self) -> None:
        def fake_llm_factory(**kwargs):
            def invoke(messages):
                sys_text = messages[0].content
                if "summarize conversation history" in sys_text:
                    raise RuntimeError("Rate limited")
                if "Rewrite the latest user question" in sys_text:
                    return SimpleNamespace(content="Latest question?")
                if "research background assistant" in sys_text:
                    return SimpleNamespace(content="Background.")
                return SimpleNamespace(content="Answer.")

            return SimpleNamespace(invoke=invoke)

        graph = build_graph(
            _memory_settings(budget=2000, threshold=150, keep_recent=2),
            llm_factory=fake_llm_factory,
        )
        cfg = {"configurable": {"thread_id": "sum-fail-thread"}}

        graph.invoke(
            {
                "messages": [HumanMessage(content="First long message " * 6)],
                "question": "First long message",
            },
            config=cfg,
        )
        graph.invoke(
            {
                "messages": [HumanMessage(content="Second long message " * 6)],
                "question": "Second long message",
            },
            config=cfg,
        )
        res3 = graph.invoke(
            {
                "messages": [HumanMessage(content="Latest question?")],
                "question": "Latest question?",
            },
            config=cfg,
        )

        self.assertFalse(res3["memory_info"]["summarized"])
        self.assertIsNotNone(res3["memory_info"]["warning"])
        self.assertEqual(len(res3["messages"]), 6)

    def test_thread_isolation_and_no_duplicate_user_messages(self) -> None:
        def fake_llm_factory(**kwargs):
            def invoke(messages):
                sys_text = messages[0].content
                if "Rewrite the latest user question" in sys_text:
                    return SimpleNamespace(content=messages[-1].content)
                if "research background assistant" in sys_text:
                    return SimpleNamespace(content="Background.")
                return SimpleNamespace(content="Answer.")

            return SimpleNamespace(invoke=invoke)

        graph = build_graph(_memory_settings(threshold=5000), llm_factory=fake_llm_factory)

        res_a = graph.invoke(
            {"messages": [HumanMessage(content="Thread A Q1")], "question": "Thread A Q1"},
            config={"configurable": {"thread_id": "thread-a"}},
        )
        res_b = graph.invoke(
            {"messages": [HumanMessage(content="Thread B Q1")], "question": "Thread B Q1"},
            config={"configurable": {"thread_id": "thread-b"}},
        )

        a_texts = [m.content for m in res_a["messages"]]
        b_texts = [m.content for m in res_b["messages"]]
        self.assertIn("Thread A Q1", a_texts)
        self.assertNotIn("Thread B Q1", a_texts)
        self.assertIn("Thread B Q1", b_texts)
        self.assertNotIn("Thread A Q1", b_texts)
        # Exactly 1 HumanMessage and 1 AIMessage per single-turn thread
        self.assertEqual(sum(isinstance(m, HumanMessage) for m in res_a["messages"]), 1)
        self.assertEqual(sum(isinstance(m, AIMessage) for m in res_a["messages"]), 1)

    def test_repeated_turns_do_not_leak_stale_source_results(self) -> None:
        turn_calls = {"web": 0}

        def fake_llm_factory(**kwargs):
            def invoke(messages):
                sys_text = messages[0].content
                if "Rewrite the latest user question" in sys_text:
                    return SimpleNamespace(content=messages[-1].content)
                if "research background assistant" in sys_text:
                    return SimpleNamespace(content="Background.")
                return SimpleNamespace(content="Answer.")

            return SimpleNamespace(invoke=invoke)

        def fake_post(url, json=None, timeout=None):
            turn_calls["web"] += 1
            if turn_calls["web"] == 1:
                return SimpleNamespace(
                    status_code=200,
                    json=lambda: {
                        "results": [
                            {"title": "Turn1", "url": "https://t1.example.com", "content": "Turn 1 data"}
                        ]
                    },
                )
            return SimpleNamespace(status_code=200, json=lambda: {"results": []})

        settings = _memory_settings(threshold=5000)
        settings = Settings(**{**settings.__dict__, "tavily_api_key": "test-tavily"})
        graph = build_graph(settings, llm_factory=fake_llm_factory, http_post=fake_post)
        cfg = {"configurable": {"thread_id": "repeat-thread"}}

        res1 = graph.invoke(
            {"messages": [HumanMessage(content="Q1")], "question": "Q1"},
            config=cfg,
        )
        self.assertEqual(res1["web_result"]["status"], "ok")
        self.assertEqual(len(res1["evidence"]), 1)

        res2 = graph.invoke(
            {"messages": [HumanMessage(content="Q2")], "question": "Q2"},
            config=cfg,
        )
        self.assertEqual(res2["web_result"]["status"], "empty")
        self.assertEqual(res2["evidence"], [])
        self.assertEqual(sum(isinstance(m, HumanMessage) for m in res2["messages"]), 2)
        self.assertEqual(sum(isinstance(m, AIMessage) for m in res2["messages"]), 2)


if __name__ == "__main__":
    unittest.main()
