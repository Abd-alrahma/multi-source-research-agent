"""State contracts for the Multi-Source Research Agent."""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class SourceResult(TypedDict):
    """Normalized output contract returned by each parallel research branch."""

    status: str  # "ok", "empty", or "error"
    items: list[dict]
    elapsed_ms: float
    error: str | None


class ResearchState(TypedDict, total=False):
    """Shared LangGraph state for a research conversation."""

    messages: Annotated[list[BaseMessage], add_messages]
    summary: str
    question: str
    research_query: str
    request_id: str
    llm_result: SourceResult
    web_result: SourceResult
    archive_result: SourceResult
    evidence: list[dict]
    final_answer: str
    memory_info: dict


def make_source_result(
    status: str,
    items: list[dict] | None = None,
    elapsed_ms: float = 0.0,
    error: str | None = None,
) -> SourceResult:
    """Create a normalized SourceResult dictionary."""
    return {
        "status": status,
        "items": items if items is not None else [],
        "elapsed_ms": round(float(elapsed_ms), 2),
        "error": error,
    }
