"""LangGraph StateGraph assembly for the Multi-Source Research Agent."""

from __future__ import annotations

from typing import Any, Callable

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from config import Settings
from nodes import make_all_nodes
from state import ResearchState


def build_graph(
    settings: Settings,
    *,
    llm_factory: Callable[..., Any] | None = None,
    http_post: Callable[..., Any] | None = None,
    nodes_override: dict[str, Callable[..., Any]] | None = None,
    checkpointer: Any | None = None,
):
    """Compile and return the Multi-Source Research Agent LangGraph."""
    nodes = make_all_nodes(
        settings,
        llm_factory=llm_factory,
        http_post=http_post,
    )
    if nodes_override:
        nodes.update(nodes_override)

    builder = StateGraph(ResearchState)
    for name in (
        "check_memory",
        "summarize_memory",
        "prepare_query",
        "llm_research",
        "web_search",
        "archive_search",
        "aggregate",
        "generate_answer",
        "update_history",
    ):
        builder.add_node(name, nodes[name])

    builder.add_edge(START, "check_memory")
    builder.add_conditional_edges(
        "check_memory",
        nodes["route_memory"],
        {
            "summarize": "summarize_memory",
            "continue": "prepare_query",
        },
    )
    builder.add_edge("summarize_memory", "prepare_query")
    for branch in ("llm_research", "web_search", "archive_search"):
        builder.add_edge("prepare_query", branch)
    builder.add_edge(["llm_research", "web_search", "archive_search"], "aggregate")
    builder.add_edge("aggregate", "generate_answer")
    builder.add_edge("generate_answer", "update_history")
    builder.add_edge("update_history", END)

    return builder.compile(checkpointer=checkpointer or InMemorySaver())
