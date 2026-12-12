"""Execution monitoring, source cards, graph visualization, memory & performance views."""

from __future__ import annotations

import html
import queue
from dataclasses import dataclass, field
from typing import Any

import streamlit as st

from config import Settings

GRAPH_NODE_ORDER = (
    "check_memory",
    "summarize_memory",
    "prepare_query",
    "llm_research",
    "web_search",
    "archive_search",
    "aggregate",
    "generate_answer",
    "update_history",
)

NODE_LABELS = {
    "check_memory": "Check Memory",
    "summarize_memory": "Conditional Summarization",
    "prepare_query": "Prepare Query",
    "llm_research": "LLM Research",
    "web_search": "Web Search",
    "archive_search": "Archive Search",
    "aggregate": "Aggregate Results",
    "generate_answer": "Generate Answer",
    "update_history": "Update History",
}

SOURCE_CARDS_CONFIG = (
    ("llm_research", "LLM Knowledge", "llm_result"),
    ("web_search", "Web Research", "web_result"),
    ("archive_search", "Archive Research", "archive_result"),
)

_STATUS_BADGE = {
    "Idle": ("rf-badge-idle", "○"),
    "Pending": ("rf-badge-idle", "○"),
    "Running": ("rf-badge-running", "◌"),
    "Completed": ("rf-badge-completed", "●"),
    "No Results": ("rf-badge-empty", "◐"),
    "Skipped": ("rf-badge-skipped", "↷"),
    "Failed": ("rf-badge-failed", "✕"),
    "Timeout": ("rf-badge-failed", "⏱"),
}


@dataclass
class RunMonitorState:
    """In-memory snapshot of node and source lifecycle for a single request."""

    request_id: str = ""
    total_duration_ms: float | None = None
    nodes: dict[str, dict[str, Any]] = field(default_factory=dict)
    sources: dict[str, dict[str, Any]] = field(default_factory=dict)
    provider_usage: dict[str, int] | None = None

    def __post_init__(self) -> None:
        if not self.nodes:
            self.nodes = {
                name: {
                    "status": "Pending",
                    "start_perf": None,
                    "end_perf": None,
                    "start_utc": None,
                    "duration_ms": None,
                    "error": None,
                }
                for name in GRAPH_NODE_ORDER
            }
        if not self.sources:
            self.sources = {
                node_name: {
                    "label": label,
                    "status": "Idle",
                    "start_utc": None,
                    "start_perf": None,
                    "end_perf": None,
                    "duration_ms": None,
                    "result_count": None,
                    "error": None,
                }
                for node_name, label, _ in SOURCE_CARDS_CONFIG
            }

    def apply_event(self, ev: dict[str, Any]) -> None:
        node = ev.get("node")
        ev_type = ev.get("type")
        if not node or node not in self.nodes:
            return

        rec = self.nodes[node]
        if ev_type == "node_started":
            rec["status"] = "Running"
            rec["start_perf"] = ev.get("start_perf")
            rec["start_utc"] = ev.get("start_utc")
            if node in self.sources:
                self.sources[node]["status"] = "Running"
                self.sources[node]["start_utc"] = ev.get("start_utc")
                self.sources[node]["start_perf"] = ev.get("start_perf")
        elif ev_type in {"node_completed", "node_failed"}:
            rec["status"] = ev.get("status") or (
                "Failed" if ev_type == "node_failed" else "Completed"
            )
            rec["end_perf"] = ev.get("end_perf")
            rec["duration_ms"] = ev.get("duration_ms")
            rec["error"] = ev.get("error")
            if ev.get("provider_usage"):
                self.provider_usage = ev["provider_usage"]
            if node in self.sources:
                src = self.sources[node]
                src["status"] = ev.get("status") or rec["status"]
                src["end_perf"] = ev.get("end_perf")
                src["duration_ms"] = ev.get("duration_ms")
                src["result_count"] = ev.get("result_count")
                src["error"] = ev.get("error")

    def finalize_from_result(self, result: dict[str, Any], total_ms: float) -> None:
        self.total_duration_ms = round(total_ms, 2)
        if self.nodes["summarize_memory"]["status"] == "Pending":
            self.nodes["summarize_memory"]["status"] = "Skipped"
        for node_name, _, state_key in SOURCE_CARDS_CONFIG:
            res = result.get(state_key) or {}
            src = self.sources[node_name]
            if res.get("elapsed_ms") is not None and src["duration_ms"] is None:
                src["duration_ms"] = res.get("elapsed_ms")
            if res.get("error") and not src["error"]:
                src["error"] = res.get("error")
            if src["status"] in {"Idle", "Running"}:
                st_val = res.get("status")
                if st_val == "ok":
                    src["status"] = "Completed"
                elif st_val == "empty":
                    src["status"] = "No Results"
                elif st_val == "error":
                    err_str = str(res.get("error") or "").lower()
                    src["status"] = (
                        "Timeout"
                        if "timeout" in err_str or "timed out" in err_str
                        else "Failed"
                    )
            if src["result_count"] is None:
                src["result_count"] = len(res.get("items") or [])


def drain_event_queue(q: queue.Queue, monitor: RunMonitorState) -> bool:
    """Drain all pending events from q into monitor without blocking."""
    updated = False
    while True:
        try:
            ev = q.get_nowait()
        except queue.Empty:
            break
        monitor.apply_event(ev)
        updated = True
    return updated


def compute_parallel_metrics(monitor: RunMonitorState) -> dict[str, Any]:
    """Compute real parallel wall-clock duration and estimated sequential equivalent."""
    branch_nodes = ("llm_research", "web_search", "archive_search")
    durations: list[float] = []
    starts: list[float] = []
    ends: list[float] = []
    success_count = 0
    failed_count = 0

    for name in branch_nodes:
        src = monitor.sources.get(name) or {}
        dur = src.get("duration_ms")
        if dur is not None:
            durations.append(float(dur))
        if src.get("start_perf") is not None and src.get("end_perf") is not None:
            starts.append(float(src["start_perf"]))
            ends.append(float(src["end_perf"]))
        st_val = src.get("status")
        if st_val in {"Completed", "No Results"}:
            success_count += 1
        elif st_val in {"Failed", "Timeout"}:
            failed_count += 1

    seq_est_ms = sum(durations) if durations else None
    if len(starts) == 3 and len(ends) == 3:
        wall_ms = max(0.01, (max(ends) - min(starts)) * 1000.0)
    elif durations:
        wall_ms = max(durations)
    else:
        wall_ms = None

    speedup_est = (
        round(seq_est_ms / wall_ms, 2)
        if seq_est_ms is not None and wall_ms is not None and wall_ms > 0
        else None
    )
    return {
        "sequential_estimate_ms": round(seq_est_ms, 2) if seq_est_ms is not None else None,
        "parallel_wall_ms": round(wall_ms, 2) if wall_ms is not None else None,
        "speedup_estimate": speedup_est,
        "successful_sources": success_count,
        "failed_sources": failed_count,
        "archive_docs": int((monitor.sources["archive_search"].get("result_count")) or 0),
        "web_results": int((monitor.sources["web_search"].get("result_count")) or 0),
    }


def _badge_html(status: str) -> str:
    cls, icon = _STATUS_BADGE.get(status, ("rf-badge-idle", "○"))
    return f'<span class="rf-badge {cls}">{icon} {html.escape(status)}</span>'


def render_source_cards(monitor: RunMonitorState) -> None:
    """Render the 3 parallel research source cards side-by-side."""
    cols = st.columns(3)
    for col, (node_name, label, _) in zip(cols, SOURCE_CARDS_CONFIG):
        src = monitor.sources.get(node_name) or {}
        status = src.get("status") or "Idle"
        start_utc = src.get("start_utc") or "—"
        dur = src.get("duration_ms")
        dur_str = f"{dur / 1000.0:.2f}s" if dur is not None else "—"
        count = src.get("result_count")
        count_str = str(count) if count is not None else "—"
        err = src.get("error")

        err_html = (
            f'<div class="rf-error-box">{html.escape(str(err))}</div>' if err else ""
        )
        card_html = (
            '<div class="rf-card">'
            '  <div class="rf-card-header">'
            f'    <span class="rf-card-title">{html.escape(label)}</span>'
            f'    {_badge_html(status)}'
            "  </div>"
            '  <div class="rf-meta-row">'
            f"    <span>Start: {html.escape(str(start_utc))}</span>"
            f"    <span>Duration: {html.escape(dur_str)}</span>"
            f"    <span>Results: {html.escape(count_str)}</span>"
            "  </div>"
            f"  {err_html}"
            "</div>"
        )
        col.markdown(card_html, unsafe_allow_html=True)


def render_graph_visualization(monitor: RunMonitorState) -> None:
    """Render the live LangGraph topology with per-node status."""

    def _pill(node_key: str) -> str:
        rec = monitor.nodes.get(node_key) or {}
        status = rec.get("status") or "Pending"
        dur = rec.get("duration_ms")
        dur_str = f"{dur:.0f} ms" if dur is not None else ""
        return (
            '<div class="rf-node-pill">'
            f"<span>{html.escape(NODE_LABELS[node_key])}</span>"
            f"<span><small style='color:#94A3B8;margin-right:6px'>{html.escape(dur_str)}</small>"
            f"{_badge_html(status)}</span>"
            "</div>"
        )

    flow_html = (
        '<div class="rf-graph-flow">'
        f"{_pill('check_memory')}"
        f"{_pill('summarize_memory')}"
        f"{_pill('prepare_query')}"
        '<div class="rf-node-parallel">'
        f"{_pill('llm_research')}{_pill('web_search')}{_pill('archive_search')}"
        "</div>"
        f"{_pill('aggregate')}"
        f"{_pill('generate_answer')}"
        f"{_pill('update_history')}"
        "</div>"
    )
    st.markdown(flow_html, unsafe_allow_html=True)


def render_memory_dashboard(
    settings: Settings,
    memory_info: dict[str, Any],
    summary: str,
    message_count: int,
) -> None:
    """Render the dedicated Memory Dashboard."""
    est_tokens = int(memory_info.get("estimated_tokens") or 0)
    budget = settings.memory_budget_tokens
    threshold = settings.memory_summary_threshold
    pct = min(100.0, (est_tokens / budget) * 100.0) if budget > 0 else 0.0

    if est_tokens >= budget * 0.9:
        bar_color = "#EF4444"
        zone_label = "Critical / Approaching Budget"
    elif est_tokens >= threshold:
        bar_color = "#F59E0B"
        zone_label = "Approaching Summarization Threshold"
    else:
        bar_color = "#22C55E"
        zone_label = "Normal Usage"

    if memory_info.get("summarized"):
        st.info(
            "Older messages were compressed into the rolling summary to stay within the memory budget."
        )
    if memory_info.get("warning"):
        st.warning(str(memory_info["warning"]))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Model Context Window",
        f"{settings.model_context_tokens:,}" if settings.model_context_tokens else "Not set",
    )
    c2.metric("Configured Memory Budget", f"{budget:,} est. tokens")
    c3.metric("Estimated Memory Tokens", f"{est_tokens:,} ({pct:.1f}%)")
    c4.metric("Summarization Threshold", f"{threshold:,} est. tokens")

    st.markdown(
        f"**Memory Usage Status:** `{zone_label}`  \n"
        '<div class="rf-bar-track" style="margin:6px 0 12px 0;">'
        f'<div class="rf-bar-fill" style="width:{pct:.1f}%;background:{bar_color};"></div>'
        "</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        "Note: Memory tokens are conservative UTF-8 byte-based estimates, not exact provider tokenizer counts. "
        "The configured memory budget is a subset of the model context window."
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Retained Messages", message_count)
    m2.metric("Successful Summarizations", int(memory_info.get("summarization_count") or 0))
    m3.metric("Last Summarization", memory_info.get("last_summarized_at") or "None yet")

    before_tok = memory_info.get("tokens_before_summary")
    after_tok = memory_info.get("tokens_after_summary")
    if before_tok is not None and after_tok is not None:
        st.caption(
            f"Last compression: {before_tok:,} → {after_tok:,} estimated tokens."
        )

    provider_usage = memory_info.get("provider_usage")
    if isinstance(provider_usage, dict):
        st.caption(
            "Provider-reported usage (last LLM call): "
            f"input={provider_usage.get('input_tokens', 0):,}, "
            f"output={provider_usage.get('output_tokens', 0):,}, "
            f"total={provider_usage.get('total_tokens', 0):,} tokens."
        )

    with st.expander("Current Rolling Summary", expanded=bool(summary)):
        if summary:
            st.markdown(f'<div class="rf-bidi">{html.escape(summary)}</div>', unsafe_allow_html=True)
        else:
            st.caption("No rolling summary has been generated yet.")


def render_performance_dashboard(monitor: RunMonitorState) -> None:
    """Render actual execution durations, branch overlap timeline, and speedup estimate."""
    perf = compute_parallel_metrics(monitor)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Total Request Duration",
        f"{monitor.total_duration_ms / 1000.0:.2f}s"
        if monitor.total_duration_ms is not None
        else "—",
    )
    c2.metric(
        "Parallel Wall-Clock",
        f"{perf['parallel_wall_ms'] / 1000.0:.2f}s"
        if perf["parallel_wall_ms"] is not None
        else "—",
    )
    c3.metric(
        "Sequential Equivalent (Est.)",
        f"{perf['sequential_estimate_ms'] / 1000.0:.2f}s"
        if perf["sequential_estimate_ms"] is not None
        else "—",
    )
    c4.metric(
        "Parallel Speedup (Est.)",
        f"{perf['speedup_estimate']:.2f}x"
        if perf["speedup_estimate"] is not None
        else "—",
    )

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Successful Sources", perf["successful_sources"])
    s2.metric("Failed Sources", perf["failed_sources"])
    s3.metric("Retrieved Archive Chunks", perf["archive_docs"])
    s4.metric("Retrieved Web Results", perf["web_results"])

    st.caption(
        "Sequential equivalent and speedup are estimates derived from summing measured branch durations "
        "divided by measured parallel wall-clock duration (not separate sequential benchmark runs)."
    )

    # Horizontal duration bars for all executed nodes
    executed = [
        (NODE_LABELS[k], v.get("duration_ms") or 0.0, v.get("status") or "Pending")
        for k, v in monitor.nodes.items()
        if v.get("duration_ms") is not None
    ]
    if executed:
        max_dur = max(d for _, d, _ in executed) or 1.0
        st.markdown("**Node Execution Durations**")
        for label, dur, status in executed:
            width_pct = max(2.0, (dur / max_dur) * 100.0)
            color = "#EF4444" if status in {"Failed", "Timeout"} else "#6366F1"
            st.markdown(
                f'<div style="margin-bottom:8px;">'
                f'<div style="display:flex;justify-content:space-between;font-size:0.8rem;">'
                f"<span>{html.escape(label)}</span><span>{dur:.1f} ms</span></div>"
                f'<div class="rf-bar-track"><div class="rf-bar-fill" style="width:{width_pct:.1f}%;background:{color};"></div></div>'
                f"</div>",
                unsafe_allow_html=True,
            )

    # Branch overlap timeline using real start_perf / end_perf timestamps
    branch_spans = []
    for key, label, _ in SOURCE_CARDS_CONFIG:
        src = monitor.sources.get(key) or {}
        if src.get("start_perf") is not None and src.get("end_perf") is not None:
            branch_spans.append((label, float(src["start_perf"]), float(src["end_perf"]), src.get("status") or "Idle"))

    if branch_spans:
        min_t = min(s[1] for s in branch_spans)
        max_t = max(s[2] for s in branch_spans)
        span_total = max(0.001, max_t - min_t)
        st.markdown("**Parallel Branch Overlap Timeline (Measured Timestamps)**")
        for label, st_t, en_t, status in branch_spans:
            left_pct = ((st_t - min_t) / span_total) * 100.0
            width_pct = max(3.0, ((en_t - st_t) / span_total) * 100.0)
            color = "#EF4444" if status in {"Failed", "Timeout"} else "#22D3EE"
            st.markdown(
                f'<div style="margin-bottom:8px;">'
                f'<div style="display:flex;justify-content:space-between;font-size:0.8rem;">'
                f"<span>{html.escape(label)}</span>"
                f"<span>+{(st_t - min_t)*1000:.0f}ms → +{(en_t - min_t)*1000:.0f}ms</span></div>"
                f'<div class="rf-bar-track">'
                f'<div class="rf-bar-fill" style="margin-left:{left_pct:.1f}%;width:{min(100.0 - left_pct, width_pct):.1f}%;background:{color};"></div>'
                f"</div></div>",
                unsafe_allow_html=True,
            )
