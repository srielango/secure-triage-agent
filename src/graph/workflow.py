"""`StateGraph` assembly, compilation with `SqliteSaver`, and pending-review lookup."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.config import Settings
from src.graph.nodes import (
    hitl_review_node,
    make_record_audit_node,
    make_route_after_tier3,
    make_tier1_filter_node,
    make_tier2_guardrail_node,
    make_tier3_triage_node,
    prepare_refinement_node,
    route_after_tier1,
    route_after_tier2,
)
from src.llm import LLMAdapter
from src.models import GraphState
from src.storage import AuditLogger


def build_workflow(
    settings: Settings,
    adapter: LLMAdapter,
    audit_logger: AuditLogger,
) -> StateGraph:
    """Construct the uncompiled 4-tier LangGraph `StateGraph`."""
    graph = StateGraph(GraphState)

    graph.add_node("tier1_filter", make_tier1_filter_node(settings))
    graph.add_node("tier2_guardrail", make_tier2_guardrail_node(settings, adapter))
    graph.add_node("tier3_triage", make_tier3_triage_node(settings, adapter))
    graph.add_node("prepare_refinement", prepare_refinement_node)
    graph.add_node("hitl_review", hitl_review_node)
    graph.add_node("record_audit", make_record_audit_node(audit_logger))

    graph.add_edge(START, "tier1_filter")
    graph.add_conditional_edges(
        "tier1_filter",
        route_after_tier1,
        {
            "tier2_guardrail": "tier2_guardrail",
            "record_audit": "record_audit",
        },
    )
    graph.add_conditional_edges(
        "tier2_guardrail",
        route_after_tier2,
        {
            "tier3_triage": "tier3_triage",
            "hitl_review": "hitl_review",
            "record_audit": "record_audit",
        },
    )
    graph.add_conditional_edges(
        "tier3_triage",
        make_route_after_tier3(settings),
        {
            "prepare_refinement": "prepare_refinement",
            "hitl_review": "hitl_review",
            "record_audit": "record_audit",
        },
    )
    graph.add_edge("prepare_refinement", "tier3_triage")
    graph.add_edge("hitl_review", "record_audit")
    graph.add_edge("record_audit", END)

    return graph


def compile_workflow(
    settings: Settings,
    adapter: LLMAdapter,
    audit_logger: AuditLogger,
    checkpointer: SqliteSaver,
) -> CompiledStateGraph:
    """Compile the workflow with durable SQLite checkpointing."""
    graph = build_workflow(settings, adapter, audit_logger)
    return graph.compile(checkpointer=checkpointer)


def list_pending_interrupts(
    compiled_graph: CompiledStateGraph,
    checkpointer: SqliteSaver,
) -> list[dict[str, Any]]:
    """Return unique threads currently paused at a Tier 4 HITL `interrupt()`."""
    # Materialize thread IDs first so `checkpointer.list()` exits and releases
    # its internal lock before `get_state()` acquires it (avoids self-deadlock).
    thread_ids: list[str] = []
    seen_threads: set[str] = set()
    for checkpoint_tuple in checkpointer.list(None):
        thread_id = checkpoint_tuple.config.get("configurable", {}).get("thread_id")
        if thread_id and thread_id not in seen_threads:
            seen_threads.add(thread_id)
            thread_ids.append(thread_id)

    pending: list[dict[str, Any]] = []
    for thread_id in thread_ids:
        state_snapshot = compiled_graph.get_state(
            {"configurable": {"thread_id": thread_id}}
        )
        if not state_snapshot.next:
            continue

        interrupts = [
            intr.value
            for task in state_snapshot.tasks
            for intr in getattr(task, "interrupts", ())
        ]
        if interrupts:
            pending.append(
                {
                    "thread_id": thread_id,
                    "next_nodes": list(state_snapshot.next),
                    "payload": interrupts[0],
                }
            )

    return pending
