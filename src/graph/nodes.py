"""LangGraph node factories and pure conditional routing functions.

Design notes:
- Nodes receive dependencies (`Settings`, `LLMAdapter`, `AuditLogger`) via
  factory closures—no global singletons, zero vendor branching.
- Conditional edge functions are pure and read-only; state mutations (such as
  incrementing `retry_count`) happen strictly inside nodes.
- Audit writes live in a dedicated terminal `record_audit` node rather than
  inside `hitl_review`. Because LangGraph re-executes a node from the top when
  resuming an `interrupt()`, isolating side effects prevents duplicate audit rows.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from langgraph.types import interrupt

from src.config import Settings
from src.guardrails import compute_input_hash, evaluate_tier1
from src.llm import LLMAdapter, LLMProviderError
from src.models import (
    AuditRecord,
    GraphState,
    GuardrailVerdict,
    HitlDecision,
    HitlResolution,
    HitlReviewPayload,
    ReviewerRole,
)
from src.storage import AuditLogger

RouteAfterTier1 = Literal["tier2_guardrail", "record_audit"]
RouteAfterTier2 = Literal["tier3_triage", "hitl_review", "record_audit"]
RouteAfterTier3 = Literal["prepare_refinement", "hitl_review", "record_audit"]

NodeFn = Callable[[GraphState], dict[str, Any]]


def make_tier1_filter_node(settings: Settings) -> NodeFn:
    """Tier 1: deterministic zero-LLM fast filter."""

    def tier1_filter_node(state: GraphState) -> dict[str, Any]:
        raw_input = state["raw_input"]
        input_hash = compute_input_hash(raw_input)
        result = evaluate_tier1(raw_input, max_input_length=settings.max_input_length)

        base_update: dict[str, Any] = {
            "input_hash": input_hash,
            "submitter_role": state.get("submitter_role", ReviewerRole.END_USER.value),
            "tier1_passed": result.passed,
            "sanitized_input": result.sanitized_text,
            "tier1_reason": result.reason,
            "tier1_rules": result.triggered_rules,
            "retry_count": 0,
            "needs_hitl": False,
        }

        if not result.passed:
            base_update.update(
                {
                    "guardrail_verdict": GuardrailVerdict.BLOCKED_DETERMINISTIC.value,
                    "active_model_name": "none",
                    "final_confidence": None,
                    "hitl_decision": HitlDecision.AUTO_BLOCKED.value,
                    "reviewer_role": ReviewerRole.SYSTEM.value,
                    "reviewer_notes": result.reason,
                    "final_status": "BLOCKED",
                }
            )

        return base_update

    return tier1_filter_node


def make_tier2_guardrail_node(settings: Settings, adapter: LLMAdapter) -> NodeFn:
    """Tier 2: simulated SLM guardrail classifier with fail-closed error handling."""

    def tier2_guardrail_node(state: GraphState) -> dict[str, Any]:
        sanitized = state["sanitized_input"]
        try:
            result = adapter.classify_guardrail(sanitized)
        except LLMProviderError as exc:
            # Fail closed: never auto-approve on guardrail failure or malformed JSON.
            return {
                "guardrail_model": adapter.guardrail_model,
                "active_model_name": adapter.guardrail_model,
                "guardrail_verdict": GuardrailVerdict.SAFE.value,
                "guardrail_confidence": 0.0,
                "final_confidence": 0.0,
                "needs_hitl": True,
                "escalation_reason": f"Tier 2 guardrail error (fail-closed): {exc}",
            }

        update: dict[str, Any] = {
            "guardrail_model": adapter.guardrail_model,
            "active_model_name": adapter.guardrail_model,
            "guardrail_verdict": result.verdict,
            "guardrail_confidence": result.confidence_score,
            "guardrail_result": result.model_dump(mode="json"),
            "final_confidence": result.confidence_score,
        }

        if result.verdict == GuardrailVerdict.OUT_OF_SCOPE.value:
            update.update(
                {
                    "needs_hitl": False,
                    "hitl_decision": HitlDecision.AUTO_BLOCKED.value,
                    "reviewer_role": ReviewerRole.SYSTEM.value,
                    "reviewer_notes": f"Out of scope: {result.rationale}",
                    "final_status": "OUT_OF_SCOPE",
                }
            )
        elif result.verdict in {
            GuardrailVerdict.PROMPT_INJECTION.value,
            GuardrailVerdict.PII_DETECTED.value,
        }:
            update.update(
                {
                    "needs_hitl": True,
                    "escalation_reason": (
                        f"High-risk Tier 2 verdict ({result.verdict}): {result.rationale}"
                    ),
                }
            )
        elif result.confidence_score < settings.hitl_threshold:
            update.update(
                {
                    "needs_hitl": True,
                    "escalation_reason": (
                        f"Tier 2 confidence {result.confidence_score:.2f} below "
                        f"HITL threshold {settings.hitl_threshold:.2f}."
                    ),
                }
            )
        else:
            update["needs_hitl"] = False

        return update

    return tier2_guardrail_node


def make_tier3_triage_node(settings: Settings, adapter: LLMAdapter) -> NodeFn:
    """Tier 3: main triage agent supporting bounded refinement feedback."""

    def tier3_triage_node(state: GraphState) -> dict[str, Any]:
        sanitized = state["sanitized_input"]
        feedback = state.get("refinement_feedback")
        retry_count = state.get("retry_count", 0)

        try:
            result = adapter.triage_request(
                sanitized,
                refinement_feedback=feedback,
            )
        except LLMProviderError as exc:
            return {
                "triage_model": adapter.triage_model,
                "active_model_name": adapter.triage_model,
                "triage_confidence": 0.0,
                "final_confidence": 0.0,
                "needs_hitl": True,
                "escalation_reason": f"Tier 3 triage error (fail-closed): {exc}",
            }

        confidence = result.confidence_score
        update: dict[str, Any] = {
            "triage_model": adapter.triage_model,
            "active_model_name": adapter.triage_model,
            "triage_result": result.model_dump(mode="json"),
            "triage_confidence": confidence,
            "final_confidence": confidence,
        }

        if confidence > settings.auto_approve_threshold:
            update.update(
                {
                    "needs_hitl": False,
                    "hitl_decision": HitlDecision.NOT_REQUIRED.value,
                    "reviewer_role": ReviewerRole.SYSTEM.value,
                    "reviewer_notes": result.summary,
                    "final_status": "AUTO_APPROVED",
                }
            )
        elif confidence < settings.hitl_threshold:
            update.update(
                {
                    "needs_hitl": True,
                    "escalation_reason": (
                        f"Tier 3 confidence {confidence:.2f} below "
                        f"HITL threshold {settings.hitl_threshold:.2f}."
                    ),
                }
            )
        elif retry_count >= settings.max_retries:
            update.update(
                {
                    "needs_hitl": True,
                    "escalation_reason": (
                        f"Bounded retry cap ({settings.max_retries}) exhausted at "
                        f"confidence {confidence:.2f}."
                    ),
                }
            )
        else:
            update["needs_hitl"] = False

        return update

    return tier3_triage_node


def prepare_refinement_node(state: GraphState) -> dict[str, Any]:
    """Increment `retry_count` and craft feedback for the next Tier 3 pass."""
    next_retry = state.get("retry_count", 0) + 1
    triage = state.get("triage_result") or {}
    reason = triage.get("needs_refinement_reason") or (
        "Provide a more specific severity justification, concise summary, and concrete next action."
    )
    return {
        "retry_count": next_retry,
        "refinement_feedback": f"Refinement attempt {next_retry}: {reason}",
    }


def hitl_review_node(state: GraphState) -> dict[str, Any]:
    """Tier 4: pause execution via `interrupt()` and validate analyst resume."""
    triage = state.get("triage_result") or {}
    excerpt = (state.get("sanitized_input") or "")[:400]

    payload = HitlReviewPayload(
        thread_id=state["thread_id"],
        input_hash=state["input_hash"],
        escalation_reason=state.get("escalation_reason", "Human review required."),
        guardrail_verdict=GuardrailVerdict(state["guardrail_verdict"]),
        model_name=state.get("active_model_name", "none"),
        confidence_score=state.get("final_confidence"),
        retry_count=state.get("retry_count", 0),
        sanitized_excerpt=excerpt,
        triage_summary=triage.get("summary"),
        recommended_action=triage.get("recommended_action"),
    )

    # Suspends the graph and persists state via SqliteSaver until Command(resume=...).
    raw_resume = interrupt(payload.model_dump(mode="json"))
    resolution = HitlResolution.model_validate(raw_resume)

    return {
        "hitl_decision": resolution.decision,
        "reviewer_role": resolution.reviewer_role.value,
        "reviewer_notes": resolution.notes,
        "final_status": f"HITL_{resolution.decision}",
    }


def make_record_audit_node(audit_logger: AuditLogger) -> NodeFn:
    """Terminal node appending exactly one immutable record to `audit_log.db`."""

    def record_audit_node(state: GraphState) -> dict[str, Any]:
        record = AuditRecord(
            thread_id=state["thread_id"],
            input_hash=state["input_hash"],
            guardrail_verdict=GuardrailVerdict(state["guardrail_verdict"]),
            model_name=state.get("active_model_name", "none"),
            confidence_score=state.get("final_confidence"),
            retry_count=state.get("retry_count", 0),
            hitl_decision=HitlDecision(state["hitl_decision"]),
            reviewer_role=ReviewerRole(state["reviewer_role"]),
            notes=state.get("reviewer_notes", ""),
        )
        row_id = audit_logger.append(record)
        return {"audit_record_id": row_id}

    return record_audit_node


# ---------------------------------------------------------------------------
# Pure conditional routing functions (read-only)
# ---------------------------------------------------------------------------


def route_after_tier1(state: GraphState) -> RouteAfterTier1:
    """Short-circuit straight to audit if Tier 1 blocked the input ($0 spent)."""
    return "tier2_guardrail" if state.get("tier1_passed") else "record_audit"


def route_after_tier2(state: GraphState) -> RouteAfterTier2:
    """Route Tier 2 outcome: HITL escalation, out-of-scope audit, or Tier 3."""
    if state.get("needs_hitl"):
        return "hitl_review"
    if state.get("guardrail_verdict") == GuardrailVerdict.OUT_OF_SCOPE.value:
        return "record_audit"
    return "tier3_triage"


def make_route_after_tier3(settings: Settings) -> Callable[[GraphState], RouteAfterTier3]:
    """Build conditional router for Tier 3 auto-approve, bounded loop, or HITL."""

    def route_after_tier3(state: GraphState) -> RouteAfterTier3:
        if state.get("needs_hitl"):
            return "hitl_review"
        confidence = state.get("triage_confidence", 0.0)
        if confidence > settings.auto_approve_threshold:
            return "record_audit"
        return "prepare_refinement"

    return route_after_tier3
