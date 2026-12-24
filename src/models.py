"""Shared domain schemas (Pydantic) and LangGraph state contract (TypedDict).

Architectural note:
- Pydantic models enforce strict JSON validation at untrusted boundaries (LLM
  outputs, HITL resumes, and audit records).
- `GraphState` uses plain JSON-serializable primitives/dicts inside a
  `TypedDict` so LangGraph's `SqliteSaver` checkpointer can serialize and
  restore paused workflows reliably across CLI invocations.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field


class GuardrailVerdict(str, Enum):
    """Unified verdict space across Tier 1 (deterministic) and Tier 2 (SLM)."""

    BLOCKED_DETERMINISTIC = "BLOCKED_DETERMINISTIC"
    SAFE = "SAFE"
    PROMPT_INJECTION = "PROMPT_INJECTION"
    PII_DETECTED = "PII_DETECTED"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"


class HitlDecision(str, Enum):
    """Outcome recorded in the immutable audit ledger."""

    NOT_REQUIRED = "NOT_REQUIRED"
    AUTO_BLOCKED = "AUTO_BLOCKED"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class ReviewerRole(str, Enum):
    """Logical actor roles modeled in this CLI prototype."""

    SYSTEM = "system"
    END_USER = "end_user"
    SECURITY_ANALYST = "security_analyst"


class TriageCategory(str, Enum):
    """High-level categories assigned by the Tier 3 triage agent."""

    SECURITY_ALERT = "SECURITY_ALERT"
    ACCESS_REQUEST = "ACCESS_REQUEST"
    PHISHING_REPORT = "PHISHING_REPORT"
    POLICY_QUESTION = "POLICY_QUESTION"
    GENERAL_IT = "GENERAL_IT"
    OTHER = "OTHER"


class SeverityLevel(str, Enum):
    """Triage severity levels."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class Tier1Result(BaseModel):
    """Result from Tier 1 deterministic fast filter (zero LLM cost)."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    sanitized_text: str = ""
    reason: str = ""
    triggered_rules: list[str] = Field(default_factory=list)


class GuardrailResult(BaseModel):
    """Structured JSON verdict returned by the Tier 2 guardrail classifier."""

    model_config = ConfigDict(extra="forbid")

    verdict: Literal["SAFE", "PROMPT_INJECTION", "PII_DETECTED", "OUT_OF_SCOPE"]
    confidence_score: float = Field(ge=0.0, le=1.0)
    risk_flags: list[str] = Field(default_factory=list)
    rationale: str = Field(max_length=500)


class TriageResult(BaseModel):
    """Structured JSON output returned by the Tier 3 main triage agent."""

    model_config = ConfigDict(extra="forbid")

    category: TriageCategory
    severity: SeverityLevel
    summary: str = Field(max_length=600)
    recommended_action: str = Field(max_length=600)
    confidence_score: float = Field(ge=0.0, le=1.0)
    needs_refinement_reason: str | None = Field(default=None, max_length=300)


class HitlReviewPayload(BaseModel):
    """Context surfaced to the Security Analyst when a thread interrupts."""

    model_config = ConfigDict(extra="forbid")

    thread_id: str
    input_hash: str
    escalation_reason: str
    guardrail_verdict: GuardrailVerdict
    model_name: str
    confidence_score: float | None = Field(default=None, ge=0.0, le=1.0)
    retry_count: int = Field(ge=0)
    sanitized_excerpt: str = Field(max_length=400)
    triage_summary: str | None = None
    recommended_action: str | None = None


class HitlResolution(BaseModel):
    """Structured decision supplied when resuming an interrupted thread."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal["APPROVED", "REJECTED"]
    reviewer_role: ReviewerRole = ReviewerRole.SECURITY_ANALYST
    notes: str = Field(default="", max_length=500)


class AuditRecord(BaseModel):
    """Immutable decision lineage entry written to `audit_log.db`."""

    model_config = ConfigDict(extra="forbid")

    thread_id: str
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    input_hash: str
    guardrail_verdict: GuardrailVerdict
    model_name: str = "none"
    confidence_score: float | None = Field(default=None, ge=0.0, le=1.0)
    retry_count: int = Field(default=0, ge=0)
    hitl_decision: HitlDecision
    reviewer_role: ReviewerRole
    notes: str = Field(default="", max_length=1000)


class GraphState(TypedDict, total=False):
    """Mutable workflow state passed between LangGraph nodes.

    Each node returns only the subset of keys it updates; LangGraph merges
    those partial updates back into the checkpointed state.
    """

    # Request identity & submitter metadata (raw_input stays in transient/checkpoint state, never audit_log)
    thread_id: str
    raw_input: str
    input_hash: str
    submitter_role: str

    # Tier 1: Deterministic fast filter
    tier1_passed: bool
    sanitized_input: str
    tier1_reason: str
    tier1_rules: list[str]

    # Tier 2: SLM guardrail classification (serialized GuardrailResult dict)
    guardrail_verdict: str
    guardrail_confidence: float
    guardrail_result: dict[str, Any]
    guardrail_model: str

    # Tier 3: Main triage agent & bounded refinement loop
    triage_result: dict[str, Any]
    triage_confidence: float
    triage_model: str
    retry_count: int
    refinement_feedback: str

    # Tier 4: HITL escalation & terminal decision lineage
    needs_hitl: bool
    escalation_reason: str
    hitl_decision: str
    reviewer_role: str
    reviewer_notes: str
    final_status: str
    active_model_name: str
    final_confidence: float | None
    audit_record_id: int
