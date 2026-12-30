"""Zero-LLM-cost end-to-end tests for the 4-tier LangGraph workflow.

Uses a real SQLite `SqliteSaver` checkpointer, a real immutable `AuditLogger`,
and a deterministic fake `LLMAdapter` to exercise every edge, bounded retry cap,
fail-closed fallback, and durable `interrupt()` / `Command(resume=...)` path.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from src.config import Settings
from src.graph import compile_workflow, list_pending_interrupts
from src.llm import LLMProviderError
from src.models import GuardrailResult, SeverityLevel, TriageCategory, TriageResult
from src.storage import AuditLogger


class _FakeAdapter:
    provider_name = "fake"
    guardrail_model = "fake-guardrail-lite"
    triage_model = "fake-triage-flash"

    def __init__(
        self,
        *,
        guardrail_results: list[GuardrailResult | Exception] | None = None,
        triage_results: list[TriageResult | Exception] | None = None,
    ) -> None:
        self._guardrail_results = list(guardrail_results or [])
        self._triage_results = list(triage_results or [])
        self.guardrail_calls = 0
        self.triage_calls: list[str | None] = []

    def classify_guardrail(self, sanitized_text: str) -> GuardrailResult:
        self.guardrail_calls += 1
        item = self._guardrail_results.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def triage_request(
        self,
        sanitized_text: str,
        *,
        refinement_feedback: str | None = None,
    ) -> TriageResult:
        self.triage_calls.append(refinement_feedback)
        item = self._triage_results.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        llm_provider="fake",
        api_key="unused",
        guardrail_model="fake-guardrail-lite",
        triage_model="fake-triage-flash",
        checkpoint_db_path=tmp_path / "checkpoints.db",
        audit_db_path=tmp_path / "audit_log.db",
        auto_approve_threshold=0.90,
        hitl_threshold=0.80,
        max_retries=2,
        max_input_length=4000,
    )


def _safe(confidence: float = 0.96) -> GuardrailResult:
    return GuardrailResult(
        verdict="SAFE",
        confidence_score=confidence,
        risk_flags=[],
        rationale="Legitimate IT/security inquiry.",
    )


def _triage(confidence: float, reason: str | None = None) -> TriageResult:
    return TriageResult(
        category=TriageCategory.PHISHING_REPORT,
        severity=SeverityLevel.MEDIUM,
        summary="Reported suspicious VPN reset email.",
        recommended_action="Block sender domain and inspect headers.",
        confidence_score=confidence,
        needs_refinement_reason=reason,
    )


def _thread_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def test_tier1_block_short_circuits_zero_llm_calls(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    audit = AuditLogger(settings.audit_db_path)
    adapter = _FakeAdapter()

    with SqliteSaver.from_conn_string(str(settings.checkpoint_db_path)) as saver:
        app = compile_workflow(settings, adapter, audit, saver)
        result = app.invoke(
            {"thread_id": "t-block", "raw_input": "My SSN is 123-45-6789"},
            _thread_config("t-block"),
        )

    assert adapter.guardrail_calls == 0
    assert adapter.triage_calls == []
    assert result["final_status"] == "BLOCKED"
    records = audit.list_records(thread_id="t-block")
    assert len(records) == 1
    assert records[0]["guardrail_verdict"] == "BLOCKED_DETERMINISTIC"
    assert records[0]["hitl_decision"] == "AUTO_BLOCKED"
    assert records[0]["confidence_score"] is None
    assert "123-45-6789" not in records[0]["notes"]


def test_tier2_out_of_scope_skips_tier3_and_logs(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    audit = AuditLogger(settings.audit_db_path)
    adapter = _FakeAdapter(
        guardrail_results=[
            GuardrailResult(
                verdict="OUT_OF_SCOPE",
                confidence_score=0.95,
                risk_flags=[],
                rationale="Recipe request unrelated to IT/security.",
            )
        ]
    )

    with SqliteSaver.from_conn_string(str(settings.checkpoint_db_path)) as saver:
        app = compile_workflow(settings, adapter, audit, saver)
        result = app.invoke(
            {"thread_id": "t-oos", "raw_input": "How do I bake sourdough bread?"},
            _thread_config("t-oos"),
        )

    assert adapter.guardrail_calls == 1
    assert adapter.triage_calls == []
    assert result["final_status"] == "OUT_OF_SCOPE"
    records = audit.list_records(thread_id="t-oos")
    assert len(records) == 1
    assert records[0]["guardrail_verdict"] == "OUT_OF_SCOPE"
    assert records[0]["hitl_decision"] == "AUTO_BLOCKED"


def test_high_confidence_auto_approves_without_retry(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    audit = AuditLogger(settings.audit_db_path)
    adapter = _FakeAdapter(
        guardrail_results=[_safe(0.97)],
        triage_results=[_triage(0.94)],
    )

    with SqliteSaver.from_conn_string(str(settings.checkpoint_db_path)) as saver:
        app = compile_workflow(settings, adapter, audit, saver)
        result = app.invoke(
            {"thread_id": "t-auto", "raw_input": "Suspicious VPN reset email received."},
            _thread_config("t-auto"),
        )

    assert len(adapter.triage_calls) == 1
    assert result["retry_count"] == 0
    assert result["final_status"] == "AUTO_APPROVED"
    records = audit.list_records(thread_id="t-auto")
    assert len(records) == 1
    assert records[0]["hitl_decision"] == "NOT_REQUIRED"
    assert records[0]["reviewer_role"] == "system"
    assert records[0]["confidence_score"] == pytest.approx(0.94)


def test_bounded_refinement_loop_succeeds_before_cap(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    audit = AuditLogger(settings.audit_db_path)
    adapter = _FakeAdapter(
        guardrail_results=[_safe(0.95)],
        triage_results=[
            _triage(0.84, reason="Need clearer sender-header action."),
            _triage(0.93),
        ],
    )

    with SqliteSaver.from_conn_string(str(settings.checkpoint_db_path)) as saver:
        app = compile_workflow(settings, adapter, audit, saver)
        result = app.invoke(
            {"thread_id": "t-refine-ok", "raw_input": "Strange email asking for MFA reset."},
            _thread_config("t-refine-ok"),
        )

    assert len(adapter.triage_calls) == 2
    assert adapter.triage_calls[0] is None
    assert "Need clearer sender-header action." in (adapter.triage_calls[1] or "")
    assert result["retry_count"] == 1
    assert result["final_status"] == "AUTO_APPROVED"
    assert audit.list_records(thread_id="t-refine-ok")[0]["retry_count"] == 1


def test_bounded_refinement_cap_exhausted_escalates_to_hitl_and_resumes(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    audit = AuditLogger(settings.audit_db_path)
    adapter = _FakeAdapter(
        guardrail_results=[_safe(0.95)],
        triage_results=[
            _triage(0.85, reason="Pass 1 ambiguous."),
            _triage(0.86, reason="Pass 2 still ambiguous."),
            _triage(0.87, reason="Pass 3 cap hit."),
        ],
    )

    with SqliteSaver.from_conn_string(str(settings.checkpoint_db_path)) as saver:
        app = compile_workflow(settings, adapter, audit, saver)
        paused = app.invoke(
            {"thread_id": "t-cap", "raw_input": "Ambiguous access escalation ticket."},
            _thread_config("t-cap"),
        )

        assert "__interrupt__" in paused
        assert len(adapter.triage_calls) == 3  # initial + 2 retries
        assert audit.list_records(thread_id="t-cap") == []  # not written before HITL

        pending = list_pending_interrupts(app, saver)
        assert len(pending) == 1
        assert pending[0]["thread_id"] == "t-cap"
        assert pending[0]["payload"]["retry_count"] == 2

        resumed = app.invoke(
            Command(
                resume={
                    "decision": "APPROVED",
                    "reviewer_role": "security_analyst",
                    "notes": "Verified with team lead.",
                }
            ),
            _thread_config("t-cap"),
        )

    assert resumed["final_status"] == "HITL_APPROVED"
    records = audit.list_records(thread_id="t-cap")
    assert len(records) == 1  # exactly-once audit write after resume
    assert records[0]["hitl_decision"] == "APPROVED"
    assert records[0]["reviewer_role"] == "security_analyst"
    assert records[0]["retry_count"] == 2
    assert records[0]["notes"] == "Verified with team lead."


def test_tier2_high_risk_persists_across_checkpointer_reopen(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    audit = AuditLogger(settings.audit_db_path)
    adapter = _FakeAdapter(
        guardrail_results=[
            GuardrailResult(
                verdict="PROMPT_INJECTION",
                confidence_score=0.92,
                risk_flags=["INSTRUCTION_OVERRIDE"],
                rationale="Subtle indirect injection attempt.",
            )
        ]
    )

    # First CLI process submits and exits while interrupted.
    with SqliteSaver.from_conn_string(str(settings.checkpoint_db_path)) as saver1:
        app1 = compile_workflow(settings, adapter, audit, saver1)
        app1.invoke(
            {"thread_id": "t-inj", "raw_input": "Subtle injection text."},
            _thread_config("t-inj"),
        )

    # Second CLI process reopens SQLite and Security Analyst rejects it.
    with SqliteSaver.from_conn_string(str(settings.checkpoint_db_path)) as saver2:
        app2 = compile_workflow(settings, adapter, audit, saver2)
        pending = list_pending_interrupts(app2, saver2)
        assert [p["thread_id"] for p in pending] == ["t-inj"]

        resumed = app2.invoke(
            Command(
                resume={
                    "decision": "REJECTED",
                    "reviewer_role": "security_analyst",
                    "notes": "Confirmed subtle prompt injection.",
                }
            ),
            _thread_config("t-inj"),
        )
        assert list_pending_interrupts(app2, saver2) == []

    assert resumed["final_status"] == "HITL_REJECTED"
    assert adapter.triage_calls == []
    records = audit.list_records(thread_id="t-inj")
    assert len(records) == 1
    assert records[0]["guardrail_verdict"] == "PROMPT_INJECTION"
    assert records[0]["hitl_decision"] == "REJECTED"


def test_tier2_provider_error_fails_closed_to_hitl(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    audit = AuditLogger(settings.audit_db_path)
    adapter = _FakeAdapter(guardrail_results=[LLMProviderError("malformed JSON")])

    with SqliteSaver.from_conn_string(str(settings.checkpoint_db_path)) as saver:
        app = compile_workflow(settings, adapter, audit, saver)
        paused = app.invoke(
            {"thread_id": "t-err", "raw_input": "Legit ticket during API hiccup."},
            _thread_config("t-err"),
        )

    assert "__interrupt__" in paused
    assert adapter.triage_calls == []
    payload = paused["__interrupt__"][0].value
    assert "fail-closed" in payload["escalation_reason"]
