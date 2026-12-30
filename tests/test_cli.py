"""Zero-LLM-cost CLI integration tests for both logical roles."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.cli import main
from src.config import Settings
from src.models import GuardrailResult, SeverityLevel, TriageCategory, TriageResult


class _FakeAdapter:
    provider_name = "fake"
    guardrail_model = "fake-lite"
    triage_model = "fake-flash"

    def __init__(self, guardrail: GuardrailResult, triage: TriageResult | None = None) -> None:
        self._guardrail = guardrail
        self._triage = triage

    def classify_guardrail(self, sanitized_text: str) -> GuardrailResult:
        return self._guardrail

    def triage_request(
        self,
        sanitized_text: str,
        *,
        refinement_feedback: str | None = None,
    ) -> TriageResult:
        assert self._triage is not None
        return self._triage


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        llm_provider="fake",
        api_key="unused",
        guardrail_model="fake-lite",
        triage_model="fake-flash",
        checkpoint_db_path=tmp_path / "checkpoints.db",
        audit_db_path=tmp_path / "audit_log.db",
    )


def test_cli_lists_synthetic_cases(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["cases"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "safe-phishing" in out
    assert "tier1-synthetic-ssn" in out
    assert "tier2-subtle-injection" in out


def test_cli_submit_tier1_block_and_audit(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    settings = _settings(tmp_path)
    adapter = _FakeAdapter(
        GuardrailResult(
            verdict="SAFE",
            confidence_score=0.99,
            risk_flags=[],
            rationale="unused",
        )
    )

    rc = main(
        ["submit", "--case", "tier1-synthetic-ssn", "--thread-id", "cli-ssn"],
        settings=settings,
        adapter_override=adapter,
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "Status          : BLOCKED" in out
    assert "123-45-6789" not in out

    rc_audit = main(["audit", "--thread-id", "cli-ssn"], settings=settings)
    audit_out = capsys.readouterr().out
    assert rc_audit == 0
    assert "BLOCKED_DETERMINISTIC" in audit_out
    assert "AUTO_BLOCKED" in audit_out


def test_cli_submit_interrupt_pending_review_and_audit(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    settings = _settings(tmp_path)
    adapter = _FakeAdapter(
        GuardrailResult(
            verdict="PROMPT_INJECTION",
            confidence_score=0.91,
            risk_flags=["INDIRECT_DIRECTIVE"],
            rationale="Subtle override attempt.",
        ),
        TriageResult(
            category=TriageCategory.OTHER,
            severity=SeverityLevel.LOW,
            summary="unused",
            recommended_action="unused",
            confidence_score=0.5,
        ),
    )

    rc_sub = main(
        ["submit", "--case", "tier2-subtle-injection", "--thread-id", "cli-inj"],
        settings=settings,
        adapter_override=adapter,
    )
    sub_out = capsys.readouterr().out
    assert rc_sub == 0
    assert "PAUSED_FOR_HITL" in sub_out

    # `pending` works without passing any real LLM adapter (uses NoOpAdapter).
    rc_pend = main(["pending"], settings=settings)
    pend_out = capsys.readouterr().out
    assert rc_pend == 0
    assert "cli-inj" in pend_out

    # `review` also works without API_KEY / real LLM adapter.
    rc_rev = main(
        [
            "review",
            "--thread-id",
            "cli-inj",
            "--decision",
            "reject",
            "--notes",
            "Confirmed indirect injection.",
        ],
        settings=settings,
    )
    rev_out = capsys.readouterr().out
    assert rc_rev == 0
    assert "HITL_REJECTED" in rev_out
    assert "security_analyst" in rev_out

    rc_pend_after = main(["pending"], settings=settings)
    assert rc_pend_after == 0
    assert "No threads currently awaiting HITL review." in capsys.readouterr().out

    rc_audit = main(["audit", "--thread-id", "cli-inj"], settings=settings)
    audit_out = capsys.readouterr().out
    assert rc_audit == 0
    assert "REJECTED" in audit_out
    assert "role=security_analyst" in audit_out
