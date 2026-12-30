"""Unit tests verifying append-only immutability and query behavior of `AuditLogger`."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from src.models import AuditRecord, GuardrailVerdict, HitlDecision, ReviewerRole
from src.storage import AuditLogger


def _sample_record(
    *,
    thread_id: str = "thread-001",
    verdict: GuardrailVerdict = GuardrailVerdict.SAFE,
    confidence: float | None = 0.94,
    retry_count: int = 0,
    hitl_decision: HitlDecision = HitlDecision.NOT_REQUIRED,
    reviewer_role: ReviewerRole = ReviewerRole.SYSTEM,
    notes: str = "Auto-approved after high-confidence triage.",
) -> AuditRecord:
    return AuditRecord(
        thread_id=thread_id,
        input_hash="a" * 64,
        guardrail_verdict=verdict,
        model_name="gemini-2.5-flash",
        confidence_score=confidence,
        retry_count=retry_count,
        hitl_decision=hitl_decision,
        reviewer_role=reviewer_role,
        notes=notes,
    )


def test_append_and_get_by_id(tmp_path: Path) -> None:
    logger = AuditLogger(tmp_path / "audit_log.db")
    record = _sample_record(
        verdict=GuardrailVerdict.PROMPT_INJECTION,
        confidence=0.65,
        retry_count=1,
        hitl_decision=HitlDecision.REJECTED,
        reviewer_role=ReviewerRole.SECURITY_ANALYST,
        notes="Confirmed injection attempt.",
    )

    row_id = logger.append(record)
    stored = logger.get_by_id(row_id)

    assert stored is not None
    assert stored["id"] == row_id
    assert stored["thread_id"] == "thread-001"
    assert stored["input_hash"] == "a" * 64
    assert stored["guardrail_verdict"] == "PROMPT_INJECTION"
    assert stored["model_name"] == "gemini-2.5-flash"
    assert stored["confidence_score"] == pytest.approx(0.65)
    assert stored["retry_count"] == 1
    assert stored["hitl_decision"] == "REJECTED"
    assert stored["reviewer_role"] == "security_analyst"
    assert stored["notes"] == "Confirmed injection attempt."


def test_update_is_forbidden_by_trigger(tmp_path: Path) -> None:
    db_path = tmp_path / "audit_log.db"
    logger = AuditLogger(db_path)
    row_id = logger.append(_sample_record(hitl_decision=HitlDecision.REJECTED))

    conn = sqlite3.connect(db_path)
    try:
        with pytest.raises(sqlite3.IntegrityError, match="UPDATE is forbidden"):
            conn.execute(
                "UPDATE audit_log SET hitl_decision = ? WHERE id = ?",
                ("APPROVED", row_id),
            )
    finally:
        conn.close()

    stored = logger.get_by_id(row_id)
    assert stored is not None
    assert stored["hitl_decision"] == "REJECTED"


def test_delete_is_forbidden_by_trigger(tmp_path: Path) -> None:
    db_path = tmp_path / "audit_log.db"
    logger = AuditLogger(db_path)
    row_id = logger.append(_sample_record())

    conn = sqlite3.connect(db_path)
    try:
        with pytest.raises(sqlite3.IntegrityError, match="DELETE is forbidden"):
            conn.execute("DELETE FROM audit_log WHERE id = ?", (row_id,))
    finally:
        conn.close()

    assert logger.get_by_id(row_id) is not None


def test_check_constraint_rejects_out_of_range_confidence(tmp_path: Path) -> None:
    db_path = tmp_path / "audit_log.db"
    AuditLogger(db_path)

    conn = sqlite3.connect(db_path)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO audit_log (
                    thread_id, timestamp_utc, input_hash, guardrail_verdict,
                    model_name, confidence_score, retry_count, hitl_decision,
                    reviewer_role, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "t-bad",
                    "2026-12-29T00:00:00+00:00",
                    "b" * 64,
                    "SAFE",
                    "none",
                    1.5,
                    0,
                    "NOT_REQUIRED",
                    "system",
                    "",
                ),
            )
    finally:
        conn.close()


def test_list_records_filters_by_thread_id_and_limit(tmp_path: Path) -> None:
    logger = AuditLogger(tmp_path / "audit_log.db")
    logger.append(_sample_record(thread_id="t-1", notes="first"))
    logger.append(_sample_record(thread_id="t-2", notes="second"))
    logger.append(_sample_record(thread_id="t-1", notes="third"))

    t1_records = logger.list_records(thread_id="t-1")
    assert [r["notes"] for r in t1_records] == ["third", "first"]

    limited = logger.list_records(limit=2)
    assert [r["notes"] for r in limited] == ["third", "second"]


def test_reinit_preserves_existing_records(tmp_path: Path) -> None:
    db_path = tmp_path / "audit_log.db"
    first = AuditLogger(db_path)
    row_id = first.append(_sample_record(notes="persisted"))

    second = AuditLogger(db_path)
    stored = second.get_by_id(row_id)
    assert stored is not None
    assert stored["notes"] == "persisted"


def test_tier1_block_allows_null_confidence(tmp_path: Path) -> None:
    logger = AuditLogger(tmp_path / "audit_log.db")
    row_id = logger.append(
        _sample_record(
            verdict=GuardrailVerdict.BLOCKED_DETERMINISTIC,
            confidence=None,
            hitl_decision=HitlDecision.AUTO_BLOCKED,
            reviewer_role=ReviewerRole.SYSTEM,
            notes="Blocked by Tier 1 rules: RAW_PII_SSN",
        )
    )
    stored = logger.get_by_id(row_id)
    assert stored is not None
    assert stored["confidence_score"] is None
    assert stored["hitl_decision"] == "AUTO_BLOCKED"
