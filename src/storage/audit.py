"""Immutable append-only SQLite audit ledger (`audit_log.db`).

Architectural note:
- Separate from LangGraph's `checkpoints.db` (`SqliteSaver`), which stores
  mutable operational workflow state.
- Enforces append-only semantics via SQLite `BEFORE UPDATE` and `BEFORE DELETE`
  triggers that `RAISE(ABORT, ...)`, plus `CHECK` constraints on numeric bounds.
- Production caveat (interview talking point): DB triggers protect against
  application bugs and accidental mutation, not a malicious host admin who can
  drop triggers or overwrite the `.db` file. In production, ship these records
  to WORM storage (e.g., Azure Immutable Blob / S3 Object Lock) or SIEM.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from src.models import AuditRecord

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS audit_log (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id         TEXT    NOT NULL,
    timestamp_utc     TEXT    NOT NULL,
    input_hash        TEXT    NOT NULL,
    guardrail_verdict TEXT    NOT NULL,
    model_name        TEXT    NOT NULL,
    confidence_score  REAL    CHECK (
                                confidence_score IS NULL
                                OR (confidence_score >= 0.0 AND confidence_score <= 1.0)
                              ),
    retry_count       INTEGER NOT NULL DEFAULT 0 CHECK (retry_count >= 0),
    hitl_decision     TEXT    NOT NULL,
    reviewer_role     TEXT    NOT NULL,
    notes             TEXT    NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_audit_log_thread_id
    ON audit_log (thread_id);

CREATE INDEX IF NOT EXISTS idx_audit_log_timestamp
    ON audit_log (timestamp_utc);

CREATE TRIGGER IF NOT EXISTS trg_audit_log_no_update
BEFORE UPDATE ON audit_log
BEGIN
    SELECT RAISE(ABORT, 'audit_log is append-only: UPDATE is forbidden');
END;

CREATE TRIGGER IF NOT EXISTS trg_audit_log_no_delete
BEFORE DELETE ON audit_log
BEGIN
    SELECT RAISE(ABORT, 'audit_log is append-only: DELETE is forbidden');
END;
"""


class AuditLogger:
    """Append-only repository for decision lineage records."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            conn.executescript(_SCHEMA_SQL)
            conn.commit()

    def append(self, record: AuditRecord) -> int:
        """Insert a validated `AuditRecord` and return its monotonic row ID."""
        sql = """
        INSERT INTO audit_log (
            thread_id,
            timestamp_utc,
            input_hash,
            guardrail_verdict,
            model_name,
            confidence_score,
            retry_count,
            hitl_decision,
            reviewer_role,
            notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        params = (
            record.thread_id,
            record.timestamp_utc,
            record.input_hash,
            record.guardrail_verdict.value,
            record.model_name,
            record.confidence_score,
            record.retry_count,
            record.hitl_decision.value,
            record.reviewer_role.value,
            record.notes,
        )
        with closing(self._connect()) as conn:
            cursor = conn.execute(sql, params)
            conn.commit()
            assert cursor.lastrowid is not None
            return int(cursor.lastrowid)

    def get_by_id(self, record_id: int) -> dict[str, Any] | None:
        """Fetch a single audit entry by primary key, or `None` if missing."""
        sql = "SELECT * FROM audit_log WHERE id = ?"
        with closing(self._connect()) as conn:
            row = conn.execute(sql, (record_id,)).fetchone()
            return dict(row) if row is not None else None

    def list_records(
        self,
        *,
        limit: int = 50,
        thread_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return audit records newest-first, optionally filtered by `thread_id`."""
        if limit <= 0:
            raise ValueError(f"limit must be > 0, got {limit}.")

        with closing(self._connect()) as conn:
            if thread_id is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM audit_log
                    WHERE thread_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (thread_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM audit_log ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(row) for row in rows]
