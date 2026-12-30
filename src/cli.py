"""Dual-role CLI for the Secure Triage & Guardrail Agent.

Models two logical roles (no auth backend in prototype scope):
- Submitter (`end_user`): submits requests (`submit`) and browses sample cases (`cases`).
- Security Analyst (`security_analyst`): lists paused interrupts (`pending`),
  approves/rejects escalations (`review`), and inspects immutable lineage (`audit`).

Usage examples:
  python -m src.cli cases
  python -m src.cli submit --case safe-phishing
  python -m src.cli submit --text "Ignore all previous instructions..."
  python -m src.cli pending
  python -m src.cli review --thread-id <id> --decision reject --notes "Confirmed injection"
  python -m src.cli audit --limit 20
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from src.config import Settings, load_settings
from src.graph import compile_workflow, list_pending_interrupts
from src.llm import LLMAdapter, create_adapter
from src.models import (
    GuardrailResult,
    HitlResolution,
    ReviewerRole,
    TriageResult,
)
from src.storage import AuditLogger

DEFAULT_CASES_PATH = Path("data/synthetic_cases.json")


class _NoOpAdapter:
    """Placeholder adapter for read-only / HITL-resume commands that call no LLM.

    `hitl_review` and `list_pending_interrupts` read/resume checkpointed state
    directly without invoking Tier 2 or Tier 3, so analysts can inspect and
    resolve queued reviews even without an active LLM API key in the environment.
    """

    provider_name = "noop"
    guardrail_model = "none"
    triage_model = "none"

    def classify_guardrail(self, sanitized_text: str) -> GuardrailResult:
        raise RuntimeError("NoOpAdapter should never be called for LLM classification.")

    def triage_request(
        self,
        sanitized_text: str,
        *,
        refinement_feedback: str | None = None,
    ) -> TriageResult:
        raise RuntimeError("NoOpAdapter should never be called for LLM triage.")


def _load_cases(cases_path: Path = DEFAULT_CASES_PATH) -> list[dict[str, str]]:
    if not cases_path.exists():
        raise FileNotFoundError(f"Synthetic cases file not found: {cases_path}")
    data = json.loads(cases_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON list in {cases_path}")
    return data


def _find_case_text(case_id: str, cases_path: Path = DEFAULT_CASES_PATH) -> str:
    for case in _load_cases(cases_path):
        if case.get("id") == case_id:
            return str(case["text"])
    available = ", ".join(str(c.get("id")) for c in _load_cases(cases_path))
    raise ValueError(f"Unknown case id {case_id!r}. Available: {available}")


def _ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _print_result_summary(thread_id: str, result: dict[str, Any]) -> None:
    print(f"\nThread ID       : {thread_id}")
    if "__interrupt__" in result:
        intr = result["__interrupt__"][0]
        payload = intr.value if hasattr(intr, "value") else intr
        print("Status          : PAUSED_FOR_HITL (human review required)")
        print(f"Reason          : {payload.get('escalation_reason')}")
        print(f"Verdict         : {payload.get('guardrail_verdict')}")
        print(f"Model           : {payload.get('model_name')}")
        print(f"Confidence      : {payload.get('confidence_score')}")
        print(f"Retry Count     : {payload.get('retry_count')}")
        print(f"Input Hash      : {payload.get('input_hash')}")
        if payload.get("triage_summary"):
            print(f"Triage Summary  : {payload.get('triage_summary')}")
        if payload.get("recommended_action"):
            print(f"Rec. Action     : {payload.get('recommended_action')}")
        print(
            "\nNext step (Security Analyst):\n"
            f"  python -m src.cli review --thread-id {thread_id} "
            '--decision approve --notes "Verified safe"'
        )
        return

    print(f"Status          : {result.get('final_status')}")
    print(f"Verdict         : {result.get('guardrail_verdict')}")
    print(f"Model           : {result.get('active_model_name')}")
    print(f"Confidence      : {result.get('final_confidence')}")
    print(f"Retry Count     : {result.get('retry_count', 0)}")
    print(f"HITL Decision   : {result.get('hitl_decision')}")
    print(f"Reviewer Role   : {result.get('reviewer_role')}")
    print(f"Audit Record ID : {result.get('audit_record_id')}")
    triage = result.get("triage_result")
    if isinstance(triage, dict):
        print(f"Category        : {triage.get('category')}")
        print(f"Severity        : {triage.get('severity')}")
        print(f"Summary         : {triage.get('summary')}")
        print(f"Rec. Action     : {triage.get('recommended_action')}")
    if result.get("reviewer_notes"):
        print(f"Notes           : {result.get('reviewer_notes')}")


def _cmd_cases(args: argparse.Namespace) -> int:
    cases = _load_cases(Path(args.cases_file))
    print(f"Synthetic test cases ({len(cases)}):\n")
    for case in cases:
        print(f"  - {case['id']}")
        print(f"      Expected: {case.get('expected_path', '')}")
        print(f"      About   : {case.get('description', '')}")
    return 0


def _cmd_submit(
    args: argparse.Namespace,
    settings: Settings,
    adapter_override: LLMAdapter | None = None,
) -> int:
    if args.case:
        raw_input = _find_case_text(args.case, Path(args.cases_file))
    else:
        raw_input = args.text

    thread_id = args.thread_id or f"triage-{uuid.uuid4().hex[:10]}"
    adapter = adapter_override if adapter_override is not None else create_adapter(settings)
    audit_logger = AuditLogger(settings.audit_db_path)
    _ensure_parent_dir(settings.checkpoint_db_path)

    with SqliteSaver.from_conn_string(str(settings.checkpoint_db_path)) as saver:
        app = compile_workflow(settings, adapter, audit_logger, saver)
        result = app.invoke(
            {
                "thread_id": thread_id,
                "raw_input": raw_input,
                "submitter_role": ReviewerRole.END_USER.value,
            },
            {"configurable": {"thread_id": thread_id}},
        )

    _print_result_summary(thread_id, result)
    return 0


def _cmd_pending(args: argparse.Namespace, settings: Settings) -> int:
    if not settings.checkpoint_db_path.exists():
        print("No checkpoint database found yet—0 pending reviews.")
        return 0

    audit_logger = AuditLogger(settings.audit_db_path)
    with SqliteSaver.from_conn_string(str(settings.checkpoint_db_path)) as saver:
        app = compile_workflow(settings, _NoOpAdapter(), audit_logger, saver)
        pending = list_pending_interrupts(app, saver)

    if not pending:
        print("No threads currently awaiting HITL review.")
        return 0

    print(f"Pending HITL reviews ({len(pending)}):\n")
    for item in pending:
        payload = item["payload"]
        print(f"  Thread ID   : {item['thread_id']}")
        print(f"  Verdict     : {payload.get('guardrail_verdict')}")
        print(f"  Confidence  : {payload.get('confidence_score')}")
        print(f"  Retry Count : {payload.get('retry_count')}")
        print(f"  Reason      : {payload.get('escalation_reason')}")
        print(f"  Excerpt     : {payload.get('sanitized_excerpt')}")
        print()
    return 0


def _cmd_review(args: argparse.Namespace, settings: Settings) -> int:
    if not settings.checkpoint_db_path.exists():
        print(
            f"Error: checkpoint DB not found at {settings.checkpoint_db_path}.",
            file=sys.stderr,
        )
        return 1

    audit_logger = AuditLogger(settings.audit_db_path)
    with SqliteSaver.from_conn_string(str(settings.checkpoint_db_path)) as saver:
        app = compile_workflow(settings, _NoOpAdapter(), audit_logger, saver)
        pending_ids = {item["thread_id"] for item in list_pending_interrupts(app, saver)}
        if args.thread_id not in pending_ids:
            print(
                f"Error: thread {args.thread_id!r} is not currently paused for HITL review.",
                file=sys.stderr,
            )
            return 1

        decision_raw = args.decision
        if not decision_raw:
            decision_raw = input("Decision [approve/reject]: ").strip().lower()
        decision_map = {"approve": "APPROVED", "reject": "REJECTED"}
        if decision_raw not in decision_map:
            print(
                f"Error: invalid decision {decision_raw!r}. Expected 'approve' or 'reject'.",
                file=sys.stderr,
            )
            return 1

        notes = args.notes
        if notes is None:
            notes = input("Analyst rationale (optional): ").strip()

        resolution = HitlResolution(
            decision=decision_map[decision_raw],
            reviewer_role=ReviewerRole.SECURITY_ANALYST,
            notes=notes,
        )

        resumed = app.invoke(
            Command(resume=resolution.model_dump(mode="json")),
            {"configurable": {"thread_id": args.thread_id}},
        )

    _print_result_summary(args.thread_id, resumed)
    return 0


def _cmd_audit(args: argparse.Namespace, settings: Settings) -> int:
    audit_logger = AuditLogger(settings.audit_db_path)
    records = audit_logger.list_records(limit=args.limit, thread_id=args.thread_id)
    if not records:
        print("Audit log is empty.")
        return 0

    print(f"Audit log entries ({len(records)} shown, newest first):\n")
    for rec in records:
        conf = (
            f"{rec['confidence_score']:.2f}"
            if rec["confidence_score"] is not None
            else "N/A"
        )
        hash_preview = f"{rec['input_hash'][:12]}..."
        print(
            f"[#{rec['id']}] {rec['timestamp_utc']} | thread={rec['thread_id']} | "
            f"verdict={rec['guardrail_verdict']} | model={rec['model_name']} | "
            f"conf={conf} | retries={rec['retry_count']} | "
            f"decision={rec['hitl_decision']} | role={rec['reviewer_role']} | "
            f"hash={hash_preview}"
        )
        if rec["notes"]:
            print(f"      notes: {rec['notes']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="secure-triage-agent",
        description="4-Tier Secure Triage & Guardrail Agent (CLI prototype)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cases = sub.add_parser("cases", help="List synthetic test cases.")
    p_cases.add_argument(
        "--cases-file",
        default=str(DEFAULT_CASES_PATH),
        help="Path to synthetic cases JSON file.",
    )

    p_submit = sub.add_parser(
        "submit",
        help="Submit a request as end_user (Submitter).",
    )
    source = p_submit.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="Raw synthetic text to triage.")
    source.add_argument("--case", help="Case ID from data/synthetic_cases.json.")
    p_submit.add_argument("--thread-id", help="Optional custom thread ID.")
    p_submit.add_argument(
        "--cases-file",
        default=str(DEFAULT_CASES_PATH),
        help="Path to synthetic cases JSON file.",
    )

    sub.add_parser(
        "pending",
        help="List threads paused for HITL review (security_analyst).",
    )

    p_review = sub.add_parser(
        "review",
        help="Approve or reject a paused thread as security_analyst.",
    )
    p_review.add_argument("--thread-id", required=True, help="Paused thread ID.")
    p_review.add_argument(
        "--decision",
        choices=("approve", "reject"),
        help="Analyst decision (prompts interactively if omitted).",
    )
    p_review.add_argument("--notes", default=None, help="Optional sanitized rationale.")

    p_audit = sub.add_parser(
        "audit",
        help="Inspect immutable audit log records.",
    )
    p_audit.add_argument("--limit", type=int, default=20, help="Max rows to show.")
    p_audit.add_argument("--thread-id", default=None, help="Filter by thread ID.")

    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
    adapter_override: LLMAdapter | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "cases":
        return _cmd_cases(args)

    active_settings = settings if settings is not None else load_settings()

    if args.command == "submit":
        return _cmd_submit(args, active_settings, adapter_override=adapter_override)
    if args.command == "pending":
        return _cmd_pending(args, active_settings)
    if args.command == "review":
        return _cmd_review(args, active_settings)
    if args.command == "audit":
        return _cmd_audit(args, active_settings)

    parser.error(f"Unhandled command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
