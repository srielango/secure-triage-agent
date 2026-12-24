# Secure Triage & Guardrail Agent — Requirements & Architecture

A lightweight, CLI-driven Python portfolio project demonstrating **defense-in-depth AI governance**, **bounded agentic loops**, **durable human-in-the-loop (HITL) escalation**, **immutable audit logging**, and **model-agnostic LLM adapters** built with LangGraph and SQLite.

> **Data Safety Notice:** Synthetic test data only. Google AI Studio's free tier may review or train on submitted prompts; no real PII, secrets, or proprietary data should ever be processed by this prototype.

---

## 1. Goals & Constraints

- **Cost:** `$0` prototype using Gemini API free tier (`Flash-Lite` for Tier 2 guardrail classification, `Flash` for Tier 3 triage/refinement).
- **Portability (Claude Swap Story):** All LLM calls sit behind a minimal `LLMAdapter` interface (Ports & Adapters pattern). Swapping Gemini for Anthropic Claude requires changing only the adapter implementation and environment config—zero changes to graph topology, state schema, or audit logic.
- **Orchestration & Persistence:** LangGraph `StateGraph` with `SqliteSaver` checkpointing and `interrupt()` / `Command(resume=...)` for durable HITL pause/resume.
- **Auditability:** Local SQLite append-only ledger enforcing immutability via triggers and hashing raw input (`SHA-256`) so sensitive payloads are never stored in plaintext in the audit trail.
- **Interface:** Clean CLI modeling two logical roles (no auth backend in prototype scope):
  - **Submitter (`end_user`)** — submits an input ticket/request for triage.
  - **Security Analyst (`security_analyst`)** — inspects paused HITL interrupts and records Approve / Reject decisions.

---

## 2. Project Folder Structure

```text
secure-triage-agent/
├── requirements.md            # This specification
├── requirements.txt           # Minimal pinned Python dependencies
├── .env.example               # Template for API key, model IDs, DB paths, thresholds
├── .gitignore                 # Excludes .venv, .env, *.db, __pycache__
├── data/
│   └── synthetic_cases.json   # Synthetic scenarios (safe, injection, PII, ambiguous, out-of-scope)
├── src/
│   ├── __init__.py
│   ├── config.py              # Typed runtime settings (models, thresholds, max retries, DB paths)
│   ├── models.py              # Pydantic output schemas, AuditRecord, and LangGraph GraphState
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── base.py            # Model-agnostic LLMAdapter Protocol/ABC
│   │   ├── gemini.py          # Google Gen AI SDK implementation (Flash-Lite & Flash)
│   │   └── claude.py          # Reference stub illustrating zero-graph-change swap to Anthropic
│   ├── guardrails/
│   │   ├── __init__.py
│   │   └── deterministic.py   # Tier 1 zero-LLM regex, length, and sanitization checks
│   ├── storage/
│   │   ├── __init__.py
│   │   └── audit.py           # Immutable append-only SQLite audit log (triggers + SHA-256 hash)
│   ├── graph/
│   │   ├── __init__.py
│   │   ├── nodes.py           # Tier 1–4 graph nodes
│   │   └── workflow.py        # StateGraph wiring, conditional edges, SqliteSaver checkpointer
│   └── cli.py                 # Dual-role CLI (submit, pending, review, audit)
└── tests/
    └── test_deterministic.py  # Fast zero-cost unit tests (Tier 1, routing rules, audit immutability)
```

---

## 3. Four-Tier Architecture & Routing Rules

```text
User Input (Submitter)
  │
  ▼
[Tier 1] Deterministic Fast Filter (zero LLM cost)
  ├── Fail (empty / oversized / control chars / obvious injection or raw PII regex)
  │     └──► Log BLOCKED_DETERMINISTIC ──► END (fail fast, $0 spent)
  └── Pass (sanitized text)
        │
        ▼
[Tier 2] Simulated SLM Guardrail Classifier (Flash-Lite, structured JSON)
  Verdict ∈ { SAFE, PROMPT_INJECTION, PII_DETECTED, OUT_OF_SCOPE }
  ├── OUT_OF_SCOPE ───────────────────────────► Log OUT_OF_SCOPE ──► END
  ├── PROMPT_INJECTION or PII_DETECTED ───────► [Tier 4] HITL interrupt() (high-risk review)
  ├── SAFE with classifier confidence < 0.80 ─► [Tier 4] HITL interrupt() (low confidence)
  └── SAFE with classifier confidence ≥ 0.80
        │
        ▼
[Tier 3] Main Triage Agent (Flash, structured JSON)
  ├── confidence > 0.90 ──────────────────────► Auto-Finalize & Audit Log ──► END
  ├── 0.80 ≤ confidence ≤ 0.90 & retry < 2 ───► Refine Node (retry_count += 1) ──┐
  │                                               ▲                               │
  │                                               └───────────────────────────────┘
  ├── 0.80 ≤ confidence ≤ 0.90 & retry ≥ 2 ───► [Tier 4] HITL interrupt() (retry cap hit)
  └── confidence < 0.80 ──────────────────────► [Tier 4] HITL interrupt() (low confidence)
        │
        ▼
[Tier 4] HITL Interrupt + Immutable Audit Log
  1. Persist graph state via SqliteSaver & pause via interrupt()
  2. Analyst resumes thread via CLI with APPROVE / REJECT + optional rationale
  3. Record final lineage in immutable audit_log.db ──► END
```

### Design Invariants (Key Interview Talking Points)

1. **Fail-Closed Defaults:** Unparseable model JSON, exhausted retry caps, low confidence, or high-risk verdicts never silently auto-approve—they halt and escalate to human review.
2. **Bounded Cost & Latency:** Tier 1 eliminates bad payloads at zero token cost; Tier 2 uses a smaller/faster model before invoking the Tier 3 model; Tier 3 enforces `max_retries = 2`.
3. **Separation of Mutable vs. Immutable Storage:**
   - `checkpoints.db` (LangGraph `SqliteSaver`): mutable operational workflow state, keyed by `thread_id`.
   - `audit_log.db` (application-owned): append-only compliance record protected by SQLite `BEFORE UPDATE` and `BEFORE DELETE` triggers that raise `ABORT`.
4. **Data Minimization:** Raw input is hashed with `SHA-256` (`input_hash`) before writing to the audit ledger so traceability survives without leaking raw prompts or accidental PII into logs.

---

## 4. Audit Log Schema (`audit_log.db`)

Minimum required lineage fields per completed/blocked/reviewed decision:

| Column | Type | Purpose |
| :--- | :--- | :--- |
| `id` | `INTEGER PRIMARY KEY AUTOINCREMENT` | Monotonic sequence ID |
| `thread_id` | `TEXT NOT NULL` | Links back to LangGraph checkpoint thread |
| `timestamp_utc` | `TEXT NOT NULL` | ISO-8601 UTC event timestamp |
| `input_hash` | `TEXT NOT NULL` | `SHA-256` hex digest of raw submitted input |
| `guardrail_verdict` | `TEXT NOT NULL` | `BLOCKED_DETERMINISTIC`, `SAFE`, `PROMPT_INJECTION`, `PII_DETECTED`, `OUT_OF_SCOPE` |
| `model_name` | `TEXT` | Active model ID (e.g., `gemini-*-flash-lite`, `gemini-*-flash`, or `none` if blocked in Tier 1) |
| `confidence_score` | `REAL` | Final confidence score (`0.0`–`1.0`), `NULL` for Tier 1 blocks |
| `retry_count` | `INTEGER NOT NULL DEFAULT 0` | Tier 3 bounded refinement attempts executed (`0`–`2`) |
| `hitl_decision` | `TEXT NOT NULL` | `NOT_REQUIRED`, `AUTO_BLOCKED`, `APPROVED`, `REJECTED` |
| `reviewer_role` | `TEXT NOT NULL` | `system`, `end_user`, or `security_analyst` |
| `notes` | `TEXT` | Sanitized summary / analyst rationale (no raw PII) |

---

## 5. Planned Step-by-Step Build Sequence

1. **Step 1 (Current):** Folder structure, `requirements.txt`, `requirements.md`.
2. **Step 2:** Config (`.env.example`, `.gitignore`, `src/config.py`) and shared schemas/state (`src/models.py`).
3. **Step 3:** Tier 1 deterministic fast filter (`src/guardrails/deterministic.py`) + unit tests.
4. **Step 4:** Immutable SQLite audit log (`src/storage/audit.py`) + immutability tests.
5. **Step 5:** Model-agnostic `LLMAdapter` (`src/llm/base.py`, `src/llm/gemini.py`, `src/llm/claude.py` stub).
6. **Step 6:** LangGraph nodes & `StateGraph` workflow (`src/graph/nodes.py`, `src/graph/workflow.py`) with `SqliteSaver` and `interrupt()`.
7. **Step 7:** Dual-role CLI (`src/cli.py`), synthetic test cases (`data/synthetic_cases.json`), and end-to-end verification.
