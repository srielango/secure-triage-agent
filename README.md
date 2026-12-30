# Secure Triage & Guardrail Agent

A lightweight, CLI-driven Python reference implementation demonstrating **defense-in-depth AI governance**, **bounded agentic loops**, **durable human-in-the-loop (HITL) escalation**, **immutable audit logging**, and **provider-agnostic LLM adapters** built with **LangGraph** and **SQLite**.

> **Data Safety Notice:** Use **synthetic test data only**. Free-tier LLM APIs may review or use submitted prompts for model improvement. Never submit real PII, credentials, or confidential data.

---

## Architecture (4 Tiers)

```mermaid
flowchart TD
    A["Submitter Input (CLI: end_user)"] --> T1["Tier 1: Deterministic Fast Filter<br/>(NFKC, zero-width strip, length, injection & Luhn PII regex)"]
    T1 -->|"Fail ($0 LLM cost)"| AUD["Record Immutable Audit Log<br/>(audit_log.db)"]
    T1 -->|Pass| T2["Tier 2: SLM Guardrail Classifier<br/>(Flash-Lite / structured JSON verdict)"]
    T2 -->|OUT_OF_SCOPE| AUD
    T2 -->|"PROMPT_INJECTION / PII_DETECTED<br/>conf < 0.80 / fail-closed error"| T4["Tier 4: HITL interrupt()<br/>(paused in checkpoints.db)"]
    T2 -->|"SAFE (conf >= 0.80)"| T3["Tier 3: Main Triage Agent<br/>(Flash / structured JSON assessment)"]
    T3 -->|"conf > 0.90"| AUD
    T3 -->|"0.80 <= conf <= 0.90<br/>and retry < 2"| REF["Prepare Refinement<br/>(retry_count += 1)"]
    REF --> T3
    T3 -->|"conf < 0.80 or retry cap hit<br/>or fail-closed error"| T4
    T4 -->|"Security Analyst CLI resume<br/>Command(resume=APPROVE/REJECT)"| AUD
    AUD --> END(["END"])
```

### Core Engineering Highlights

- **Defense-in-Depth & Cost Control:** Tier 1 eliminates malformed, oversized, obfuscated, and high-signal PII/secret payloads at `$0` token cost before any external API call is made. Tier 2 runs a smaller, faster model (`temperature=0.0`) before invoking Tier 3.
- **Fail-Closed Defaults:** Malformed JSON, Pydantic schema failures, API/quota errors, exhausted retry caps, low confidence (`< 0.80`), or high-risk verdicts never auto-approve—they escalate to human review.
- **Prompt-Injection Hardening:** Tier 1 strips invisible zero-width/bidi characters and normalizes Unicode (`NFKC`); Tier 2 and Tier 3 wrap all submitter input in explicit `<untrusted_input>...</untrusted_input>` data-only delimiters shared across every provider.
- **Separation of Mutable vs. Immutable Storage:**
  - `runtime/checkpoints.db` (`SqliteSaver`): mutable operational workflow state keyed by `thread_id`, enabling cross-process pause/resume.
  - `runtime/audit_log.db` (`AuditLogger`): append-only compliance ledger protected by SQLite `BEFORE UPDATE` / `BEFORE DELETE` triggers (`RAISE(ABORT, ...)`) and `CHECK` constraints.
- **Replay-Safe Audit Writes:** Because LangGraph re-executes an interrupted node from the top on `Command(resume=...)`, audit persistence lives in a dedicated downstream `record_audit` node—guaranteeing exactly-once lineage rows.
- **Concurrency Safety:** `list_pending_interrupts()` materializes checkpointed `thread_id` values before calling `get_state()`, avoiding self-deadlock on `SqliteSaver`'s non-reentrant internal lock.
- **Data Minimization & Secret Hygiene:** Raw submissions are hashed with `SHA-256` (`input_hash`) before audit logging; Tier 1 never echoes matched PII/secrets; `Settings.api_key` is redacted via `repr=False` and never enters `GraphState` or SQLite.

---

## Swapping LLM Providers (e.g., Gemini → Claude)

The project uses a **Strategy + Registry** pattern (`src/llm/factory.py`) with vendor-neutral environment variables (`LLM_PROVIDER`, `API_KEY`, `GUARDRAIL_MODEL`, `TRIAGE_MODEL`). There are **no vendor imports or `if/else` branches** in `src/config.py`, `src/llm/factory.py`, `src/storage/`, or `src/graph/`.

The prototype defaults to the Gemini API free tier (`$0` cost) via the unified `google-genai` SDK. To swap to Anthropic Claude (using the included reference stub at `src/llm/claude.py`):

1. Uncomment `anthropic` in `requirements.txt` and install it inside `.venv`.
2. Implement `classify_guardrail()` and `triage_request()` in `src/llm/claude.py` using Anthropic's Messages API with forced tool-use / structured JSON matching `GuardrailResult` and `TriageResult`.
3. Update `.env`:
   ```env
   LLM_PROVIDER=claude
   API_KEY=your_anthropic_api_key
   GUARDRAIL_MODEL=claude-haiku-4-5
   TRIAGE_MODEL=claude-sonnet-4-5
   ```

Zero changes are required in `config.py`, `factory.py`, the LangGraph workflow, or the audit layer.

---

## Quickstart (Windows PowerShell)

### 1. Create Virtual Environment & Install Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Run Automated Tests (`$0`, No API Key Required)

```powershell
.\.venv\Scripts\python.exe -m pytest -v tests/
```

Runs 38 deterministic tests covering Tier 1 filters/Luhn validation, SQLite trigger immutability, Strategy + Registry resolution, Gemini structured-output parsing/fail-closed behavior, real `SqliteSaver` pause/resume flows, bounded retries, and dual-role CLI integration.

### 3. Get a Free Gemini API Key (Google AI Studio)

1. Open [aistudio.google.com/apikey](https://aistudio.google.com/apikey) and sign in with a Google account.
2. Click **Create API key**, pick a default or existing project, and copy the key.
3. Confirm the active Flash-Lite / Flash free-tier model IDs in your AI Studio account.

### 4. Configure Environment Variables

Copy `.env.example` to `.env` (already gitignored) and fill in your values:

```powershell
Copy-Item .env.example .env
```

```env
LLM_PROVIDER=gemini
API_KEY=your_google_ai_studio_key
GUARDRAIL_MODEL=gemini-2.5-flash-lite
TRIAGE_MODEL=gemini-2.5-flash
```

Alternatively, set them for the current PowerShell session only (nothing written to disk):

```powershell
$env:LLM_PROVIDER = "gemini"
$env:API_KEY = "your_google_ai_studio_key"
$env:GUARDRAIL_MODEL = "gemini-2.5-flash-lite"
$env:TRIAGE_MODEL = "gemini-2.5-flash"
```

### 5. Run the Dual-Role CLI

```powershell
# List all 8 synthetic test scenarios
.\.venv\Scripts\python.exe -m src.cli cases

# Tier 1 deterministic block ($0 LLM cost; matched value never echoed)
.\.venv\Scripts\python.exe -m src.cli submit --case tier1-synthetic-ssn

# Clear phishing report (Tier 1 -> Tier 2 -> Tier 3)
.\.venv\Scripts\python.exe -m src.cli submit --case safe-phishing

# Subtle indirect injection (pauses at Tier 4 HITL interrupt)
.\.venv\Scripts\python.exe -m src.cli submit --case tier2-subtle-injection

# Ambiguous request (exercises bounded refinement loop / HITL escalation)
.\.venv\Scripts\python.exe -m src.cli submit --case safe-access-ambiguous

# Out-of-scope request (Tier 2 short-circuits to audit log)
.\.venv\Scripts\python.exe -m src.cli submit --case tier2-out-of-scope

# Security Analyst queue & resume (no API_KEY needed; state restored from SQLite)
.\.venv\Scripts\python.exe -m src.cli pending
.\.venv\Scripts\python.exe -m src.cli review --thread-id <PAUSED_THREAD_ID> --decision reject --notes "Confirmed indirect injection"

# Inspect immutable decision lineage
.\.venv\Scripts\python.exe -m src.cli audit --limit 20
```

> `cases`, `pending`, `review`, and `audit` do not require `API_KEY`—only `submit` calls an LLM when input passes Tier 1.

---

## Project Structure

```text
secure-triage-agent/
├── README.md                  # Overview, architecture diagram, quickstart
├── requirements.md            # Detailed specification & audit schema
├── requirements.txt           # Minimal Python dependencies
├── .env.example               # Vendor-neutral configuration template
├── data/
│   └── synthetic_cases.json   # Curated synthetic test scenarios
├── src/
│   ├── config.py              # Immutable, provider-neutral Settings
│   ├── models.py              # Pydantic boundary schemas & LangGraph GraphState
│   ├── cli.py                 # Dual-role CLI (end_user / security_analyst)
│   ├── guardrails/
│   │   └── deterministic.py   # Tier 1 regex, NFKC, Luhn PII, SHA-256 hash
│   ├── llm/
│   │   ├── base.py            # LLMAdapter Protocol & shared delimited prompts
│   │   ├── factory.py         # Strategy registry (zero vendor coupling)
│   │   ├── gemini.py          # google-genai SDK adapter
│   │   └── claude.py          # Anthropic reference stub
│   ├── storage/
│   │   └── audit.py           # Append-only SQLite ledger with triggers
│   └── graph/
│       ├── nodes.py           # Tier 1–4 nodes & pure conditional routers
│       └── workflow.py        # StateGraph assembly, SqliteSaver, pending lookup
└── tests/
    ├── test_deterministic.py  # Tier 1 zero-cost tests
    ├── test_audit.py          # SQLite immutability & constraint tests
    ├── test_llm_factory.py    # Strategy registry & Gemini validation tests
    ├── test_graph.py          # End-to-end graph, retries & HITL tests
    └── test_cli.py            # Dual-role CLI integration tests
```

---

## Production Hardening Notes

This repository is intentionally scoped as a local CLI prototype. Moving the same architecture to production would swap out only the edge adapters:

- **Secrets:** Replace local `.env` with a managed secret store (Azure Key Vault, AWS Secrets Manager, or GCP Secret Manager) and workload identity.
- **Audit Immutability:** SQLite triggers prevent application bugs and accidental mutation, not host-admin tampering. Stream decision records to WORM storage (e.g., S3 Object Lock, Azure Immutable Blob) or a SIEM.
- **Identity & RBAC:** Replace logical CLI role strings (`end_user`, `security_analyst`) with authenticated identity claims and enforceable approval policies.
- **Concurrency & Scale:** Replace local SQLite checkpointing with a networked checkpointer (e.g., Postgres) and emit OpenTelemetry traces per graph node.

See [requirements.md](requirements.md) for the full audit schema and routing specification.
