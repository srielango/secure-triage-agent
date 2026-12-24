"""Provider-agnostic runtime configuration loaded from environment variables.

This module has zero knowledge of specific LLM vendors. Concrete provider
strategies (e.g., Gemini, Claude, etc.) are registered and resolved separately
inside `src/llm/` via `settings.llm_provider` (Strategy + Registry pattern).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    """Immutable, vendor-neutral application settings validated at startup."""

    llm_provider: str
    guardrail_model: str
    triage_model: str
    api_key: str | None = field(default=None, repr=False)

    # Separate SQLite databases: mutable checkpoints vs. append-only audit log
    checkpoint_db_path: Path = Path("runtime/checkpoints.db")
    audit_db_path: Path = Path("runtime/audit_log.db")

    # Tier 2/3 governance thresholds & bounded loop cap
    auto_approve_threshold: float = 0.90
    hitl_threshold: float = 0.80
    max_retries: int = 2
    max_input_length: int = 4000

    def __post_init__(self) -> None:
        if not self.llm_provider:
            raise ValueError("LLM_PROVIDER must be a non-empty provider key.")
        if not self.guardrail_model:
            raise ValueError("GUARDRAIL_MODEL must be a non-empty model identifier.")
        if not self.triage_model:
            raise ValueError("TRIAGE_MODEL must be a non-empty model identifier.")
        if not (0.0 <= self.hitl_threshold <= self.auto_approve_threshold <= 1.0):
            raise ValueError(
                "Thresholds must satisfy "
                "0.0 <= hitl_threshold <= auto_approve_threshold <= 1.0. "
                f"Got hitl={self.hitl_threshold}, auto={self.auto_approve_threshold}."
            )
        if self.max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {self.max_retries}.")
        if self.max_input_length <= 0:
            raise ValueError(
                f"max_input_length must be > 0, got {self.max_input_length}."
            )


def load_settings(*, dotenv_path: str | Path | None = None) -> Settings:
    """Load `.env` (if present) and construct validated `Settings`.

    Uses generic environment variable names (`LLM_PROVIDER`, `API_KEY`,
    `GUARDRAIL_MODEL`, `TRIAGE_MODEL`) so switching providers requires only
    updating configuration—not renaming variables or editing `config.py`.
    """
    load_dotenv(dotenv_path=dotenv_path, override=False)

    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "").strip().lower(),
        api_key=os.getenv("API_KEY") or None,
        guardrail_model=os.getenv("GUARDRAIL_MODEL", "").strip(),
        triage_model=os.getenv("TRIAGE_MODEL", "").strip(),
        checkpoint_db_path=Path(
            os.getenv("CHECKPOINT_DB_PATH", "runtime/checkpoints.db")
        ),
        audit_db_path=Path(os.getenv("AUDIT_DB_PATH", "runtime/audit_log.db")),
        auto_approve_threshold=float(os.getenv("AUTO_APPROVE_THRESHOLD", "0.90")),
        hitl_threshold=float(os.getenv("HITL_THRESHOLD", "0.80")),
        max_retries=int(os.getenv("MAX_RETRIES", "2")),
        max_input_length=int(os.getenv("MAX_INPUT_LENGTH", "4000")),
    )
