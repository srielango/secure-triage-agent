"""Reference Anthropic Claude adapter stub (swap-in demonstration).

Registered under `'claude'` in `src.llm.factory` so the swap story is concrete
and verifiable: activating Claude requires ONLY:
  1. Uncommenting `anthropic` in `requirements.txt` and installing it.
  2. Implementing the two methods below using Anthropic's Messages API with
     forced tool-use / structured output matching `GuardrailResult` and
     `TriageResult` JSON schemas.
  3. Setting `LLM_PROVIDER=claude`, `API_KEY=...`, `GUARDRAIL_MODEL=...`, and
     `TRIAGE_MODEL=...` in `.env`.

Zero changes are required in `config.py`, `factory.py`, `audit.py`, or LangGraph.
"""

from __future__ import annotations

from src.config import Settings
from src.llm.factory import register_provider
from src.models import GuardrailResult, TriageResult


class ClaudeAdapter:
    """Stub strategy demonstrating zero-graph-change migration to Anthropic Claude."""

    provider_name: str = "claude"

    def __init__(
        self,
        *,
        api_key: str | None,
        guardrail_model: str,
        triage_model: str,
    ) -> None:
        self._api_key = api_key
        self.guardrail_model = guardrail_model
        self.triage_model = triage_model

    @classmethod
    def from_settings(cls, settings: Settings) -> ClaudeAdapter:
        """Factory hook registered in `src.llm.factory` under key `'claude'`."""
        return cls(
            api_key=settings.api_key,
            guardrail_model=settings.guardrail_model,
            triage_model=settings.triage_model,
        )

    def classify_guardrail(self, sanitized_text: str) -> GuardrailResult:
        raise NotImplementedError(
            "ClaudeAdapter is a reference stub. Install `anthropic` and implement "
            "Messages API structured output / forced tool-use against GuardrailResult. "
            "No changes to LangGraph, config.py, or audit logging are required."
        )

    def triage_request(
        self,
        sanitized_text: str,
        *,
        refinement_feedback: str | None = None,
    ) -> TriageResult:
        raise NotImplementedError(
            "ClaudeAdapter is a reference stub. Install `anthropic` and implement "
            "Messages API structured output / forced tool-use against TriageResult. "
            "No changes to LangGraph, config.py, or audit logging are required."
        )


register_provider("claude")(ClaudeAdapter.from_settings)
