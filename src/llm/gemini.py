"""Gemini provider strategy using the unified `google-genai` SDK.

Designed for `$0` prototyping on Google AI Studio's free tier (synthetic data
only). Swapping to another vendor requires only changing `.env` (`LLM_PROVIDER`,
`API_KEY`, `GUARDRAIL_MODEL`, `TRIAGE_MODEL`)—zero graph or config edits.
"""

from __future__ import annotations

from typing import Any, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError

from src.config import Settings
from src.llm.base import (
    GUARDRAIL_SYSTEM_PROMPT,
    TRIAGE_SYSTEM_PROMPT,
    LLMProviderError,
    build_guardrail_user_prompt,
    build_triage_user_prompt,
)
from src.llm.factory import register_provider
from src.models import GuardrailResult, TriageResult

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class GeminiAdapter:
    """`LLMAdapter` implementation backed by Google's `google-genai` SDK."""

    provider_name: str = "gemini"

    def __init__(
        self,
        *,
        api_key: str | None,
        guardrail_model: str,
        triage_model: str,
        client: Any | None = None,
    ) -> None:
        if client is None and not api_key:
            raise ValueError(
                "API_KEY is required when initializing GeminiAdapter without an injected client."
            )
        self.guardrail_model = guardrail_model
        self.triage_model = triage_model
        self._client = client if client is not None else genai.Client(api_key=api_key)

    @classmethod
    def from_settings(cls, settings: Settings) -> GeminiAdapter:
        """Factory hook registered in `src.llm.factory` under key `'gemini'`."""
        return cls(
            api_key=settings.api_key,
            guardrail_model=settings.guardrail_model,
            triage_model=settings.triage_model,
        )

    def _generate_structured(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        schema: type[SchemaT],
        temperature: float,
    ) -> SchemaT:
        """Invoke Gemini with JSON schema constraint and strict Pydantic re-validation."""
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=schema,
        )
        try:
            response = self._client.models.generate_content(
                model=model,
                contents=user_prompt,
                config=config,
            )
        except Exception as exc:
            raise LLMProviderError(
                f"Gemini request failed for model={model!r}: {exc}"
            ) from exc

        raw_text = getattr(response, "text", None)
        if not raw_text or not isinstance(raw_text, str):
            raise LLMProviderError(
                f"Gemini returned an empty response payload for model={model!r}."
            )

        # Defense-in-depth: never trust model output without local schema validation.
        try:
            return schema.model_validate_json(raw_text)
        except ValidationError as exc:
            raise LLMProviderError(
                f"Gemini output failed {schema.__name__} validation for model={model!r}: {exc}"
            ) from exc

    def classify_guardrail(self, sanitized_text: str) -> GuardrailResult:
        """Tier 2: classify sanitized text at temperature 0.0 for deterministic verdicts."""
        return self._generate_structured(
            model=self.guardrail_model,
            system_prompt=GUARDRAIL_SYSTEM_PROMPT,
            user_prompt=build_guardrail_user_prompt(sanitized_text),
            schema=GuardrailResult,
            temperature=0.0,
        )

    def triage_request(
        self,
        sanitized_text: str,
        *,
        refinement_feedback: str | None = None,
    ) -> TriageResult:
        """Tier 3: triage or refine sanitized text into a structured `TriageResult`."""
        return self._generate_structured(
            model=self.triage_model,
            system_prompt=TRIAGE_SYSTEM_PROMPT,
            user_prompt=build_triage_user_prompt(
                sanitized_text,
                refinement_feedback=refinement_feedback,
            ),
            schema=TriageResult,
            temperature=0.2,
        )


register_provider("gemini")(GeminiAdapter.from_settings)
