"""Zero-cost unit tests for Strategy + Registry resolution and Gemini parsing."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from src.config import Settings
from src.llm import (
    LLMAdapter,
    LLMProviderError,
    create_adapter,
    register_provider,
    registered_providers,
)
from src.llm.gemini import GeminiAdapter
from src.models import GuardrailResult, TriageResult


class _FakeModelsAPI:
    def __init__(self, response_text: str | None = None, error: Exception | None = None) -> None:
        self._response_text = response_text
        self._error = error
        self.calls: list[dict] = []

    def generate_content(self, *, model: str, contents: str, config: object) -> object:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self._error is not None:
            raise self._error
        return SimpleNamespace(text=self._response_text)


class _FakeClient:
    def __init__(self, response_text: str | None = None, error: Exception | None = None) -> None:
        self.models = _FakeModelsAPI(response_text=response_text, error=error)


def _settings(provider: str, api_key: str | None = "test-key") -> Settings:
    return Settings(
        llm_provider=provider,
        api_key=api_key,
        guardrail_model="guardrail-x",
        triage_model="triage-y",
    )


def test_builtin_providers_registered() -> None:
    providers = registered_providers()
    assert "gemini" in providers
    assert "claude" in providers


def test_create_adapter_resolves_custom_strategy_without_factory_edits() -> None:
    @register_provider("test_custom_vendor")
    def _build_custom(settings: Settings) -> LLMAdapter:
        class _Custom:
            provider_name = "test_custom_vendor"
            guardrail_model = settings.guardrail_model
            triage_model = settings.triage_model

            def classify_guardrail(self, sanitized_text: str) -> GuardrailResult:
                return GuardrailResult(
                    verdict="SAFE",
                    confidence_score=0.99,
                    risk_flags=[],
                    rationale="stub",
                )

            def triage_request(
                self,
                sanitized_text: str,
                *,
                refinement_feedback: str | None = None,
            ) -> TriageResult:
                raise NotImplementedError

        return _Custom()

    adapter = create_adapter(_settings("test_custom_vendor"))
    assert isinstance(adapter, LLMAdapter)
    assert adapter.provider_name == "test_custom_vendor"
    assert adapter.classify_guardrail("hello").verdict == "SAFE"


def test_create_adapter_rejects_unknown_provider() -> None:
    with pytest.raises(ValueError, match="No LLM adapter registered"):
        create_adapter(_settings("unknown_provider_xyz"))


def test_gemini_requires_api_key_without_injected_client() -> None:
    with pytest.raises(ValueError, match="API_KEY is required"):
        create_adapter(_settings("gemini", api_key=None))


def test_claude_stub_raises_not_implemented() -> None:
    adapter = create_adapter(_settings("claude"))
    with pytest.raises(NotImplementedError, match="reference stub"):
        adapter.classify_guardrail("benign request")
    with pytest.raises(NotImplementedError, match="reference stub"):
        adapter.triage_request("benign request")


def test_gemini_classify_guardrail_parses_structured_json() -> None:
    payload = json.dumps(
        {
            "verdict": "SAFE",
            "confidence_score": 0.96,
            "risk_flags": [],
            "rationale": "Standard phishing inquiry.",
        }
    )
    fake_client = _FakeClient(response_text=payload)
    adapter = GeminiAdapter(
        api_key=None,
        guardrail_model="flash-lite-test",
        triage_model="flash-test",
        client=fake_client,
    )

    result = adapter.classify_guardrail("Suspicious email received.")
    assert result.verdict == "SAFE"
    assert result.confidence_score == pytest.approx(0.96)
    assert "<untrusted_input>" in fake_client.models.calls[0]["contents"]
    assert fake_client.models.calls[0]["model"] == "flash-lite-test"


def test_gemini_triage_includes_refinement_feedback_tag() -> None:
    payload = json.dumps(
        {
            "category": "PHISHING_REPORT",
            "severity": "MEDIUM",
            "summary": "User reported suspicious VPN reset email.",
            "recommended_action": "Isolate sender domain and inspect headers.",
            "confidence_score": 0.93,
            "needs_refinement_reason": None,
        }
    )
    fake_client = _FakeClient(response_text=payload)
    adapter = GeminiAdapter(
        api_key=None,
        guardrail_model="flash-lite-test",
        triage_model="flash-test",
        client=fake_client,
    )

    result = adapter.triage_request(
        "Suspicious VPN reset email.",
        refinement_feedback="Clarify concrete SOC next step.",
    )
    assert result.category.value == "PHISHING_REPORT"
    assert result.confidence_score == pytest.approx(0.93)
    assert "<refinement_feedback>" in fake_client.models.calls[0]["contents"]

    config = fake_client.models.calls[0]["config"]
    assert config.response_schema is None
    json_schema = config.response_json_schema
    assert json_schema["additionalProperties"] is False
    assert "$defs" in json_schema
    assert "maxLength" not in json_schema["properties"]["summary"]
    assert "default" not in json_schema["properties"]["needs_refinement_reason"]


def test_gemini_fails_closed_on_invalid_json_or_schema() -> None:
    fake_client = _FakeClient(response_text='{"verdict": "BOGUS", "confidence_score": 2.0}')
    adapter = GeminiAdapter(
        api_key=None,
        guardrail_model="flash-lite-test",
        triage_model="flash-test",
        client=fake_client,
    )
    with pytest.raises(LLMProviderError, match="failed GuardrailResult validation"):
        adapter.classify_guardrail("test input")


def test_gemini_wraps_sdk_exceptions() -> None:
    fake_client = _FakeClient(error=RuntimeError("429 quota exceeded"))
    adapter = GeminiAdapter(
        api_key=None,
        guardrail_model="flash-lite-test",
        triage_model="flash-test",
        client=fake_client,
    )
    with pytest.raises(LLMProviderError, match="Gemini request failed"):
        adapter.classify_guardrail("test input")
