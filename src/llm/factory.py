"""Strategy registry and factory for model-agnostic `LLMAdapter` resolution.

This module has zero knowledge of specific vendors (no Gemini/Claude imports or
`if/else` chains). Providers register themselves via `register_provider(...)`,
mirroring keyed Dependency Injection in .NET.
"""

from __future__ import annotations

from collections.abc import Callable

from src.config import Settings
from src.llm.base import LLMAdapter

AdapterFactory = Callable[[Settings], LLMAdapter]

_REGISTRY: dict[str, AdapterFactory] = {}


def register_provider(
    name: str,
) -> Callable[[AdapterFactory], AdapterFactory]:
    """Decorator registering an adapter factory under a normalized provider key."""
    key = name.strip().lower()
    if not key:
        raise ValueError("Provider registration name must be non-empty.")

    def decorator(factory: AdapterFactory) -> AdapterFactory:
        _REGISTRY[key] = factory
        return factory

    return decorator


def registered_providers() -> list[str]:
    """Return sorted list of currently registered provider keys."""
    return sorted(_REGISTRY.keys())


def create_adapter(settings: Settings) -> LLMAdapter:
    """Resolve and construct the `LLMAdapter` strategy for `settings.llm_provider`."""
    key = settings.llm_provider.strip().lower()
    factory = _REGISTRY.get(key)
    if factory is None:
        available = ", ".join(registered_providers()) or "(none)"
        raise ValueError(
            f"No LLM adapter registered for LLM_PROVIDER={settings.llm_provider!r}. "
            f"Registered providers: {available}."
        )
    return factory(settings)
