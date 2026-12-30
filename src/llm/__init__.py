"""Model-agnostic LLM adapter layer (Strategy + Registry pattern).

Importing the built-in provider modules here registers them with
`src.llm.factory` without polluting `factory.py` or `config.py` with vendor
imports or conditional branches.
"""

from src.llm import claude as _claude  # noqa: F401
from src.llm import gemini as _gemini  # noqa: F401
from src.llm.base import LLMAdapter, LLMProviderError
from src.llm.factory import create_adapter, register_provider, registered_providers

__all__ = [
    "LLMAdapter",
    "LLMProviderError",
    "create_adapter",
    "register_provider",
    "registered_providers",
]
