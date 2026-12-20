from __future__ import annotations

from kalpa.config import KalpaConfig
from kalpa.providers.base import BaseProvider
from kalpa.providers.mock import MockProvider
from kalpa.providers.openai_compat import OpenAICompatProvider, parse_model_uri

__all__ = [
    "BaseProvider",
    "MockProvider",
    "OpenAICompatProvider",
    "parse_model_uri",
    "resolve_provider",
]


def resolve_provider(model_uri: str, config: KalpaConfig) -> BaseProvider:
    """Resolve the appropriate BaseProvider implementation for a model URI."""
    scheme, _ = parse_model_uri(model_uri)
    if scheme == "mock" or model_uri.startswith("mock://"):
        return MockProvider()
    return OpenAICompatProvider(config)
