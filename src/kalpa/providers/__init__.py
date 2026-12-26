from __future__ import annotations

from collections.abc import Callable

from kalpa.config import KalpaConfig
from kalpa.providers.base import BaseProvider
from kalpa.providers.mock import MockProvider
from kalpa.providers.openai_compat import OpenAICompatProvider, parse_model_uri

__all__ = [
    "BaseProvider",
    "MockProvider",
    "OpenAICompatProvider",
    "parse_model_uri",
    "register_provider",
    "resolve_provider",
]

_CUSTOM_PROVIDER_FACTORIES: dict[str, Callable[[KalpaConfig], BaseProvider]] = {}


def register_provider(scheme: str, factory: Callable[[KalpaConfig], BaseProvider]) -> None:
    """Register a custom provider factory for a URI scheme (e.g., 'hf')."""
    _CUSTOM_PROVIDER_FACTORIES[scheme.lower()] = factory


def resolve_provider(model_uri: str, config: KalpaConfig) -> BaseProvider:
    """Resolve the appropriate BaseProvider implementation for a model URI."""
    scheme, _ = parse_model_uri(model_uri)
    if scheme in _CUSTOM_PROVIDER_FACTORIES:
        return _CUSTOM_PROVIDER_FACTORIES[scheme](config)
    if scheme == "mock" or model_uri.startswith("mock://"):
        return MockProvider()
    return OpenAICompatProvider(config)
