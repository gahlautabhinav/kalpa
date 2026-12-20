from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from kalpa.models import ModelResponse, TokenUsage, ToolCall

__all__ = ["BaseProvider", "ModelResponse", "TokenUsage", "ToolCall"]


@runtime_checkable
class BaseProvider(Protocol):
    """Protocol implemented by all kalpa LLM provider adapters."""

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> ModelResponse:
        """Execute a chat/completion request and return a normalized ModelResponse."""
        ...
