from __future__ import annotations

import asyncio
import json
import os
import time
from typing import Any

import httpx

from kalpa.config import KalpaConfig
from kalpa.models import ModelResponse, TokenUsage, ToolCall


def parse_model_uri(model_uri: str) -> tuple[str, str]:
    """Split 'scheme://model_name' into (scheme, model_name), defaulting to openai."""
    if "://" in model_uri:
        scheme, model_name = model_uri.split("://", 1)
        return scheme.lower(), model_name
    if model_uri.startswith("deepseek"):
        return "deepseek", model_uri
    if model_uri.startswith("claude"):
        return "anthropic", model_uri
    if model_uri.startswith("gemini"):
        return "gemini", model_uri
    return "openai", model_uri


class OpenAICompatProvider:
    """Async httpx adapter for OpenAI-compatible, DeepSeek, Anthropic, Gemini, and Ollama APIs."""

    def __init__(self, config: KalpaConfig) -> None:
        self.config = config

    def _resolve_endpoint_and_key(self, scheme: str) -> tuple[str, str | None]:
        p = self.config.providers
        if scheme == "deepseek":
            return p.deepseek_base_url.rstrip("/"), os.getenv("DEEPSEEK_API_KEY")
        if scheme == "ollama":
            return p.ollama_base_url.rstrip("/"), None
        if scheme == "openrouter":
            return p.openrouter_base_url.rstrip("/"), os.getenv("OPENROUTER_API_KEY")
        if scheme == "anthropic":
            return p.anthropic_base_url.rstrip("/"), os.getenv("ANTHROPIC_API_KEY")
        if scheme == "gemini":
            return p.gemini_base_url.rstrip("/"), os.getenv("GEMINI_API_KEY")
        return p.openai_base_url.rstrip("/"), os.getenv("OPENAI_API_KEY") or os.getenv("KALPA_API_KEY")

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        logprobs: bool = False,
        top_logprobs: int | None = None,
        **kwargs: Any,
    ) -> ModelResponse:
        scheme, model_name = parse_model_uri(model)
        base_url, api_key = self._resolve_endpoint_and_key(scheme)

        if scheme in {"openai", "deepseek", "openrouter", "anthropic", "gemini"} and not api_key:
            raise RuntimeError(
                f"Missing API key for provider '{scheme}' (model '{model}'). "
                f"Set the provider API key env var or use 'mock://support-agent-v1' for offline runs."
            )

        if scheme == "anthropic":
            return await self._complete_anthropic(
                base_url=base_url,
                api_key=api_key or "",
                model_name=model_name,
                full_model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                tools=tools,
            )
        if scheme == "gemini":
            return await self._complete_gemini(
                base_url=base_url,
                api_key=api_key or "",
                model_name=model_name,
                full_model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )

        return await self._complete_openai_compat(
            scheme=scheme,
            base_url=base_url,
            api_key=api_key,
            model_name=model_name,
            full_model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            response_format=response_format,
            logprobs=logprobs,
            top_logprobs=top_logprobs,
        )

    async def _request_with_retries(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str],
        json_body: dict[str, Any],
    ) -> dict[str, Any]:
        retries = max(1, self.config.providers.max_retries)
        rate_limit_retries = max(retries, 5)
        timeout = self.config.providers.timeout_seconds
        last_exc: Exception | None = None

        async with httpx.AsyncClient(timeout=timeout) as client:
            for attempt in range(rate_limit_retries):
                try:
                    resp = await client.request(method, url, headers=headers, json=json_body)
                    if resp.status_code == 429 and attempt < rate_limit_retries - 1:
                        retry_after_raw = resp.headers.get("Retry-After")
                        try:
                            wait_s = float(retry_after_raw) if retry_after_raw else 2.5 * (2**attempt)
                        except ValueError:
                            wait_s = 2.5 * (2**attempt)
                        await asyncio.sleep(min(25.0, max(1.0, wait_s)))
                        continue
                    if resp.status_code in {500, 502, 503, 504} and attempt < retries - 1:
                        await asyncio.sleep(0.5 * (2**attempt))
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    if not isinstance(data, dict):
                        raise ValueError(f"Expected JSON object from {url}, got {type(data).__name__}")
                    return data
                except httpx.HTTPStatusError as exc:
                    last_exc = exc
                    if exc.response.status_code not in {429, 500, 502, 503, 504}:
                        raise
                    if attempt >= rate_limit_retries - 1:
                        raise
                except httpx.TransportError as exc:
                    last_exc = exc
                    if attempt < retries - 1:
                        await asyncio.sleep(0.5 * (2**attempt))
                        continue
                    raise
        raise RuntimeError(f"Provider request failed after {rate_limit_retries} attempts: {last_exc}")

    async def _complete_openai_compat(
        self,
        *,
        scheme: str,
        base_url: str,
        api_key: str | None,
        model_name: str,
        full_model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        tools: list[dict[str, Any]] | None,
        response_format: dict[str, Any] | None,
        logprobs: bool = False,
        top_logprobs: int | None = None,
    ) -> ModelResponse:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        body: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            body["tools"] = tools
        if response_format:
            body["response_format"] = response_format
        if logprobs:
            body["logprobs"] = True
            if top_logprobs is not None:
                body["top_logprobs"] = top_logprobs

        start = time.perf_counter()
        data = await self._request_with_retries(
            "POST",
            f"{base_url}/chat/completions",
            headers=headers,
            json_body=body,
        )
        latency_ms = (time.perf_counter() - start) * 1000.0

        choices = data.get("choices") or [{}]
        message = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
        content = str(message.get("content") or "")

        parsed_tools: list[ToolCall] = []
        for idx, tc in enumerate(message.get("tool_calls") or []):
            fn = tc.get("function", {})
            raw_args = fn.get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                args = {"raw": raw_args}
            parsed_tools.append(
                ToolCall(
                    id=str(tc.get("id") or f"tc_{idx}"),
                    name=str(fn.get("name") or "unknown"),
                    arguments=args,
                )
            )

        usage_raw = data.get("usage") or {}
        prompt_tokens = int(usage_raw.get("prompt_tokens", 0))
        completion_tokens = int(usage_raw.get("completion_tokens", 0))
        cached_tokens = int(
            usage_raw.get("prompt_cache_hit_tokens")
            or (usage_raw.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            or 0
        )
        total_tokens = int(usage_raw.get("total_tokens", prompt_tokens + completion_tokens))

        parsed_logprobs: list[dict[str, float]] = []
        parsed_logprob_tokens: list[str] = []
        raw_lp = (choices[0].get("logprobs") or {}) if isinstance(choices[0], dict) else {}
        for tok_entry in raw_lp.get("content") or []:
            if not isinstance(tok_entry, dict):
                continue
            dist: dict[str, float] = {}
            for candidate in tok_entry.get("top_logprobs") or []:
                if isinstance(candidate, dict) and "token" in candidate and "logprob" in candidate:
                    import math

                    dist[str(candidate["token"])] = round(math.exp(float(candidate["logprob"])), 6)
            if dist:
                parsed_logprobs.append(dist)
                parsed_logprob_tokens.append(str(tok_entry.get("token") or ""))

        return ModelResponse(
            content=content,
            model=full_model,
            provider=scheme,
            tool_calls=parsed_tools,
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached_tokens=cached_tokens,
                total_tokens=total_tokens,
            ),
            latency_ms=round(latency_ms, 2),
            logprobs=parsed_logprobs,
            logprob_tokens=parsed_logprob_tokens if all(t != "" for t in parsed_logprob_tokens) else [],
            raw=data,
        )

    async def _complete_anthropic(
        self,
        *,
        base_url: str,
        api_key: str,
        model_name: str,
        full_model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        tools: list[dict[str, Any]] | None,
    ) -> ModelResponse:
        system_parts = [str(m["content"]) for m in messages if m.get("role") == "system"]
        convo = [
            {"role": m.get("role", "user"), "content": str(m.get("content", ""))}
            for m in messages
            if m.get("role") != "system"
        ]
        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }
        body: dict[str, Any] = {
            "model": model_name,
            "messages": convo,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if system_parts:
            body["system"] = "\n".join(system_parts)
        if tools:
            body["tools"] = [
                {
                    "name": t.get("function", {}).get("name", t.get("name", "tool")),
                    "description": t.get("function", {}).get("description", ""),
                    "input_schema": t.get("function", {}).get("parameters", {"type": "object"}),
                }
                for t in tools
            ]

        start = time.perf_counter()
        data = await self._request_with_retries(
            "POST",
            f"{base_url}/messages",
            headers=headers,
            json_body=body,
        )
        latency_ms = (time.perf_counter() - start) * 1000.0

        text_parts: list[str] = []
        parsed_tools: list[ToolCall] = []
        for block in data.get("content") or []:
            if block.get("type") == "text":
                text_parts.append(str(block.get("text", "")))
            elif block.get("type") == "tool_use":
                parsed_tools.append(
                    ToolCall(
                        id=str(block.get("id", "tool_0")),
                        name=str(block.get("name", "unknown")),
                        arguments=dict(block.get("input") or {}),
                    )
                )

        usage_raw = data.get("usage") or {}
        prompt_tokens = int(usage_raw.get("input_tokens", 0))
        completion_tokens = int(usage_raw.get("output_tokens", 0))
        cached_tokens = int(usage_raw.get("cache_read_input_tokens", 0))

        return ModelResponse(
            content="\n".join(text_parts),
            model=full_model,
            provider="anthropic",
            tool_calls=parsed_tools,
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached_tokens=cached_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
            latency_ms=round(latency_ms, 2),
            raw=data,
        )

    async def _complete_gemini(
        self,
        *,
        base_url: str,
        api_key: str,
        model_name: str,
        full_model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
    ) -> ModelResponse:
        system_parts = [str(m["content"]) for m in messages if m.get("role") == "system"]
        contents = [
            {
                "role": "model" if m.get("role") == "assistant" else "user",
                "parts": [{"text": str(m.get("content", ""))}],
            }
            for m in messages
            if m.get("role") != "system"
        ]
        body: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        if system_parts:
            body["systemInstruction"] = {"parts": [{"text": "\n".join(system_parts)}]}

        start = time.perf_counter()
        data = await self._request_with_retries(
            "POST",
            f"{base_url}/models/{model_name}:generateContent?key={api_key}",
            headers={"Content-Type": "application/json"},
            json_body=body,
        )
        latency_ms = (time.perf_counter() - start) * 1000.0

        candidates = data.get("candidates") or [{}]
        parts = ((candidates[0].get("content") or {}).get("parts")) or []
        content = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))

        usage_raw = data.get("usageMetadata") or {}
        prompt_tokens = int(usage_raw.get("promptTokenCount", 0))
        completion_tokens = int(usage_raw.get("candidatesTokenCount", 0))
        cached_tokens = int(usage_raw.get("cachedContentTokenCount", 0))

        return ModelResponse(
            content=content,
            model=full_model,
            provider="gemini",
            tool_calls=[],
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached_tokens=cached_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
            latency_ms=round(latency_ms, 2),
            raw=data,
        )
