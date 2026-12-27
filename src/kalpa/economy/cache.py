from __future__ import annotations

import hashlib
import json
from typing import Any

from kalpa.models import ModelResponse
from kalpa.storage.database import KalpaDatabase


def canonical_sha256(payload: Any) -> str:
    """Compute a deterministic SHA-256 hex digest from arbitrary JSON-serializable data."""
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ContentAddressableCache:
    """Two-tier (in-memory L1 + SQLite WAL L2) SHA-256 cache for models and judge verdicts."""

    def __init__(self, db: KalpaDatabase | None = None, *, enabled: bool = True) -> None:
        self.db = db
        self.enabled = enabled
        self._l1_models: dict[str, ModelResponse] = {}
        self._l1_judges: dict[str, dict[str, Any]] = {}
        self.hits: int = 0
        self.misses: int = 0

    @staticmethod
    def make_model_key(
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        trial_index: int = 0,
    ) -> str:
        """Build canonical SHA-256 key for an LLM completion request."""
        payload: dict[str, Any] = {
            "v": 1,
            "kind": "model",
            "model": model,
            "messages": messages,
            "temperature": round(temperature, 6),
            "tools": tools or [],
            "response_format": response_format or {},
        }
        if trial_index > 0:
            payload["trial_index"] = trial_index
        return canonical_sha256(payload)

    @staticmethod
    def make_judge_key(
        *,
        judge_model: str,
        assertion_kind: str,
        rubric: str,
        case_input: Any,
        output_text: str,
        context: str = "",
        threshold: float = 0.7,
        prompt_variant: str = "",
    ) -> str:
        """Build canonical SHA-256 key (v2) for a semantic judge evaluation."""
        payload: dict[str, Any] = {
            "v": 2,
            "kind": "judge",
            "judge_model": judge_model,
            "assertion_kind": assertion_kind,
            "rubric": rubric,
            "case_input": case_input,
            "output_text": output_text,
            "context": context,
            "threshold": round(threshold, 6),
        }
        if prompt_variant:
            payload["prompt_variant"] = prompt_variant
        return canonical_sha256(payload)

    def get_model_response(self, cache_key: str) -> ModelResponse | None:
        """Return a cached ModelResponse if present, updating hit metrics."""
        if not self.enabled:
            self.misses += 1
            return None

        if cache_key in self._l1_models:
            self.hits += 1
            cached = self._l1_models[cache_key].model_copy(deep=True)
            cached.cache_hit = True
            return cached

        if self.db is not None:
            entry = self.db.get_cache_entry(cache_key)
            if entry is not None and entry["kind"] == "model":
                self.hits += 1
                resp = ModelResponse.model_validate(entry["payload"])
                resp.cache_hit = True
                self._l1_models[cache_key] = resp
                return resp.model_copy(deep=True)

        self.misses += 1
        return None

    def set_model_response(
        self,
        cache_key: str,
        response: ModelResponse,
        *,
        credits_saved: float = 0.0,
    ) -> None:
        """Store a ModelResponse in L1 and L2 caches."""
        if not self.enabled:
            return
        to_store = response.model_copy(deep=True)
        to_store.cache_hit = False
        self._l1_models[cache_key] = to_store
        if self.db is not None:
            self.db.put_cache_entry(
                cache_key,
                kind="model",
                model=response.model,
                payload=to_store.model_dump(mode="json"),
                tokens_saved=response.usage.total_tokens,
                credits_saved=credits_saved,
            )

    def get_judge_verdict(self, cache_key: str) -> dict[str, Any] | None:
        """Return a cached judge verdict payload if present."""
        if not self.enabled:
            self.misses += 1
            return None

        if cache_key in self._l1_judges:
            self.hits += 1
            return dict(self._l1_judges[cache_key])

        if self.db is not None:
            entry = self.db.get_cache_entry(cache_key)
            if entry is not None and entry["kind"] == "judge":
                self.hits += 1
                payload = dict(entry["payload"])
                self._l1_judges[cache_key] = payload
                return dict(payload)

        self.misses += 1
        return None

    def set_judge_verdict(
        self,
        cache_key: str,
        *,
        judge_model: str,
        verdict: dict[str, Any],
        tokens_saved: int = 0,
        credits_saved: float = 0.0,
    ) -> None:
        """Persist a judge verdict in L1 and L2 caches."""
        if not self.enabled:
            return
        self._l1_judges[cache_key] = dict(verdict)
        if self.db is not None:
            self.db.put_cache_entry(
                cache_key,
                kind="judge",
                model=judge_model,
                payload=verdict,
                tokens_saved=tokens_saved,
                credits_saved=credits_saved,
            )
