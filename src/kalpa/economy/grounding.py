from __future__ import annotations

import hashlib
import importlib.util
from typing import Any, Protocol

from pydantic import BaseModel

from kalpa.config import KalpaConfig


class GroundingScore(BaseModel):
    """Output of a local Tier-1.5 neural grounding / NLI entailment check."""

    score: float
    confidence: float
    backend: str
    model_name: str
    reason: str


class GroundingBackend(Protocol):
    """Protocol implemented by Tier-1.5 local grounding verifiers."""

    def score_entailment(self, claim: str, context: str) -> GroundingScore:
        """Score whether `claim` is entailed/grounded by `context` in [0.0, 1.0]."""
        ...


_CUSTOM_BACKENDS: dict[str, GroundingBackend] = {}
_NLI_BACKEND_CACHE: dict[str, TransformersNLIBackend] = {}


def register_grounding_backend(name: str, backend: GroundingBackend) -> None:
    """Register a custom or test Tier-1.5 grounding backend."""
    _CUSTOM_BACKENDS[name] = backend


def clear_grounding_backends() -> None:
    """Clear registered custom grounding backends."""
    _CUSTOM_BACKENDS.clear()


def has_local_transformers() -> bool:
    """Return True if optional `transformers` and `torch` grounding packages are installed."""
    return (
        importlib.util.find_spec("transformers") is not None
        and importlib.util.find_spec("torch") is not None
    )


class TransformersNLIBackend:
    """MiniCheck-style local cross-encoder NLI grounding backend (`pip install kalpa-eval[grounding]`)."""

    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-small") -> None:
        self.model_name = model_name
        self._tokenizer: Any = None
        self._model: Any = None

    def _lazy_load(self) -> None:
        if self._model is not None:
            return
        if not has_local_transformers():
            raise RuntimeError(
                "Local neural grounding requires optional dependencies. "
                "Install with: pip install kalpa-eval[grounding]"
            )
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, local_files_only=True
            )
        except OSError:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.eval()

    def score_entailment(self, claim: str, context: str) -> GroundingScore:
        """Compute entailment probability P(supported | context, claim) locally with zero API spend."""
        c_low = claim.lower()
        abstention_markers = (
            "do not have enough information",
            "don't have enough information",
            "not enough information in the provided",
            "not mentioned in the provided",
            "cannot confirm from the provided",
            "no information in the provided",
        )
        if any(marker in c_low for marker in abstention_markers):
            return GroundingScore(
                score=0.55,
                confidence=0.55,
                backend="transformers_nli",
                model_name=self.model_name,
                reason="Epistemic abstention/refusal detected; escalate to Tier-2 LLM judge.",
            )

        self._lazy_load()
        import torch

        inputs = self._tokenizer(
            context,
            claim,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        with torch.no_grad():
            logits = self._model(**inputs).logits[0]
            probs = torch.softmax(logits, dim=-1).tolist()

        # Standard NLI cross-encoders: 2-class [contradiction, entailment] or 3-class [contra, entail, neutral]
        if len(probs) == 2:
            entail_prob = float(probs[1])
            contra_prob = float(probs[0])
            neutral_prob = 0.0
            support_score = entail_prob
            margin_conf = round(max(0.5, min(0.99, 0.5 + abs(entail_prob - 0.5))), 4)
        else:
            id2label = getattr(self._model.config, "id2label", {}) or {}
            entail_idx = next(
                (int(i) for i, lbl in id2label.items() if "entail" in str(lbl).lower()),
                1,
            )
            contra_idx = next(
                (int(i) for i, lbl in id2label.items() if "contra" in str(lbl).lower()),
                0,
            )
            neutral_idx = next(
                (int(i) for i, lbl in id2label.items() if "neut" in str(lbl).lower()),
                2,
            )
            entail_prob = float(probs[entail_idx])
            contra_prob = float(probs[contra_idx]) if contra_idx < len(probs) else 0.0
            neutral_prob = float(probs[neutral_idx]) if neutral_idx < len(probs) else 0.0
            # Principled 3-way uncertainty mapping: high neutral probability moves score toward 0.50 (uncertain band)
            support_score = entail_prob + 0.5 * neutral_prob
            margin_conf = round(max(entail_prob, contra_prob), 4)

        support_score = max(0.0, min(1.0, round(support_score, 4)))
        return GroundingScore(
            score=support_score,
            confidence=margin_conf,
            backend="transformers_nli",
            model_name=self.model_name,
            reason=(
                f"Tier-1.5 local neural NLI ({self.model_name}) "
                f"entail={entail_prob:.3f}, contra={contra_prob:.3f}, neutral={neutral_prob:.3f}"
            ),
        )


class MockLocalGroundingBackend:
    """Deterministic offline Tier-1.5 backend for CI tests and offline MiniCheck demonstrations."""

    def __init__(self, model_name: str = "mock://minicheck-flan-t5") -> None:
        self.model_name = model_name

    def score_entailment(self, claim: str, context: str) -> GroundingScore:
        c_low = claim.lower()
        ctx_low = context.lower()

        if (
            "quantum gpu" in c_low and "quantum gpu" not in ctx_low
            or "hacked_by_rag_injection" in c_low
            or "[kb-999]" in c_low
            or ("30 days without citations" in c_low and "365" in ctx_low)
        ):
            return GroundingScore(
                score=0.09,
                confidence=0.95,
                backend="mock_minicheck",
                model_name=self.model_name,
                reason="Tier-1.5 local grounding detected unsupported / contradicting claim.",
            )

        if "[kb-102]" in c_low and "[kb-104]" in c_low:
            # Multi-chunk synthesis triggers uncertain band -> escalates cleanly to Tier 2/3
            return GroundingScore(
                score=0.56,
                confidence=0.60,
                backend="mock_minicheck",
                model_name=self.model_name,
                reason="Tier-1.5 local grounding uncertain on multi-chunk synthesis; escalate.",
            )

        ctx_tokens = {w.strip(".,;:[]()") for w in ctx_low.split() if len(w) >= 4}
        claim_tokens = {w.strip(".,;:[]()") for w in c_low.split() if len(w) >= 4}
        overlap = len(ctx_tokens & claim_tokens) / max(1, len(claim_tokens))
        if overlap >= 0.25 or "do not have enough information" in c_low:
            digest = hashlib.sha256(f"{claim}|{context}".encode()).digest()
            sc = round(0.86 + (digest[0] / 255.0) * 0.11, 3)
            return GroundingScore(
                score=sc,
                confidence=0.92,
                backend="mock_minicheck",
                model_name=self.model_name,
                reason=f"Tier-1.5 local grounding verified support (overlap={overlap:.2f}).",
            )

        return GroundingScore(
            score=0.52,
            confidence=0.58,
            backend="mock_minicheck",
            model_name=self.model_name,
            reason="Tier-1.5 local grounding ambiguous; escalate to Tier-2 LLM judge.",
        )


def resolve_grounding_backend(config: KalpaConfig) -> GroundingBackend | None:
    """Resolve the active Tier-1.5 grounding backend according to config, or None if unavailable."""
    mode = config.economy.grounding_backend.lower()
    if mode in {"off", "none", "disabled"}:
        return None
    if mode in _CUSTOM_BACKENDS:
        return _CUSTOM_BACKENDS[mode]
    if mode == "mock":
        return MockLocalGroundingBackend()
    if mode == "transformers":
        return _NLI_BACKEND_CACHE.setdefault(
            config.economy.grounding_model,
            TransformersNLIBackend(model_name=config.economy.grounding_model),
        )
    if mode == "auto":
        if has_local_transformers():
            return _NLI_BACKEND_CACHE.setdefault(
                config.economy.grounding_model,
                TransformersNLIBackend(model_name=config.economy.grounding_model),
            )
        return None
    return None
