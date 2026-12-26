from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from kalpa.config import EconomyConfig
from kalpa.models import CreditLedgerEntry, TokenUsage


@dataclass(frozen=True)
class ModelPricing:
    """Credit pricing per 1,000 tokens (1 credit == $0.001 USD equivalent)."""

    input_per_1k: float
    cached_input_per_1k: float
    output_per_1k: float


# DeepSeek-inspired unit-economics pricing table (credits per 1K tokens)
MODEL_PRICING_TABLE: dict[str, ModelPricing] = {
    "deepseek-chat": ModelPricing(0.27, 0.07, 1.10),
    "deepseek-reasoner": ModelPricing(0.55, 0.14, 2.19),
    "mock://support-agent-v1": ModelPricing(0.27, 0.07, 1.10),
    "mock://support-agent-v2-regressed": ModelPricing(0.27, 0.07, 1.10),
    "mock://rag-agent-v1": ModelPricing(0.27, 0.07, 1.10),
    "mock://rag-agent-v2-regressed": ModelPricing(0.27, 0.07, 1.10),
    "mock://sql-agent-v1": ModelPricing(0.27, 0.07, 1.10),
    "mock://sql-agent-v2-regressed": ModelPricing(0.27, 0.07, 1.10),
    "mock://judge-fast": ModelPricing(0.14, 0.04, 0.28),
    "mock://judge-heavy": ModelPricing(0.55, 0.14, 2.19),
    "gpt-4o-mini": ModelPricing(0.15, 0.075, 0.60),
    "gpt-4o": ModelPricing(2.50, 1.25, 10.00),
    "claude-3-5-haiku-latest": ModelPricing(0.80, 0.08, 4.00),
    "claude-3-5-sonnet-latest": ModelPricing(3.00, 0.30, 15.00),
    "gemini-2.5-flash": ModelPricing(0.15, 0.0375, 0.60),
    "gemini-2.5-pro": ModelPricing(1.25, 0.31, 10.00),
    "Qwen/Qwen2.5-1.5B-Instruct": ModelPricing(0.05, 0.015, 0.15),
    "Qwen/Qwen2.5-3B-Instruct": ModelPricing(0.10, 0.03, 0.30),
    "Qwen/Qwen2.5-7B-Instruct": ModelPricing(0.30, 0.08, 0.90),
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B": ModelPricing(0.55, 0.14, 2.19),
    "ollama": ModelPricing(0.0, 0.0, 0.0),
}

DEFAULT_PRICING = ModelPricing(0.30, 0.08, 1.20)


def _parse_hhmm(value: str) -> int:
    parts = value.strip().split(":")
    hours = int(parts[0])
    minutes = int(parts[1]) if len(parts) > 1 else 0
    return hours * 60 + minutes


def is_offpeak_utc(
    now: datetime | None = None,
    *,
    start_hhmm: str = "16:30",
    end_hhmm: str = "00:30",
) -> bool:
    """Return True when current UTC time falls inside the off-peak batch window."""
    current = (now or datetime.now(UTC)).astimezone(UTC)
    minute_of_day = current.hour * 60 + current.minute
    start_m = _parse_hhmm(start_hhmm)
    end_m = _parse_hhmm(end_hhmm)
    if start_m <= end_m:
        return start_m <= minute_of_day < end_m
    return minute_of_day >= start_m or minute_of_day < end_m


def lookup_pricing(model: str) -> ModelPricing:
    """Resolve pricing rates for a model URI or bare model name."""
    if model in MODEL_PRICING_TABLE:
        return MODEL_PRICING_TABLE[model]
    if model.startswith("ollama://"):
        return MODEL_PRICING_TABLE["ollama"]
    bare = model.split("://", 1)[-1]
    if bare in MODEL_PRICING_TABLE:
        return MODEL_PRICING_TABLE[bare]
    for key, pricing in MODEL_PRICING_TABLE.items():
        if bare.startswith(key):
            return pricing
    return DEFAULT_PRICING


class CreditCalculator:
    """Peak vs. off-peak credit calculator and naive-baseline savings tracker."""

    def __init__(
        self,
        economy_config: EconomyConfig,
        *,
        is_offpeak: bool | None = None,
        now_utc: datetime | None = None,
    ) -> None:
        self.config = economy_config
        if is_offpeak is not None:
            self.is_offpeak = is_offpeak
        elif economy_config.force_offpeak is not None:
            self.is_offpeak = economy_config.force_offpeak
        else:
            self.is_offpeak = is_offpeak_utc(
                now_utc,
                start_hhmm=economy_config.offpeak_start_utc,
                end_hhmm=economy_config.offpeak_end_utc,
            )
        self.rate_multiplier = economy_config.offpeak_rate_multiplier if self.is_offpeak else 1.0

    def compute_tokens_cost(
        self,
        model: str,
        usage: TokenUsage,
        *,
        apply_offpeak: bool = True,
        ignore_cached_discount: bool = False,
    ) -> float:
        """Compute credits for a given model and token usage."""
        pricing = lookup_pricing(model)
        cached = 0 if ignore_cached_discount else max(0, min(usage.cached_tokens, usage.prompt_tokens))
        uncached_prompt = max(0, usage.prompt_tokens - cached)
        raw_credits = (
            (uncached_prompt / 1000.0) * pricing.input_per_1k
            + (cached / 1000.0) * pricing.cached_input_per_1k
            + (max(0, usage.completion_tokens) / 1000.0) * pricing.output_per_1k
        )
        multiplier = self.rate_multiplier if apply_offpeak else 1.0
        return round(raw_credits * multiplier, 6)

    def calculate_model_call(
        self,
        model: str,
        usage: TokenUsage,
        *,
        cache_hit: bool,
    ) -> tuple[float, float]:
        """Return (actual_credits, naive_peak_uncached_credits) for a model completion."""
        naive_credits = self.compute_tokens_cost(
            model,
            usage,
            apply_offpeak=False,
            ignore_cached_discount=True,
        )
        if cache_hit:
            return 0.0, naive_credits
        actual_credits = self.compute_tokens_cost(
            model,
            usage,
            apply_offpeak=True,
            ignore_cached_discount=False,
        )
        return actual_credits, naive_credits

    def estimate_naive_judge_credits(
        self,
        heavy_model: str,
        *,
        prompt_tokens: int = 280,
        completion_tokens: int = 90,
    ) -> float:
        """Estimate credits for an uncached Peak Tier 3 heavy judge call."""
        return self.compute_tokens_cost(
            heavy_model,
            TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
            apply_offpeak=False,
            ignore_cached_discount=True,
        )

    def make_ledger_entry(
        self,
        *,
        run_id: str,
        category: str,
        model: str,
        actual_credits: float,
        naive_credits: float,
        details: dict[str, object] | None = None,
    ) -> CreditLedgerEntry:
        """Construct a CreditLedgerEntry recording actual vs. naive credits saved."""
        saved = max(0.0, round(naive_credits - actual_credits, 6))
        return CreditLedgerEntry(
            run_id=run_id,
            category=category,
            model=model,
            is_offpeak=self.is_offpeak,
            rate_multiplier=self.rate_multiplier,
            actual_credits=round(actual_credits, 6),
            naive_credits=round(naive_credits, 6),
            saved_credits=saved,
            details=details or {},
        )
