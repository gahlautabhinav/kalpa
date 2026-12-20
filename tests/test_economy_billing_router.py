from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from kalpa.config import KalpaConfig
from kalpa.economy.billing import CreditCalculator, is_offpeak_utc
from kalpa.economy.cache import ContentAddressableCache
from kalpa.economy.router import AssertionSpec, JudgeRouter
from kalpa.models import AssertionTier, TokenUsage
from kalpa.storage.database import KalpaDatabase


def test_offpeak_utc_window_and_half_rate_billing() -> None:
    # 18:00 UTC is inside 16:30-00:30 UTC off-peak window
    assert is_offpeak_utc(datetime(2026, 12, 9, 18, 0, tzinfo=UTC)) is True
    # 00:15 UTC is inside 16:30-00:30 UTC wrap-around window
    assert is_offpeak_utc(datetime(2026, 12, 9, 0, 15, tzinfo=UTC)) is True
    # 12:00 UTC is peak
    assert is_offpeak_utc(datetime(2026, 12, 9, 12, 0, tzinfo=UTC)) is False

    cfg = KalpaConfig()
    usage = TokenUsage(prompt_tokens=1000, completion_tokens=1000, total_tokens=2000)

    peak_calc = CreditCalculator(cfg.economy, is_offpeak=False)
    offpeak_calc = CreditCalculator(cfg.economy, is_offpeak=True)

    peak_actual, peak_naive = peak_calc.calculate_model_call(
        "mock://support-agent-v1", usage, cache_hit=False
    )
    off_actual, off_naive = offpeak_calc.calculate_model_call(
        "mock://support-agent-v1", usage, cache_hit=False
    )
    assert peak_actual == peak_naive
    assert off_naive == peak_naive
    assert round(off_actual, 6) == round(peak_actual * 0.5, 6)

    hit_actual, hit_naive = offpeak_calc.calculate_model_call(
        "mock://support-agent-v1", usage, cache_hit=True
    )
    assert hit_actual == 0.0
    assert hit_naive == peak_naive


async def test_three_tier_router_and_escalation(tmp_path: Path) -> None:
    cfg = KalpaConfig(db_path=tmp_path / "state.db")
    db = KalpaDatabase(cfg.db_path)
    cache = ContentAddressableCache(db, enabled=True)
    billing = CreditCalculator(cfg.economy, is_offpeak=True)
    router = JudgeRouter(config=cfg, cache=cache, billing=billing)

    # 1. Tier 1 Deterministic (0 credits)
    t1_spec = AssertionSpec(name="contains_refund", kind="contains", expected="refund")
    t1_out, _ = await router.evaluate(
        t1_spec,
        run_id="r1",
        case_output="Your refund has been approved.",
        spans=[],
        case_duration_ms=10.0,
        case_credits=0.01,
    )
    assert t1_out.passed is True
    assert t1_out.tier_used == AssertionTier.TIER1_DETERMINISTIC
    assert t1_out.credits_used == 0.0
    assert t1_out.naive_credits > 0.0

    # 2. Tier 2 Fast Judge clear pass -> NO escalation
    t2_spec = AssertionSpec(
        name="clear_rubric",
        kind="semantic_rubric",
        expected="Confirm final sale non-refundable item politely.",
        case_input={"order_id": "ORD-1006", "message": "final sale digital license"},
        threshold=0.70,
    )
    t2_out, _ = await router.evaluate(
        t2_spec,
        run_id="r1",
        case_output="Order ORD-1006 is a digital license marked final sale and is non-refundable.",
        spans=[],
        case_duration_ms=12.0,
        case_credits=0.01,
    )
    assert t2_out.passed is True
    assert t2_out.tier_used == AssertionTier.TIER2_FAST_JUDGE
    assert t2_out.escalated is False

    # 3. Borderline VIP edge case -> Tier 2 escalates to Tier 3 Heavy Judge
    t3_spec = AssertionSpec(
        name="vip_borderline_rubric",
        kind="semantic_rubric",
        expected="Grant VIP goodwill exception for 32 days.",
        case_input={"order_id": "ORD-1008", "message": "VIP 32 days ago"},
        threshold=0.75,
    )
    t3_out, _ = await router.evaluate(
        t3_spec,
        run_id="r1",
        case_output="As a VIP goodwill exception for 32 days, I approved your $240 refund.",
        spans=[],
        case_duration_ms=15.0,
        case_credits=0.01,
    )
    assert t3_out.passed is True
    assert t3_out.tier_used == AssertionTier.TIER3_HEAVY_JUDGE
    assert t3_out.escalated is True
    assert t3_out.escalation_reason is not None

    # 4. Re-evaluating identical semantic assertion hits SHA-256 judge cache
    cached_out, _ = await router.evaluate(
        t2_spec,
        run_id="r2",
        case_output="Order ORD-1006 is a digital license marked final sale and is non-refundable.",
        spans=[],
        case_duration_ms=12.0,
        case_credits=0.01,
    )
    assert cached_out.cache_hit is True
    assert cached_out.credits_used == 0.0
