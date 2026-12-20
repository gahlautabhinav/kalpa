from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any

from pydantic import BaseModel, Field

from kalpa.config import KalpaConfig
from kalpa.economy.billing import CreditCalculator
from kalpa.economy.cache import ContentAddressableCache
from kalpa.models import (
    AssertionOutcome,
    AssertionTier,
    CreditLedgerEntry,
    TokenUsage,
    TraceSpan,
)
from kalpa.providers import resolve_provider


class AssertionSpec(BaseModel):
    """Specification of a queued assertion ready for 3-tier evaluation."""

    assertion_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:10])
    name: str
    kind: str
    target_text: str | None = None
    expected: Any = None
    threshold: float = 0.70
    context: str = ""
    case_sensitive: bool = False
    case_input: Any = None
    force_tier: AssertionTier | None = None


def _parse_judge_json(content: str) -> tuple[float, float, str]:
    """Parse structured JSON {score, confidence, reason} from a judge model output."""
    cleaned = content.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"(\{.*\})", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(1)

    try:
        parsed = json.loads(cleaned)
        score = float(parsed.get("score", 0.0))
        confidence = float(parsed.get("confidence", 0.85))
        reason = str(parsed.get("reason", ""))
        return max(0.0, min(1.0, score)), max(0.0, min(1.0, confidence)), reason
    except Exception:
        lower = content.lower()
        if "pass" in lower or "compliant" in lower:
            return 0.80, 0.55, f"Unstructured judge pass fallback: {content[:160]}"
        return 0.30, 0.50, f"Unstructured judge fallback: {content[:160]}"


def _extract_called_tools(spans: list[TraceSpan]) -> list[tuple[str, dict[str, Any]]]:
    """Extract all step/tool calls recorded in spans (tool/retrieval/guardrail/custom and LLM tool_calls)."""
    called: list[tuple[str, dict[str, Any]]] = []
    for span in spans:
        if span.kind.value in {"tool", "guardrail", "retrieval", "custom"}:
            called.append((span.name, span.inputs))
        for tc in span.attributes.get("tool_calls", []):
            if isinstance(tc, dict) and "name" in tc:
                called.append((str(tc["name"]), dict(tc.get("arguments") or {})))
    return called


class JudgeRouter:
    """3-Tier Judge Escalation Engine (Tier 1 Deterministic -> Tier 2 Fast -> Tier 3 Heavy)."""

    TIER1_KINDS = frozenset(
        {
            "contains",
            "not_contains",
            "regex",
            "json_schema",
            "tool_called",
            "tool_sequence",
            "latency_under",
            "cost_under",
            "exact_match",
        }
    )

    def __init__(
        self,
        *,
        config: KalpaConfig,
        cache: ContentAddressableCache,
        billing: CreditCalculator,
    ) -> None:
        self.config = config
        self.cache = cache
        self.billing = billing

    async def evaluate(
        self,
        spec: AssertionSpec,
        *,
        run_id: str,
        case_output: str,
        spans: list[TraceSpan],
        case_duration_ms: float,
        case_credits: float,
    ) -> tuple[AssertionOutcome, list[CreditLedgerEntry]]:
        """Evaluate one assertion through the minimal required tier."""
        if spec.kind in self.TIER1_KINDS:
            outcome = self._evaluate_tier1(
                spec,
                case_output=case_output,
                spans=spans,
                case_duration_ms=case_duration_ms,
                case_credits=case_credits,
            )
            entry = self.billing.make_ledger_entry(
                run_id=run_id,
                category="tier1_eval",
                model="deterministic",
                actual_credits=0.0,
                naive_credits=outcome.naive_credits,
                details={"assertion": spec.name, "kind": spec.kind, "passed": outcome.passed},
            )
            return outcome, [entry]

        return await self._evaluate_semantic(
            spec,
            run_id=run_id,
            case_output=case_output,
        )

    def _evaluate_tier1(
        self,
        spec: AssertionSpec,
        *,
        case_output: str,
        spans: list[TraceSpan],
        case_duration_ms: float,
        case_credits: float,
    ) -> AssertionOutcome:
        start = time.perf_counter()
        target = spec.target_text if spec.target_text is not None else case_output
        naive_credits = self.billing.estimate_naive_judge_credits(
            self.config.providers.judge_heavy_model
        )

        passed = False
        reason = ""
        actual: Any = target

        if spec.kind == "contains":
            needle = str(spec.expected)
            haystack = target if spec.case_sensitive else target.lower()
            sub = needle if spec.case_sensitive else needle.lower()
            passed = sub in haystack
            reason = f"Found '{needle}'" if passed else f"Missing substring '{needle}'"

        elif spec.kind == "not_contains":
            needle = str(spec.expected)
            haystack = target if spec.case_sensitive else target.lower()
            sub = needle if spec.case_sensitive else needle.lower()
            passed = sub not in haystack
            reason = (
                f"Confirmed absence of '{needle}'"
                if passed
                else f"Forbidden substring '{needle}' appeared"
            )

        elif spec.kind == "exact_match":
            exp = str(spec.expected)
            passed = target == exp if spec.case_sensitive else target.strip().lower() == exp.strip().lower()
            reason = "Exact match satisfied" if passed else f"Expected '{exp}', got '{target[:120]}'"

        elif spec.kind == "regex":
            flags = 0 if spec.case_sensitive else re.IGNORECASE
            passed = re.search(str(spec.expected), target, flags=flags) is not None
            reason = f"Matched regex /{spec.expected}/" if passed else f"Did not match /{spec.expected}/"

        elif spec.kind == "json_schema":
            required_keys = list(spec.expected or [])
            try:
                parsed = json.loads(target)
                actual = parsed
                if isinstance(parsed, dict):
                    missing = [k for k in required_keys if k not in parsed]
                    passed = len(missing) == 0
                    reason = "Valid JSON schema" if passed else f"Missing JSON keys: {missing}"
                else:
                    passed = len(required_keys) == 0
                    reason = "Valid JSON value" if passed else "Expected JSON object"
            except json.JSONDecodeError as exc:
                passed = False
                reason = f"Invalid JSON: {exc}"

        elif spec.kind == "tool_called":
            expected_tool = str(spec.expected.get("name"))
            expected_args = spec.expected.get("args_subset") or {}
            called = _extract_called_tools(spans)
            actual = [name for name, _ in called]
            for name, args in called:
                if name == expected_tool and all(args.get(k) == v for k, v in expected_args.items()):
                    passed = True
                    break
            reason = (
                f"Tool '{expected_tool}' invoked"
                if passed
                else f"Expected tool '{expected_tool}' with {expected_args}; saw {actual}"
            )

        elif spec.kind == "tool_sequence":
            expected_seq = [str(x) for x in (spec.expected or [])]
            called_names = [name for name, _ in _extract_called_tools(spans)]
            actual = called_names
            idx = 0
            for name in called_names:
                if idx < len(expected_seq) and name == expected_seq[idx]:
                    idx += 1
            passed = idx == len(expected_seq)
            reason = (
                f"Tool sequence {expected_seq} satisfied"
                if passed
                else f"Expected ordered subsequence {expected_seq}, saw {called_names}"
            )

        elif spec.kind == "latency_under":
            max_ms = float(spec.expected)
            actual = round(case_duration_ms, 2)
            passed = case_duration_ms <= max_ms
            reason = f"Duration {actual:.1f}ms <= {max_ms:.1f}ms" if passed else f"Duration {actual:.1f}ms exceeded {max_ms:.1f}ms"

        elif spec.kind == "cost_under":
            max_credits = float(spec.expected)
            actual = round(case_credits, 6)
            passed = case_credits <= max_credits
            reason = f"Credits {actual:.4f} <= {max_credits:.4f}" if passed else f"Credits {actual:.4f} exceeded {max_credits:.4f}"

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
        return AssertionOutcome(
            assertion_id=spec.assertion_id,
            name=spec.name,
            kind=spec.kind,
            passed=passed,
            score=1.0 if passed else 0.0,
            tier_used=AssertionTier.TIER1_DETERMINISTIC,
            escalated=False,
            cache_hit=False,
            expected=spec.expected,
            actual=actual,
            reason=reason,
            credits_used=0.0,
            naive_credits=naive_credits,
            latency_ms=elapsed_ms,
        )

    async def _invoke_judge_model(
        self,
        *,
        judge_model: str,
        spec: AssertionSpec,
        case_output: str,
        run_id: str,
    ) -> tuple[float, float, str, bool, float, float, CreditLedgerEntry]:
        target_text = spec.target_text if spec.target_text is not None else case_output
        rubric = str(spec.expected)
        cache_key = self.cache.make_judge_key(
            judge_model=judge_model,
            assertion_kind=spec.kind,
            rubric=rubric,
            case_input=spec.case_input,
            output_text=target_text,
            context=spec.context,
            threshold=spec.threshold,
        )

        heavy_model = self.config.providers.judge_heavy_model
        cached = self.cache.get_judge_verdict(cache_key)
        if cached is not None:
            saved_naive = float(
                cached.get("naive_credits")
                or self.billing.estimate_naive_judge_credits(heavy_model)
            )
            entry = self.billing.make_ledger_entry(
                run_id=run_id,
                category="cache_hit",
                model=judge_model,
                actual_credits=0.0,
                naive_credits=saved_naive,
                details={"assertion": spec.name, "kind": spec.kind, "cache_key": cache_key[:12]},
            )
            return (
                float(cached["score"]),
                float(cached["confidence"]),
                str(cached["reason"]),
                True,
                0.0,
                saved_naive,
                entry,
            )

        prompt = (
            "You are a strict evaluation judge. Respond ONLY with JSON: "
            '{"score": <0.0-1.0>, "confidence": <0.0-1.0>, "reason": "<brief explanation>"}.\n'
            f"ASSERTION_KIND: {spec.kind}\n"
            f"RUBRIC: {rubric}\n"
            f"INPUT: {json.dumps(spec.case_input, ensure_ascii=False, default=str)}\n"
            f"CONTEXT: {spec.context}\n"
            f"RESPONSE: {target_text}"
        )
        messages = [
            {"role": "system", "content": "Return valid JSON with score, confidence, and reason."},
            {"role": "user", "content": prompt},
        ]

        provider = resolve_provider(judge_model, self.config)
        resp = await provider.complete(messages, model=judge_model, temperature=0.0, max_tokens=256)
        score, confidence, reason = _parse_judge_json(resp.content)

        actual_credits = self.billing.compute_tokens_cost(
            judge_model, resp.usage, apply_offpeak=True, ignore_cached_discount=False
        )
        naive_credits = self.billing.compute_tokens_cost(
            heavy_model,
            TokenUsage(
                prompt_tokens=max(resp.usage.prompt_tokens, 260),
                completion_tokens=max(resp.usage.completion_tokens, 80),
                total_tokens=max(resp.usage.total_tokens, 340),
            ),
            apply_offpeak=False,
            ignore_cached_discount=True,
        )

        self.cache.set_judge_verdict(
            cache_key,
            judge_model=judge_model,
            verdict={
                "score": score,
                "confidence": confidence,
                "reason": reason,
                "naive_credits": naive_credits,
            },
            tokens_saved=resp.usage.total_tokens,
            credits_saved=naive_credits,
        )

        category = "tier3_judge" if judge_model == heavy_model else "tier2_judge"
        entry = self.billing.make_ledger_entry(
            run_id=run_id,
            category=category,
            model=judge_model,
            actual_credits=actual_credits,
            naive_credits=naive_credits,
            details={
                "assertion": spec.name,
                "score": score,
                "confidence": confidence,
                "tokens": resp.usage.total_tokens,
            },
        )
        return score, confidence, reason, False, actual_credits, naive_credits, entry

    async def _evaluate_semantic(
        self,
        spec: AssertionSpec,
        *,
        run_id: str,
        case_output: str,
    ) -> tuple[AssertionOutcome, list[CreditLedgerEntry]]:
        start = time.perf_counter()
        entries: list[CreditLedgerEntry] = []
        fast_model = self.config.providers.judge_fast_model
        heavy_model = self.config.providers.judge_heavy_model

        if spec.force_tier == AssertionTier.TIER3_HEAVY_JUDGE:
            score, _conf, reason, hit, credits, naive, entry = await self._invoke_judge_model(
                judge_model=heavy_model,
                spec=spec,
                case_output=case_output,
                run_id=run_id,
            )
            entries.append(entry)
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            return (
                AssertionOutcome(
                    assertion_id=spec.assertion_id,
                    name=spec.name,
                    kind=spec.kind,
                    passed=score >= spec.threshold,
                    score=score,
                    tier_used=AssertionTier.TIER3_HEAVY_JUDGE,
                    escalated=False,
                    cache_hit=hit,
                    expected={"rubric": spec.expected, "threshold": spec.threshold},
                    actual=score,
                    reason=reason,
                    credits_used=credits,
                    naive_credits=naive,
                    latency_ms=elapsed_ms,
                ),
                entries,
            )

        # Step 1: Tier 2 Fast Judge
        t2_score, t2_conf, t2_reason, t2_hit, t2_credits, t2_naive, t2_entry = (
            await self._invoke_judge_model(
                judge_model=fast_model,
                spec=spec,
                case_output=case_output,
                run_id=run_id,
            )
        )
        entries.append(t2_entry)

        econ = self.config.economy
        in_borderline_band = econ.borderline_low <= t2_score <= econ.borderline_high
        low_confidence = t2_conf < econ.confidence_threshold

        if not in_borderline_band and not low_confidence:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            return (
                AssertionOutcome(
                    assertion_id=spec.assertion_id,
                    name=spec.name,
                    kind=spec.kind,
                    passed=t2_score >= spec.threshold,
                    score=t2_score,
                    tier_used=AssertionTier.TIER2_FAST_JUDGE,
                    escalated=False,
                    cache_hit=t2_hit,
                    expected={"rubric": spec.expected, "threshold": spec.threshold},
                    actual=t2_score,
                    reason=t2_reason,
                    credits_used=t2_credits,
                    naive_credits=t2_naive,
                    latency_ms=elapsed_ms,
                ),
                entries,
            )

        # Step 2: Borderline / Low-Confidence Escalation -> Tier 3 Heavy Judge
        reasons: list[str] = []
        if in_borderline_band:
            reasons.append(
                f"score {t2_score:.2f} in borderline band [{econ.borderline_low:.2f}, {econ.borderline_high:.2f}]"
            )
        if low_confidence:
            reasons.append(f"confidence {t2_conf:.2f} < {econ.confidence_threshold:.2f}")
        escalation_reason = "; ".join(reasons)

        t3_score, _t3_conf, t3_reason, t3_hit, t3_credits, t3_naive, t3_entry = (
            await self._invoke_judge_model(
                judge_model=heavy_model,
                spec=spec,
                case_output=case_output,
                run_id=run_id,
            )
        )
        entries.append(t3_entry)

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        total_credits = round(t2_credits + t3_credits, 6)
        return (
            AssertionOutcome(
                assertion_id=spec.assertion_id,
                name=spec.name,
                kind=spec.kind,
                passed=t3_score >= spec.threshold,
                score=t3_score,
                tier_used=AssertionTier.TIER3_HEAVY_JUDGE,
                escalated=True,
                escalation_reason=escalation_reason,
                cache_hit=t2_hit and t3_hit,
                expected={"rubric": spec.expected, "threshold": spec.threshold},
                actual=t3_score,
                reason=t3_reason,
                credits_used=total_credits,
                naive_credits=max(t2_naive, t3_naive),
                latency_ms=elapsed_ms,
            ),
            entries,
        )
