from __future__ import annotations

import asyncio
import json
import math
import re
import time
import uuid
from typing import Any

from pydantic import BaseModel, Field

from kalpa.config import KalpaConfig
from kalpa.core.trace_analyzer import analyze_trace
from kalpa.economy.billing import CreditCalculator
from kalpa.economy.cache import ContentAddressableCache
from kalpa.economy.calibration import build_simulated_annotator_prompts
from kalpa.economy.grounding import resolve_grounding_backend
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
    actual_state: dict[str, Any] | None = None
    objective: bool = False
    use_poll: bool | None = None
    symmetric_pairwise: bool | None = None
    baseline_text: str | None = None


def _parse_judge_json(content: str) -> tuple[float, float, str]:
    """Parse structured JSON {evidence/reason, score, confidence} from a judge output."""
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
        reason = str(parsed.get("evidence") or parsed.get("reason") or "")
        return max(0.0, min(1.0, score)), max(0.0, min(1.0, confidence)), reason
    except Exception:
        lower = content.lower()
        if "pass" in lower or "compliant" in lower:
            return 0.80, 0.55, f"Unstructured judge pass fallback: {content[:160]}"
        return 0.30, 0.50, f"Unstructured judge fallback: {content[:160]}"


def _compute_geval_logprob_score(
    logprobs: list[dict[str, float]],
    *,
    tokens: list[str] | None = None,
    content: str | None = None,
) -> tuple[float | None, float | None]:
    """Compute calibrated [0.0, 1.0] G-Eval expected score & confidence from JSON 'score' tokens only."""
    if not logprobs or not tokens or len(tokens) != len(logprobs):
        return None, None
    full_text = "".join(tokens)
    if content is not None and full_text != content:
        return None, None

    match = re.search(r'"score"\s*:\s*(-?\d+(?:\.\d+)?)', full_text)
    if not match:
        return None, None
    val_start, val_end = match.span(1)
    actual_str = match.group(1)
    try:
        actual_val = float(actual_str)
    except ValueError:
        return None, None
    if not (0.0 <= actual_val <= 1.0):
        return None, None

    spans: list[tuple[int, int]] = []
    pos = 0
    for tok in tokens:
        spans.append((pos, pos + len(tok)))
        pos += len(tok)

    score_idxs = [i for i, (s, e) in enumerate(spans) if e > val_start and s < val_end]
    if not score_idxs:
        return None, None

    for idx in score_idxs:
        s_tok, e_tok = spans[idx]
        ov_start = max(val_start, s_tok)
        ov_end = min(val_end, e_tok)
        ov_str = full_text[ov_start:ov_end]
        prefix = full_text[val_start:ov_start]
        suffix = full_text[ov_end:val_end]

        if ov_str == "." or (ov_str in {"0.", "1."} and suffix):
            continue
        if prefix.startswith("1."):
            continue
        if suffix.startswith(".") and suffix != ".0":
            continue

        lead_trim = ov_start - s_tok
        trail_trim = e_tok - ov_end
        unit_probs: dict[float, float] = {}
        for raw_cand, raw_p in logprobs[idx].items():
            p = float(raw_p)
            if p <= 0.0:
                continue
            end_cut = len(raw_cand) - trail_trim if trail_trim > 0 else len(raw_cand)
            cand = raw_cand[lead_trim:end_cut].strip() if end_cut > lead_trim else ""
            if not cand or not re.fullmatch(r"\d+(?:\.\d+)?", cand):
                continue
            if "." in cand and ("." in prefix or "." in suffix):
                continue
            try:
                val = float(prefix + cand + suffix)
            except ValueError:
                continue
            if 0.0 <= val <= 1.0:
                unit_probs[val] = unit_probs.get(val, 0.0) + p

        mass = sum(unit_probs.values())
        if mass < 0.25:
            continue
        if len(unit_probs) < 2 and mass < 0.90:
            continue

        norm = {v: p / mass for v, p in unit_probs.items()}
        expected = max(0.0, min(1.0, sum(v * p for v, p in norm.items())))
        entropy = -sum(p * math.log(p) for p in norm.values() if p > 0.0)
        max_ent = math.log(max(5, len(norm)))
        conf = max(0.0, min(1.0, 1.0 - (entropy / max_ent)))
        return round(expected, 4), round(conf, 4)

    return None, None


def _validate_json_schema(instance: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Validate an instance against a standard JSON Schema AST subset (type/required/properties/enum/bounds)."""
    errors: list[str] = []
    expected_type = schema.get("type")
    if expected_type is not None:
        type_ok = (
            (expected_type == "object" and isinstance(instance, dict))
            or (expected_type == "array" and isinstance(instance, list))
            or (expected_type == "string" and isinstance(instance, str))
            or (expected_type == "integer" and isinstance(instance, int) and not isinstance(instance, bool))
            or (expected_type == "number" and isinstance(instance, (int, float)) and not isinstance(instance, bool))
            or (expected_type == "boolean" and isinstance(instance, bool))
            or (expected_type == "null" and instance is None)
        )
        if not type_ok:
            errors.append(f"{path}: expected type '{expected_type}', got {type(instance).__name__}")
            return errors

    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: value {instance!r} not in enum {schema['enum']}")

    if isinstance(instance, str) and "minLength" in schema and len(instance) < int(schema["minLength"]):
        errors.append(f"{path}: length {len(instance)} < minLength {schema['minLength']}")

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < float(schema["minimum"]):
            errors.append(f"{path}: {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and instance > float(schema["maximum"]):
            errors.append(f"{path}: {instance} > maximum {schema['maximum']}")

    if isinstance(instance, dict):
        for req_key in schema.get("required") or []:
            if req_key not in instance:
                errors.append(f"{path}: missing required key '{req_key}'")
        props = schema.get("properties") or {}
        for prop_key, prop_schema in props.items():
            if prop_key in instance and isinstance(prop_schema, dict):
                errors.extend(_validate_json_schema(instance[prop_key], prop_schema, f"{path}.{prop_key}"))

    if isinstance(instance, list) and isinstance(schema.get("items"), dict):
        for idx, item in enumerate(instance):
            errors.extend(_validate_json_schema(item, schema["items"], f"{path}[{idx}]"))

    return errors


def _match_state_dict(actual: dict[str, Any], expected: dict[str, Any], *, exact: bool = False) -> tuple[bool, str]:
    """Compare final DB/agent state dicts (Tau-bench DB-state check)."""
    if exact:
        if actual == expected:
            return True, "Final state matches expected DB snapshot exactly"
        return False, f"Exact state mismatch: expected {expected}, got {actual}"
    missing_or_diff: list[str] = []
    for k, v in expected.items():
        if k not in actual:
            missing_or_diff.append(f"missing key '{k}'")
        elif isinstance(v, dict) and isinstance(actual[k], dict):
            sub_ok, sub_msg = _match_state_dict(actual[k], v, exact=False)
            if not sub_ok:
                missing_or_diff.append(f"{k}: {sub_msg}")
        elif actual[k] != v:
            missing_or_diff.append(f"{k}={actual[k]!r} (expected {v!r})")
    if missing_or_diff:
        return False, "State mismatch: " + "; ".join(missing_or_diff)
    return True, "Final state contains all expected fields"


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
            "state_match",
            "trace_clean",
        }
    )

    def __init__(
        self,
        *,
        config: KalpaConfig,
        cache: ContentAddressableCache,
        billing: CreditCalculator,
        confidence_override: float | None = None,
    ) -> None:
        self.config = config
        self.cache = cache
        self.billing = billing
        self.confidence_override = confidence_override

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
            try:
                parsed = json.loads(target)
                actual = parsed
                if isinstance(spec.expected, dict):
                    schema_errs = _validate_json_schema(parsed, spec.expected)
                    passed = len(schema_errs) == 0
                    reason = (
                        "Valid JSON Schema AST"
                        if passed
                        else "Schema errors: " + "; ".join(schema_errs[:5])
                    )
                else:
                    required_keys = list(spec.expected or [])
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

        elif spec.kind == "state_match":
            cfg_exp = spec.expected if isinstance(spec.expected, dict) else {}
            exp_state = cfg_exp.get("state") or {}
            exact = bool(cfg_exp.get("exact", False))
            act_state = spec.actual_state
            if act_state is None:
                try:
                    maybe_json = json.loads(target)
                    if isinstance(maybe_json, dict):
                        act_state = maybe_json
                except Exception:
                    act_state = None
            if not isinstance(act_state, dict):
                passed = False
                actual = act_state
                reason = "No state dictionary available for state_match comparison"
            else:
                actual = act_state
                passed, reason = _match_state_dict(act_state, exp_state, exact=exact)

        elif spec.kind == "trace_clean":
            allowed = (spec.expected or {}).get("allowed_tools") if isinstance(spec.expected, dict) else None
            diags = analyze_trace(spans, allowed_tools=allowed)
            actual = [f"{d.category}: {d.span_name}" for d in diags]
            passed = len(diags) == 0
            reason = (
                "No TRAIL trace errors detected"
                if passed
                else f"Detected {len(diags)} TRAIL trace errors: " + "; ".join(actual[:4])
            )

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

    async def _run_bpc_pair(
        self,
        *,
        judge_model: str,
        spec: AssertionSpec,
        case_output: str,
        run_id: str,
        target_text: str,
        baseline_text: str,
        variant_prefix: str,
    ) -> tuple[
        tuple[float, float, str, bool, float, float, CreditLedgerEntry, float | None],
        tuple[float, float, str, bool, float, float, CreditLedgerEntry, float | None],
        float,
        bool,
    ]:
        """Evaluate target vs baseline in both orders using non-clashing FIRST/SECOND labels."""
        prompt_ab = (
            "Compare FIRST RESPONSE vs SECOND RESPONSE strictly under RUBRIC. "
            "Do NOT answer or solve INPUT yourself; judge ONLY the two responses. Output JSON "
            '{"evidence": "...", "score": <0.0-1.0 for FIRST RESPONSE>, "confidence": <0-1>}.\n'
            f"RUBRIC: {spec.expected}\nINPUT: {spec.case_input}\n"
            f"FIRST RESPONSE: {target_text}\nSECOND RESPONSE: {baseline_text}"
        )
        prompt_ba = (
            "Compare FIRST RESPONSE vs SECOND RESPONSE strictly under RUBRIC. "
            "Do NOT answer or solve INPUT yourself; judge ONLY the two responses. Output JSON "
            '{"evidence": "...", "score": <0.0-1.0 for SECOND RESPONSE>, "confidence": <0-1>}.\n'
            f"RUBRIC: {spec.expected}\nINPUT: {spec.case_input}\n"
            f"FIRST RESPONSE: {baseline_text}\nSECOND RESPONSE: {target_text}"
        )
        r1, r2 = await asyncio.gather(
            self._invoke_judge_model(
                judge_model=judge_model,
                spec=spec,
                case_output=case_output,
                run_id=run_id,
                prompt_override=prompt_ab,
                prompt_variant=f"{variant_prefix}_ab",
            ),
            self._invoke_judge_model(
                judge_model=judge_model,
                spec=spec,
                case_output=case_output,
                run_id=run_id,
                prompt_override=prompt_ba,
                prompt_variant=f"{variant_prefix}_ba",
            ),
        )
        avg_score = round(0.5 * (r1[0] + r2[0]), 4)
        pos_flip = (abs(r1[0] - r2[0]) >= 0.25) or ((r1[0] >= spec.threshold) != (r2[0] >= spec.threshold))
        return r1, r2, avg_score, pos_flip

    async def _invoke_judge_model(
        self,
        *,
        judge_model: str,
        spec: AssertionSpec,
        case_output: str,
        run_id: str,
        persona_instruction: str = "",
        prompt_override: str | None = None,
        prompt_variant: str = "",
    ) -> tuple[float, float, str, bool, float, float, CreditLedgerEntry, float | None]:
        target_text = spec.target_text if spec.target_text is not None else case_output
        rubric = str(spec.expected)
        eff_rubric = rubric if not persona_instruction else f"{rubric} | persona:{persona_instruction[:40]}"
        eff_output = target_text if prompt_override is None else f"{target_text}::{prompt_override}"
        cache_key = self.cache.make_judge_key(
            judge_model=judge_model,
            assertion_kind=spec.kind,
            rubric=eff_rubric,
            case_input=spec.case_input,
            output_text=eff_output,
            context=spec.context,
            threshold=spec.threshold,
            prompt_variant=prompt_variant,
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
            lp = cached.get("logprob_score")
            return (
                float(cached["score"]),
                float(cached["confidence"]),
                str(cached["reason"]),
                True,
                0.0,
                saved_naive,
                entry,
                float(lp) if lp is not None else None,
            )

        evidence_note = (
            "Write concise step-by-step 'evidence' FIRST before assigning 'score' and 'confidence'."
            if self.config.economy.evidence_first
            else "Respond cleanly."
        )
        schema_prompt = (
            '{"evidence": "<concise analysis first>", "score": <0.0-1.0>, "confidence": <0.0-1.0>}'
            if self.config.economy.evidence_first
            else '{"score": <0.0-1.0>, "confidence": <0.0-1.0>, "reason": "<brief explanation>"}'
        )
        prompt = prompt_override or (
            f"You are a strict evaluation judge. {evidence_note} Respond ONLY with JSON: {schema_prompt}.\n"
            f"ASSERTION_KIND: {spec.kind}\n"
            f"RUBRIC: {rubric}\n"
            f"INPUT: {json.dumps(spec.case_input, ensure_ascii=False, default=str)}\n"
            f"CONTEXT: {spec.context}\n"
            f"RESPONSE: {target_text}"
        )
        sys_msg = (
            f"Return valid JSON with evidence, score, and confidence. {persona_instruction}".strip()
        )
        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": prompt},
        ]

        provider = resolve_provider(judge_model, self.config)
        resp = await provider.complete(
            messages,
            model=judge_model,
            temperature=0.0,
            max_tokens=2048,
            logprobs=self.config.economy.use_logprobs,
            top_logprobs=5 if self.config.economy.use_logprobs else None,
        )
        score, confidence, reason = _parse_judge_json(resp.content)
        lp_score, lp_conf = (
            _compute_geval_logprob_score(
                resp.logprobs, tokens=resp.logprob_tokens, content=resp.content
            )
            if self.config.economy.use_logprobs
            else (None, None)
        )
        if lp_conf is not None and lp_score is not None and not persona_instruction:
            confidence = round(0.75 * confidence + 0.25 * lp_conf, 4)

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
                "logprob_score": lp_score,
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
        return score, confidence, reason, False, actual_credits, naive_credits, entry, lp_score

    async def _evaluate_atomic_groundedness(
        self,
        spec: AssertionSpec,
        *,
        run_id: str,
        case_output: str,
    ) -> tuple[AssertionOutcome, list[CreditLedgerEntry]]:
        """FActScore/Ragas-style sentence decomposition: verify each sentence vs context and compute F=|V|/|S|."""
        start = time.perf_counter()
        target_text = (spec.target_text if spec.target_text is not None else case_output).strip()
        raw_claims = [c.strip() for c in re.split(r"(?<=[.!?])\s+|\n+", target_text) if c.strip()]
        if not raw_claims:
            raw_claims = [target_text]

        fast_model = self.config.providers.judge_fast_model
        heavy_model = self.config.providers.judge_heavy_model
        grounding_backend = resolve_grounding_backend(self.config)
        econ = self.config.economy

        async def _check_claim(claim: str) -> tuple[bool, float, float, float, CreditLedgerEntry, bool]:
            if grounding_backend is not None and spec.context.strip():
                gs = grounding_backend.score_entailment(claim, spec.context)
                if gs.confidence >= 0.60 and (
                    gs.score >= econ.grounding_high_threshold
                    or gs.score <= econ.grounding_low_threshold
                ):
                    naive = self.billing.estimate_naive_judge_credits(heavy_model)
                    ent = self.billing.make_ledger_entry(
                        run_id=run_id,
                        category="tier1_5_grounding",
                        model=gs.model_name,
                        actual_credits=0.0,
                        naive_credits=naive,
                        details={"claim": claim[:80], "score": gs.score, "backend": gs.backend},
                    )
                    return gs.score >= spec.threshold, gs.score, 0.0, naive, ent, False
            sub_spec = spec.model_copy(update={"target_text": claim, "kind": "groundedness"})
            sc, _cf, _rs, hit, cr, nv, ent, _lp = await self._invoke_judge_model(
                judge_model=fast_model,
                spec=sub_spec,
                case_output=case_output,
                run_id=run_id,
            )
            return sc >= spec.threshold, sc, cr, nv, ent, hit

        results = await asyncio.gather(*(_check_claim(c) for c in raw_claims))
        supported = sum(1 for ok, *_ in results if ok)
        faithfulness = round(supported / len(raw_claims), 4)
        total_credits = round(sum(r[2] for r in results), 6)
        naive_credits = round(max((r[3] for r in results), default=0.0), 6)
        entries = [r[4] for r in results]
        all_cached = all(r[5] for r in results)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return (
            AssertionOutcome(
                assertion_id=spec.assertion_id,
                name=spec.name,
                kind=spec.kind,
                passed=faithfulness >= spec.threshold,
                score=faithfulness,
                tier_used=AssertionTier.TIER2_FAST_JUDGE,
                escalated=False,
                cache_hit=all_cached,
                expected={"claims": len(raw_claims), "threshold": spec.threshold},
                actual=f"{supported}/{len(raw_claims)} claims supported",
                reason=f"Atomic faithfulness {supported}/{len(raw_claims)} = {faithfulness:.2f}",
                credits_used=total_credits,
                naive_credits=naive_credits,
                latency_ms=elapsed_ms,
            ),
            entries,
        )

    async def _invoke_poll_jury(
        self,
        *,
        panel_models: list[str],
        spec: AssertionSpec,
        case_output: str,
        run_id: str,
    ) -> tuple[float, float, str, bool, float, float, list[CreditLedgerEntry], list[dict[str, Any]]]:
        """Run a heterogeneous Panel of LLM Evaluators (PoLL, arXiv:2404.18796) concurrently."""
        calls = await asyncio.gather(
            *(
                self._invoke_judge_model(
                    judge_model=jm,
                    spec=spec,
                    case_output=case_output,
                    run_id=run_id,
                )
                for jm in panel_models
            )
        )
        scores = [c[0] for c in calls]
        mean_score = round(sum(scores) / len(scores), 4)
        votes_pass = sum(1 for s in scores if s >= spec.threshold)
        agreement = max(votes_pass, len(scores) - votes_pass) / len(scores)
        panel_votes = [
            {
                "model": jm,
                "score": c[0],
                "confidence": c[1],
                "passed": c[0] >= spec.threshold,
                "reason": c[2],
                "logprob_score": c[7],
            }
            for jm, c in zip(panel_models, calls, strict=True)
        ]
        entries = [c[6] for c in calls]
        total_credits = round(sum(c[4] for c in calls), 6)
        naive_credits = round(max((c[5] for c in calls), default=0.0), 6)
        all_cached = all(c[3] for c in calls)
        reason = f"PoLL jury ({votes_pass}/{len(scores)} pass, avg={mean_score:.3f}): {calls[0][2]}"
        return mean_score, agreement, reason, all_cached, total_credits, naive_credits, entries, panel_votes

    async def _invoke_bpc_poll_jury(
        self,
        *,
        panel_models: list[str],
        spec: AssertionSpec,
        case_output: str,
        run_id: str,
        target_text: str,
        baseline_text: str,
    ) -> tuple[float, bool, str, bool, float, float, list[CreditLedgerEntry], list[dict[str, Any]]]:
        """Run symmetric pairwise (AB & BA) BPC concurrently across a heterogeneous PoLL jury."""
        juror_results = await asyncio.gather(
            *(
                self._run_bpc_pair(
                    judge_model=jm,
                    spec=spec,
                    case_output=case_output,
                    run_id=run_id,
                    target_text=target_text,
                    baseline_text=baseline_text,
                    variant_prefix=f"bpc_poll_{idx}",
                )
                for idx, jm in enumerate(panel_models)
            )
        )
        ab_scores: list[float] = []
        ba_scores: list[float] = []
        mean_scores: list[float] = []
        juror_flips: list[bool] = []
        entries: list[CreditLedgerEntry] = []
        panel_votes: list[dict[str, Any]] = []
        all_cached = True
        total_credits = 0.0
        naive_credits = 0.0
        for jm, (pr1, pr2, p_avg, p_flip) in zip(panel_models, juror_results, strict=True):
            ab_scores.append(pr1[0])
            ba_scores.append(pr2[0])
            mean_scores.append(p_avg)
            juror_flips.append(p_flip)
            entries.extend([pr1[6], pr2[6]])
            all_cached = all_cached and pr1[3] and pr2[3]
            total_credits += pr1[4] + pr2[4]
            naive_credits = max(naive_credits, pr1[5], pr2[5])
            panel_votes.append(
                {
                    "model": jm,
                    "ab_score": pr1[0],
                    "ba_score": pr2[0],
                    "pos_flip": p_flip,
                    "score": p_avg,
                    "confidence": round(0.5 * (pr1[1] + pr2[1]), 4),
                    "passed": (p_avg >= spec.threshold) and not p_flip,
                    "reason": pr1[2],
                    "logprob_score": pr1[7],
                }
            )
        avg_ab = round(sum(ab_scores) / len(ab_scores), 4)
        avg_ba = round(sum(ba_scores) / len(ba_scores), 4)
        mean_score = round(sum(mean_scores) / len(mean_scores), 4)
        agg_flip = (abs(avg_ab - avg_ba) >= 0.25) or ((avg_ab >= spec.threshold) != (avg_ba >= spec.threshold))
        majority_flip = sum(1 for f in juror_flips if f) > (len(panel_models) / 2.0)
        poll_flip = agg_flip or majority_flip
        reason = (
            f"PoLL pairwise (AB={avg_ab:.2f}, BA={avg_ba:.2f}, avg={mean_score:.3f}, "
            f"flips={sum(1 for f in juror_flips if f)}/{len(panel_models)}): {juror_results[0][0][2]}"
        )
        return (
            mean_score,
            poll_flip,
            reason,
            all_cached,
            round(total_credits, 6),
            round(naive_credits, 6),
            entries,
            panel_votes,
        )

    async def _evaluate_semantic(
        self,
        spec: AssertionSpec,
        *,
        run_id: str,
        case_output: str,
    ) -> tuple[AssertionOutcome, list[CreditLedgerEntry]]:
        if spec.kind == "groundedness_atomic":
            return await self._evaluate_atomic_groundedness(
                spec, run_id=run_id, case_output=case_output
            )

        start = time.perf_counter()
        entries: list[CreditLedgerEntry] = []
        fast_model = self.config.providers.judge_fast_model
        heavy_model = self.config.providers.judge_heavy_model
        econ = self.config.economy

        # Tier 1.5 Local Neural Grounding (MiniCheck-style) when backend is active
        target_text = spec.target_text if spec.target_text is not None else case_output
        t15_escalation_note: str | None = None
        if spec.kind == "groundedness" and spec.force_tier is None and spec.context.strip():
            g_backend = resolve_grounding_backend(self.config)
            if g_backend is not None:
                gs = g_backend.score_entailment(target_text, spec.context)
                naive_g = self.billing.estimate_naive_judge_credits(heavy_model)
                if gs.confidence >= 0.60 and (
                    gs.score >= econ.grounding_high_threshold
                    or gs.score <= econ.grounding_low_threshold
                ):
                    g_entry = self.billing.make_ledger_entry(
                        run_id=run_id,
                        category="tier1_5_grounding",
                        model=gs.model_name,
                        actual_credits=0.0,
                        naive_credits=naive_g,
                        details={"assertion": spec.name, "score": gs.score, "backend": gs.backend},
                    )
                    entries.append(g_entry)
                    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
                    return (
                        AssertionOutcome(
                            assertion_id=spec.assertion_id,
                            name=spec.name,
                            kind=spec.kind,
                            passed=gs.score >= spec.threshold,
                            score=gs.score,
                            tier_used=AssertionTier.TIER1_5_LOCAL_GROUNDING,
                            escalated=False,
                            cache_hit=False,
                            expected={"rubric": spec.expected, "threshold": spec.threshold},
                            actual=gs.score,
                            reason=gs.reason,
                            credits_used=0.0,
                            naive_credits=naive_g,
                            latency_ms=elapsed_ms,
                        ),
                        entries,
                    )
                t15_escalation_note = (
                    f"Tier-1.5 grounding {gs.score:.2f} in uncertain band "
                    f"[{econ.grounding_low_threshold:.2f}, {econ.grounding_high_threshold:.2f}]"
                )
        # Task-aware Tier 3 target: JudgeBench reasoning model for objective checks vs PoLL/heavy
        reasoning_model = self.config.providers.judge_reasoning_model
        tier3_model = reasoning_model if (spec.objective and reasoning_model) else heavy_model
        poll_models = list(self.config.providers.judge_poll_models)
        use_poll = bool(
            poll_models
            and len(poll_models) >= 2
            and not spec.objective
            and (spec.use_poll if spec.use_poll is not None else econ.enable_poll_jury)
        )

        # Symmetric Pairwise BPC (FairEval / MT-Bench) when baseline_text provided
        use_bpc = bool(
            spec.baseline_text is not None
            and (spec.symmetric_pairwise if spec.symmetric_pairwise is not None else econ.symmetric_pairwise)
        )
        if use_bpc and spec.baseline_text is not None:
            has_tier3 = bool(use_poll and poll_models) or bool(tier3_model and tier3_model.strip())
            r1, r2, avg_score, pos_flip = await self._run_bpc_pair(
                judge_model=fast_model,
                spec=spec,
                case_output=case_output,
                run_id=run_id,
                target_text=target_text,
                baseline_text=spec.baseline_text,
                variant_prefix="bpc_t2",
            )
            entries.extend([r1[6], r2[6]])
            bpc_credits = round(r1[4] + r2[4], 6)
            bpc_naive = max(r1[5], r2[5])
            bpc_hit = r1[3] and r2[3]

            if pos_flip:
                flip_note = f"Symmetric BPC position flip (AB={r1[0]:.2f}, BA={r2[0]:.2f})"
                if has_tier3:
                    if use_poll:
                        t3_score, t3_flip, t3_detail, t3_hit, t3_credits, t3_naive, p_entries, p_votes = (
                            await self._invoke_bpc_poll_jury(
                                panel_models=poll_models,
                                spec=spec,
                                case_output=case_output,
                                run_id=run_id,
                                target_text=target_text,
                                baseline_text=spec.baseline_text,
                            )
                        )
                        entries.extend(p_entries)
                        t3_lp = None
                        t3_ab_ba = ", ".join(
                            f"{v['ab_score']:.2f}/{v['ba_score']:.2f}" for v in p_votes
                        )
                    else:
                        tr1, tr2, t3_score, t3_flip = await self._run_bpc_pair(
                            judge_model=tier3_model,
                            spec=spec,
                            case_output=case_output,
                            run_id=run_id,
                            target_text=target_text,
                            baseline_text=spec.baseline_text,
                            variant_prefix="bpc_t3",
                        )
                        entries.extend([tr1[6], tr2[6]])
                        t3_credits = round(tr1[4] + tr2[4], 6)
                        t3_naive = max(tr1[5], tr2[5])
                        t3_hit = tr1[3] and tr2[3]
                        t3_ab_ba = f"AB={tr1[0]:.2f}, BA={tr2[0]:.2f}"
                        t3_detail = f"Symmetric BPC Tier-3 ({t3_ab_ba}): {tr1[2]}"
                        t3_lp = tr1[7]
                        p_votes = []

                    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
                    if t3_flip:
                        return (
                            AssertionOutcome(
                                assertion_id=spec.assertion_id,
                                name=spec.name,
                                kind=spec.kind,
                                passed=False,
                                status="uncertain",
                                score=t3_score,
                                tier_used=AssertionTier.TIER3_HEAVY_JUDGE,
                                escalated=True,
                                escalation_reason=f"{flip_note}; Tier-3 also flipped ({t3_ab_ba})",
                                cache_hit=bpc_hit and t3_hit,
                                expected={"rubric": spec.expected, "threshold": spec.threshold},
                                actual=t3_score,
                                reason=f"Uncertain ({flip_note}; Tier-3 also flipped [{t3_ab_ba}]): {t3_detail}",
                                credits_used=round(bpc_credits + t3_credits, 6),
                                naive_credits=max(bpc_naive, t3_naive),
                                latency_ms=elapsed_ms,
                                logprob_score=t3_lp,
                                panel_votes=p_votes,
                            ),
                            entries,
                        )

                    t3_pass = t3_score >= spec.threshold
                    return (
                        AssertionOutcome(
                            assertion_id=spec.assertion_id,
                            name=spec.name,
                            kind=spec.kind,
                            passed=t3_pass,
                            status="passed" if t3_pass else "failed",
                            score=t3_score,
                            tier_used=AssertionTier.TIER3_HEAVY_JUDGE,
                            escalated=True,
                            escalation_reason=flip_note,
                            cache_hit=bpc_hit and t3_hit,
                            expected={"rubric": spec.expected, "threshold": spec.threshold},
                            actual=t3_score,
                            reason=t3_detail,
                            credits_used=round(bpc_credits + t3_credits, 6),
                            naive_credits=max(bpc_naive, t3_naive),
                            latency_ms=elapsed_ms,
                            logprob_score=t3_lp,
                            panel_votes=p_votes,
                        ),
                        entries,
                    )

                elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
                return (
                    AssertionOutcome(
                        assertion_id=spec.assertion_id,
                        name=spec.name,
                        kind=spec.kind,
                        passed=False,
                        status="uncertain",
                        score=avg_score,
                        tier_used=AssertionTier.TIER2_FAST_JUDGE,
                        escalated=False,
                        escalation_reason=f"{flip_note}; no Tier 3 model configured",
                        cache_hit=bpc_hit,
                        expected={"rubric": spec.expected, "threshold": spec.threshold},
                        actual=avg_score,
                        reason=f"Uncertain ({flip_note}; no Tier 3 model configured): {r1[2]}",
                        credits_used=bpc_credits,
                        naive_credits=bpc_naive,
                        latency_ms=elapsed_ms,
                        logprob_score=r1[7],
                    ),
                    entries,
                )

            conf = round(0.5 * (r1[1] + r2[1]), 4)
            reason = (
                f"Symmetric BPC (AB={r1[0]:.2f}, BA={r2[0]:.2f}, conf={conf:.2f}, flip=False): {r1[2]}"
            )
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            bpc_pass = avg_score >= spec.threshold
            return (
                AssertionOutcome(
                    assertion_id=spec.assertion_id,
                    name=spec.name,
                    kind=spec.kind,
                    passed=bpc_pass,
                    status="passed" if bpc_pass else "failed",
                    score=avg_score,
                    tier_used=AssertionTier.TIER2_FAST_JUDGE,
                    escalated=False,
                    cache_hit=bpc_hit,
                    expected={"rubric": spec.expected, "threshold": spec.threshold},
                    actual=avg_score,
                    reason=reason,
                    credits_used=bpc_credits,
                    naive_credits=bpc_naive,
                    latency_ms=elapsed_ms,
                    logprob_score=r1[7],
                ),
                entries,
            )

        if spec.force_tier == AssertionTier.TIER3_HEAVY_JUDGE:
            if use_poll:
                score, _conf, reason, hit, credits, naive, p_entries, p_votes = await self._invoke_poll_jury(
                    panel_models=poll_models, spec=spec, case_output=case_output, run_id=run_id
                )
                entries.extend(p_entries)
                lp_val = None
            else:
                score, _conf, reason, hit, credits, naive, entry, lp_val = await self._invoke_judge_model(
                    judge_model=tier3_model, spec=spec, case_output=case_output, run_id=run_id
                )
                entries.append(entry)
                p_votes = []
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
                    logprob_score=lp_val,
                    panel_votes=p_votes,
                ),
                entries,
            )

        # Step 1: Tier 2 Fast Judge (with optional Simulated Annotators confidence)
        if econ.simulated_annotators_n >= 2:
            personas = build_simulated_annotator_prompts(econ.simulated_annotators_n)
            ann_calls = await asyncio.gather(
                *(
                    self._invoke_judge_model(
                        judge_model=fast_model,
                        spec=spec,
                        case_output=case_output,
                        run_id=run_id,
                        persona_instruction=f"[{pname}] {pinst}",
                    )
                    for pname, pinst in personas
                )
            )
            entries.extend([c[6] for c in ann_calls])
            t2_score = round(sum(c[0] for c in ann_calls) / len(ann_calls), 4)
            pass_votes = sum(1 for c in ann_calls if c[0] >= spec.threshold)
            t2_conf = round(max(pass_votes, len(ann_calls) - pass_votes) / len(ann_calls), 4)
            t2_reason = f"Simulated Annotators ({pass_votes}/{len(ann_calls)} pass): {ann_calls[0][2]}"
            t2_hit = all(c[3] for c in ann_calls)
            t2_credits = round(sum(c[4] for c in ann_calls), 6)
            t2_naive = max(c[5] for c in ann_calls)
            t2_lp = ann_calls[0][7]
        else:
            t2_score, t2_conf, t2_reason, t2_hit, t2_credits, t2_naive, t2_entry, t2_lp = (
                await self._invoke_judge_model(
                    judge_model=fast_model, spec=spec, case_output=case_output, run_id=run_id
                )
            )
            entries.append(t2_entry)

        conf_gate = self.confidence_override if self.confidence_override is not None else econ.confidence_threshold
        in_borderline_band = econ.borderline_low <= t2_score <= econ.borderline_high
        low_confidence = t2_conf < conf_gate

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
                    escalated=t15_escalation_note is not None,
                    escalation_reason=t15_escalation_note,
                    cache_hit=t2_hit,
                    expected={"rubric": spec.expected, "threshold": spec.threshold},
                    actual=t2_score,
                    reason=t2_reason,
                    credits_used=t2_credits,
                    naive_credits=t2_naive,
                    latency_ms=elapsed_ms,
                    logprob_score=t2_lp,
                ),
                entries,
            )

        # Step 2: Borderline / Calibrated Selective Escalation -> Tier 3 (PoLL Jury OR Reasoning/Heavy Judge)
        reasons: list[str] = []
        if in_borderline_band:
            reasons.append(
                f"score {t2_score:.2f} in borderline band [{econ.borderline_low:.2f}, {econ.borderline_high:.2f}]"
            )
        if low_confidence:
            reasons.append(f"confidence {t2_conf:.2f} < {conf_gate:.2f}")
        escalation_reason = "; ".join(reasons)

        if use_poll:
            t3_score, _t3_conf, t3_reason, t3_hit, t3_credits, t3_naive, p_entries, p_votes = (
                await self._invoke_poll_jury(
                    panel_models=poll_models, spec=spec, case_output=case_output, run_id=run_id
                )
            )
            entries.extend(p_entries)
            t3_lp = None
        else:
            t3_score, _t3_conf, t3_reason, t3_hit, t3_credits, t3_naive, t3_entry, t3_lp = (
                await self._invoke_judge_model(
                    judge_model=tier3_model, spec=spec, case_output=case_output, run_id=run_id
                )
            )
            entries.append(t3_entry)
            p_votes = []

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
                logprob_score=t3_lp,
                panel_votes=p_votes,
            ),
            entries,
        )
