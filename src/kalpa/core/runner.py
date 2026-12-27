from __future__ import annotations

import asyncio
import csv
import importlib.util
import inspect
import json
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kalpa.config import KalpaConfig, load_config
from kalpa.core.assertions import Expectation, assertion_session
from kalpa.core.trace_analyzer import analyze_trace
from kalpa.core.tracer import TraceRecorder, trace_session, trace_span_ctx
from kalpa.diff.merkle import compute_merkle_root
from kalpa.diff.statistics import compute_run_stats, pass_at_k, pass_hat_k
from kalpa.economy.billing import CreditCalculator
from kalpa.economy.cache import ContentAddressableCache
from kalpa.economy.calibration import binomial_two_sided_ci
from kalpa.economy.router import JudgeRouter
from kalpa.models import (
    AssertionTier,
    CalibrationCertificate,
    CaseResult,
    CaseStatus,
    CreditLedgerEntry,
    EconomySummary,
    EvalCase,
    EvalRun,
    ModelResponse,
    SpanKind,
    TokenUsage,
    ToolCall,
    TraceSpan,
    utc_now_iso,
)
from kalpa.providers import resolve_provider
from kalpa.storage.database import KalpaDatabase


@dataclass(frozen=True)
class EvalTestMeta:
    """Metadata attached to functions decorated with @eval_test."""

    name: str
    dataset: str | None = None
    tags: tuple[str, ...] = ()
    model: str | None = None


@dataclass
class DiscoveredTest:
    """Discovered evaluation test function bound to its source file."""

    func: Callable[..., Any]
    meta: EvalTestMeta
    file_path: Path


def eval_test(
    *,
    dataset: str | None = None,
    tags: list[str] | None = None,
    model: str | None = None,
    name: str | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Mark an async or sync function as a Kalpa evaluation test."""

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        meta = EvalTestMeta(
            name=name or func.__name__,
            dataset=dataset,
            tags=tuple(tags or ()),
            model=model,
        )
        func._kalpa_eval_meta = meta  # type: ignore[attr-defined]
        return func

    return decorator


class EvalContext:
    """Per-case execution context injected into @eval_test functions."""

    def __init__(
        self,
        *,
        case: EvalCase,
        model: str,
        config: KalpaConfig,
        cache: ContentAddressableCache,
        billing: CreditCalculator,
        recorder: TraceRecorder,
        run_id: str,
        trial_index: int = 0,
        default_temperature: float = 0.0,
    ) -> None:
        self.case = case
        self.model = model
        self.config = config
        self._cache = cache
        self._billing = billing
        self._recorder = recorder
        self._run_id = run_id
        self.trial_index = trial_index
        self.default_temperature = default_temperature
        self.output: str = ""
        self.state: dict[str, Any] = {}
        self.token_usage = TokenUsage()
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.actual_credits: float = 0.0
        self.naive_credits: float = 0.0
        self.ledger_entries: list[CreditLedgerEntry] = []

    @property
    def spans(self) -> list[TraceSpan]:
        """Return all spans recorded so far in this case."""
        return self._recorder.spans

    def set_output(self, output: str) -> None:
        """Explicitly set the final output text evaluated by assertions."""
        self.output = output

    def set_state(self, state: dict[str, Any]) -> None:
        """Record final structured environment/DB state for state_match assertions."""
        self.state = dict(state)

    def expect(self, target: Any = None) -> Expectation:
        """Create a fluent expectation scoped to this case."""
        return Expectation(target=self if target is None else target, case_input=self.case.input)

    async def call_llm(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int = 1024,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        span_name: str | None = None,
    ) -> ModelResponse:
        """Invoke an LLM provider with SHA-256 caching, tracing, and credit accounting."""
        target_model = model or self.model
        eff_temp = self.default_temperature if temperature is None else temperature
        cache_key = self._cache.make_model_key(
            model=target_model,
            messages=messages,
            temperature=eff_temp,
            tools=tools,
            response_format=response_format,
            trial_index=self.trial_index,
        )

        with trace_span_ctx(
            span_name or f"llm:{target_model}",
            kind=SpanKind.LLM,
            inputs={"model": target_model, "messages": messages, "temperature": eff_temp},
        ) as span:
            sp_name = span_name or f"llm:{target_model}"
            ordinal = self._recorder.next_span_ordinal()
            override = self._recorder.get_override(ordinal)
            if override is not None and (override.kind == SpanKind.LLM or override.name == sp_name):
                tool_calls_raw = override.attributes.get("tool_calls") or []
                restored_tools = [
                    ToolCall.model_validate(tc) for tc in tool_calls_raw if isinstance(tc, dict)
                ]
                resp = ModelResponse(
                    content=str(override.outputs or ""),
                    model=str(override.attributes.get("model") or target_model),
                    provider="bisect_splice",
                    tool_calls=restored_tools,
                    usage=override.token_usage or TokenUsage(),
                    latency_ms=0.0,
                    cache_hit=True,
                )
                span.set_attribute("bisect_spliced", True)
                span.set_output(resp.content)
                span.set_token_usage(resp.usage)
                span.set_attribute("cache_hit", True)
                span.set_attribute("model", resp.model)
                if resp.tool_calls:
                    span.set_attribute(
                        "tool_calls",
                        [tc.model_dump(mode="json") for tc in resp.tool_calls],
                    )
                self.output = resp.content
                return resp

            cached = self._cache.get_model_response(cache_key)
            if cached is not None:
                resp = cached
                self.cache_hits += 1
                actual, naive = self._billing.calculate_model_call(
                    target_model, resp.usage, cache_hit=True
                )
                ledger = self._billing.make_ledger_entry(
                    run_id=self._run_id,
                    category="cache_hit",
                    model=target_model,
                    actual_credits=0.0,
                    naive_credits=naive,
                    details={"case_id": self.case.case_id, "cache_key": cache_key[:12]},
                )
            else:
                self.cache_misses += 1
                provider = resolve_provider(target_model, self.config)
                resp = await provider.complete(
                    messages,
                    model=target_model,
                    temperature=eff_temp,
                    max_tokens=max_tokens,
                    tools=tools,
                    response_format=response_format,
                    trial_index=self.trial_index,
                )
                actual, naive = self._billing.calculate_model_call(
                    target_model, resp.usage, cache_hit=False
                )
                self._cache.set_model_response(cache_key, resp, credits_saved=naive)
                ledger = self._billing.make_ledger_entry(
                    run_id=self._run_id,
                    category="model_call",
                    model=target_model,
                    actual_credits=actual,
                    naive_credits=naive,
                    details={
                        "case_id": self.case.case_id,
                        "tokens": resp.usage.total_tokens,
                    },
                )

            resp.usage.credits = actual
            self.actual_credits = round(self.actual_credits + actual, 6)
            self.naive_credits = round(self.naive_credits + naive, 6)
            self.ledger_entries.append(ledger)

            self.token_usage.prompt_tokens += resp.usage.prompt_tokens
            self.token_usage.completion_tokens += resp.usage.completion_tokens
            self.token_usage.cached_tokens += resp.usage.cached_tokens
            self.token_usage.total_tokens += resp.usage.total_tokens
            self.token_usage.credits = self.actual_credits

            span.set_output(resp.content)
            span.set_token_usage(resp.usage)
            span.set_attribute("cache_hit", resp.cache_hit)
            span.set_attribute("model", target_model)
            if resp.tool_calls:
                span.set_attribute(
                    "tool_calls",
                    [tc.model_dump(mode="json") for tc in resp.tool_calls],
                )

            self.output = resp.content
            return resp


def load_dataset(dataset_path: Path) -> list[EvalCase]:
    """Load test cases from a .jsonl or .csv dataset file."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    suffix = dataset_path.suffix.lower()
    cases: list[EvalCase] = []

    if suffix == ".jsonl":
        with dataset_path.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                raw = json.loads(stripped)
                cases.append(_normalize_case_row(raw, idx))
    elif suffix == ".csv":
        with dataset_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader, start=1):
                parsed_row: dict[str, Any] = {}
                for k, v in row.items():
                    if v is None:
                        continue
                    try:
                        parsed_row[k] = json.loads(v) if v.startswith(("{", "[")) else v
                    except json.JSONDecodeError:
                        parsed_row[k] = v
                cases.append(_normalize_case_row(parsed_row, idx))
    else:
        raise ValueError(f"Unsupported dataset format '{suffix}'. Use .jsonl or .csv.")

    return cases


def _normalize_case_row(raw: dict[str, Any], idx: int) -> EvalCase:
    case_id = str(raw.get("case_id") or raw.get("id") or f"case_{idx:03d}")
    name = str(raw.get("name") or case_id)
    if "input" in raw and isinstance(raw["input"], dict):
        case_input = dict(raw["input"])
    else:
        reserved = {"case_id", "id", "name", "expected", "tags", "metadata"}
        case_input = {k: v for k, v in raw.items() if k not in reserved}

    expected_raw = raw.get("expected", {})
    expected = expected_raw if isinstance(expected_raw, dict) else {"value": expected_raw}
    tags_raw = raw.get("tags", [])
    tags = [str(t) for t in tags_raw] if isinstance(tags_raw, list) else [str(tags_raw)]
    metadata = dict(raw.get("metadata") or {})
    return EvalCase(
        case_id=case_id,
        name=name,
        input=case_input,
        expected=expected,
        tags=tags,
        metadata=metadata,
    )


def discover_eval_tests(target: Path) -> list[DiscoveredTest]:
    """Discover all @eval_test functions in a file or directory."""
    if not target.exists():
        raise FileNotFoundError(f"Target path does not exist: {target}")

    files: list[Path] = []
    if target.is_file():
        files = [target.resolve()]
    else:
        for pattern in ("test_*.py", "*_eval.py"):
            files.extend(sorted(p.resolve() for p in target.rglob(pattern)))

    discovered: list[DiscoveredTest] = []
    for file_path in files:
        module_name = f"kalpa_eval_{uuid.uuid4().hex[:8]}_{file_path.stem}"
        parent_str = str(file_path.parent)
        added_sys_path = False
        if parent_str not in sys.path:
            sys.path.insert(0, parent_str)
            added_sys_path = True
        try:
            spec = importlib.util.spec_from_file_location(module_name, file_path)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
            for _attr_name, obj in inspect.getmembers(module):
                meta = getattr(obj, "_kalpa_eval_meta", None)
                if isinstance(meta, EvalTestMeta):
                    discovered.append(
                        DiscoveredTest(func=obj, meta=meta, file_path=file_path)
                    )
        finally:
            if added_sys_path and parent_str in sys.path:
                sys.path.remove(parent_str)

    return discovered


def _read_git_metadata(cwd: Path) -> tuple[str, str, bool]:
    """Read (commit_sha, branch, is_dirty) via git CLI with safe fallback."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty_out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return commit or "unknown", branch or "unknown", bool(dirty_out)
    except Exception:
        return "unknown", "unknown", False


@dataclass
class _ExpandedWorkItem:
    test: DiscoveredTest
    case: EvalCase
    model: str


class EvalRunner:
    """Async semaphore-pooled test runner orchestrating tracing, routing, billing, and SQLite."""

    def __init__(
        self,
        *,
        config: KalpaConfig | None = None,
        db: KalpaDatabase | None = None,
        project_root: Path | None = None,
    ) -> None:
        self.project_root = (project_root or Path.cwd()).resolve()
        self.config = config or load_config(self.project_root)
        self.db = db or KalpaDatabase(self.config.db_path)

    async def run(
        self,
        target: Path,
        *,
        model_override: str | None = None,
        judge_fast_override: str | None = None,
        judge_heavy_override: str | None = None,
        is_offpeak: bool | None = None,
        cache_enabled: bool | None = None,
        concurrency: int | None = None,
        tags: list[str] | None = None,
        trials: int = 1,
        adaptive_trials: bool | None = None,
        target_reliability: float | None = None,
        case_temperature: float | None = None,
        calibration: CalibrationCertificate | None = None,
    ) -> EvalRun:
        """Discover and execute evaluation tests, persisting the run and ledger."""
        effective_config = self.config.model_copy(deep=True)
        if model_override:
            effective_config.providers.default_model = model_override
        if judge_fast_override:
            effective_config.providers.judge_fast_model = judge_fast_override
        if judge_heavy_override:
            effective_config.providers.judge_heavy_model = judge_heavy_override
        if cache_enabled is not None:
            effective_config.economy.cache_enabled = cache_enabled

        n_trials = max(1, trials)
        use_adaptive = (
            effective_config.economy.adaptive_trials
            if adaptive_trials is None
            else adaptive_trials
        )
        eff_target_rel = (
            effective_config.economy.target_reliability
            if target_reliability is None
            else target_reliability
        )
        if case_temperature is not None:
            default_temp = case_temperature
        else:
            # Miller §3.3: avoid clamping to T=0 when sampling multi-trial stochastic agent runs
            default_temp = 0.7 if n_trials > 1 else 0.0

        cal_cert = calibration
        if cal_cert is None:
            cal_file = effective_config.db_path.parent / "calibration.json"
            if cal_file.exists():
                try:
                    cal_cert = CalibrationCertificate.model_validate_json(
                        cal_file.read_text(encoding="utf-8")
                    )
                except Exception:
                    cal_cert = None

        tests = discover_eval_tests(target)
        if not tests:
            raise ValueError(f"No @eval_test functions discovered in {target}")

        work_items: list[_ExpandedWorkItem] = []
        tag_filter = set(tags or [])
        for t in tests:
            item_model = model_override or t.meta.model or effective_config.providers.default_model
            if t.meta.dataset:
                ds_path = Path(t.meta.dataset)
                if not ds_path.is_absolute():
                    ds_path = (t.file_path.parent / ds_path).resolve()
                cases = load_dataset(ds_path)
            else:
                cases = [
                    EvalCase(
                        case_id=t.meta.name,
                        name=t.meta.name,
                        tags=list(t.meta.tags),
                    )
                ]
            for c in cases:
                merged_tags = sorted(set(t.meta.tags) | set(c.tags))
                c.tags = merged_tags
                if tag_filter and not (tag_filter & set(merged_tags)):
                    continue
                work_items.append(_ExpandedWorkItem(test=t, case=c, model=item_model))

        run_id = f"run_{uuid.uuid4().hex[:12]}"
        started_at = utc_now_iso()

        cache = ContentAddressableCache(
            self.db, enabled=effective_config.economy.cache_enabled
        )
        billing = CreditCalculator(effective_config.economy, is_offpeak=is_offpeak)
        router = JudgeRouter(
            config=effective_config,
            cache=cache,
            billing=billing,
            confidence_override=cal_cert.threshold_lambda if cal_cert is not None else None,
        )
        sem = asyncio.Semaphore(concurrency or effective_config.max_concurrency)

        all_ledger_entries: list[CreditLedgerEntry] = []

        async def _execute_item(item: _ExpandedWorkItem) -> tuple[CaseResult, list[CreditLedgerEntry]]:
            async with sem:
                if n_trials == 1:
                    return await self._run_single_case(
                        item=item,
                        run_id=run_id,
                        config=effective_config,
                        cache=cache,
                        billing=billing,
                        router=router,
                        trial_index=0,
                        default_temperature=default_temp,
                    )
                return await self._run_multi_trial_case(
                    item=item,
                    run_id=run_id,
                    config=effective_config,
                    cache=cache,
                    billing=billing,
                    router=router,
                    n_trials=n_trials,
                    default_temperature=default_temp,
                    adaptive=use_adaptive,
                    target_reliability=eff_target_rel,
                )

        pairs = await asyncio.gather(*(_execute_item(item) for item in work_items))
        results: list[CaseResult] = []
        for res, entries in pairs:
            results.append(res)
            all_ledger_entries.extend(entries)

        finished_at = utc_now_iso()
        economy = self._summarize_economy(
            results, billing=billing, cache=cache, planned_trials_per_case=n_trials
        )
        stats = compute_run_stats(results, calibration=cal_cert)
        git_commit, git_branch, git_dirty = _read_git_metadata(self.project_root)

        run_model = model_override or effective_config.providers.default_model
        eval_run = EvalRun(
            run_id=run_id,
            git_commit=git_commit,
            git_branch=git_branch,
            git_dirty=git_dirty,
            model=run_model,
            judge_fast_model=effective_config.providers.judge_fast_model,
            judge_heavy_model=effective_config.providers.judge_heavy_model,
            suite_path=str(target),
            started_at=started_at,
            finished_at=finished_at,
            is_offpeak=billing.is_offpeak,
            results=results,
            economy=economy,
            stats=stats,
            calibration=cal_cert,
            merkle_root=compute_merkle_root(results),
        )

        self.db.save_run(eval_run)
        self.db.record_credit_entries(all_ledger_entries)
        return eval_run

    async def replay_case_with_overrides(
        self,
        target: Path,
        *,
        case_id: str,
        model_override: str | None = None,
        span_overrides: dict[int, TraceSpan] | None = None,
    ) -> CaseResult:
        """Execute a single case in isolation with optional span outputs spliced (for kalpa bisect)."""
        effective_config = self.config.model_copy(deep=True)
        if model_override:
            effective_config.providers.default_model = model_override

        tests = discover_eval_tests(target)
        matched_item: _ExpandedWorkItem | None = None
        for t in tests:
            item_model = model_override or t.meta.model or effective_config.providers.default_model
            cases = (
                load_dataset((t.file_path.parent / t.meta.dataset).resolve())
                if t.meta.dataset
                else [EvalCase(case_id=t.meta.name, name=t.meta.name)]
            )
            for c in cases:
                if c.case_id == case_id:
                    matched_item = _ExpandedWorkItem(test=t, case=c, model=item_model)
                    break
            if matched_item is not None:
                break

        if matched_item is None:
            raise KeyError(f"Case '{case_id}' not found in {target}")

        cache = ContentAddressableCache(self.db, enabled=effective_config.economy.cache_enabled)
        billing = CreditCalculator(effective_config.economy)
        router = JudgeRouter(config=effective_config, cache=cache, billing=billing)
        res, _entries = await self._run_single_case(
            item=matched_item,
            run_id=f"bisect_{uuid.uuid4().hex[:8]}",
            config=effective_config,
            cache=cache,
            billing=billing,
            router=router,
            trial_index=0,
            default_temperature=0.0,
            span_overrides=span_overrides,
        )
        return res

    async def _run_multi_trial_case(
        self,
        *,
        item: _ExpandedWorkItem,
        run_id: str,
        config: KalpaConfig,
        cache: ContentAddressableCache,
        billing: CreditCalculator,
        router: JudgeRouter,
        n_trials: int,
        default_temperature: float,
        adaptive: bool = False,
        target_reliability: float = 0.999,
    ) -> tuple[CaseResult, list[CreditLedgerEntry]]:
        trial_pairs: list[tuple[CaseResult, list[CreditLedgerEntry]]] = []
        early_stopped = False
        stopping_reason: str | None = None

        if not adaptive:
            trial_pairs = await asyncio.gather(
                *(
                    self._run_single_case(
                        item=item,
                        run_id=run_id,
                        config=config,
                        cache=cache,
                        billing=billing,
                        router=router,
                        trial_index=t_idx,
                        default_temperature=default_temperature,
                    )
                    for t_idx in range(n_trials)
                )
            )
        else:
            alpha_per_look = 0.05 / max(1, n_trials)
            for t_idx in range(n_trials):
                pair = await self._run_single_case(
                    item=item,
                    run_id=run_id,
                    config=config,
                    cache=cache,
                    billing=billing,
                    router=router,
                    trial_index=t_idx,
                    default_temperature=default_temperature,
                )
                trial_pairs.append(pair)
                m_run = len(trial_pairs)
                passed_so_far = sum(1 for r, _ in trial_pairs if r.status == CaseStatus.PASSED)
                if target_reliability >= 0.999:
                    if passed_so_far < m_run and m_run < n_trials:
                        early_stopped = True
                        stopping_reason = (
                            f"Strict pass^{n_trials} falsified on trial {m_run}/{n_trials} (pass^k=0.0); "
                            f"saved {n_trials - m_run} rollouts"
                        )
                        break
                elif m_run >= 2 and m_run < n_trials:
                    low_p, high_p = binomial_two_sided_ci(
                        m_run, passed_so_far, alpha_step=alpha_per_look
                    )
                    if high_p < target_reliability:
                        early_stopped = True
                        stopping_reason = (
                            f"Sequential CI upper bound {high_p:.3f} < target {target_reliability:.3f} "
                            f"at trial {m_run}/{n_trials}; saved {n_trials - m_run} rollouts"
                        )
                        break
                    if low_p >= target_reliability:
                        early_stopped = True
                        stopping_reason = (
                            f"Sequential CI lower bound {low_p:.3f} >= target {target_reliability:.3f} "
                            f"at trial {m_run}/{n_trials}; saved {n_trials - m_run} rollouts"
                        )
                        break

        trial_results = [p[0] for p in trial_pairs]
        all_entries: list[CreditLedgerEntry] = []
        for _res, entries in trial_pairs:
            all_entries.extend(entries)

        executed_trials = len(trial_results)
        passed_cnt = sum(1 for r in trial_results if r.status == CaseStatus.PASSED)
        has_error = any(r.status == CaseStatus.ERROR for r in trial_results)
        has_failed = any(r.status == CaseStatus.FAILED for r in trial_results)
        has_uncertain = any(r.status == CaseStatus.UNCERTAIN for r in trial_results)
        p_hat_k = (
            pass_hat_k(executed_trials, passed_cnt, executed_trials)
            if not early_stopped or target_reliability >= 0.999
            else round(passed_cnt / executed_trials, 6)
        )
        p_at_k = pass_at_k(executed_trials, passed_cnt, executed_trials)
        trial_scores = [r.score for r in trial_results]
        mean_score = round(sum(trial_scores) / len(trial_scores), 4)

        primary = trial_results[-1]
        for r in trial_results:
            if r.status != CaseStatus.PASSED:
                primary = r
                break

        if has_error and passed_cnt == 0:
            status = CaseStatus.ERROR
        elif target_reliability >= 0.999:
            if passed_cnt == executed_trials:
                status = CaseStatus.PASSED
            elif has_uncertain and not has_failed:
                status = CaseStatus.UNCERTAIN
            else:
                status = CaseStatus.FAILED
        else:
            if (passed_cnt / executed_trials) >= target_reliability:
                status = CaseStatus.PASSED
            elif has_uncertain and not has_failed:
                status = CaseStatus.UNCERTAIN
            else:
                status = CaseStatus.FAILED
        agg_usage = TokenUsage(
            prompt_tokens=sum(r.token_usage.prompt_tokens for r in trial_results),
            completion_tokens=sum(r.token_usage.completion_tokens for r in trial_results),
            cached_tokens=sum(r.token_usage.cached_tokens for r in trial_results),
            total_tokens=sum(r.token_usage.total_tokens for r in trial_results),
            credits=round(sum(r.actual_credits for r in trial_results), 6),
        )
        return (
            primary.model_copy(
                update={
                    "status": status,
                    "score": mean_score,
                    "token_usage": agg_usage,
                    "duration_ms": round(sum(r.duration_ms for r in trial_results), 2),
                    "cache_hits": sum(r.cache_hits for r in trial_results),
                    "actual_credits": round(sum(r.actual_credits for r in trial_results), 6),
                    "naive_credits": round(sum(r.naive_credits for r in trial_results), 6),
                    "trials_total": executed_trials,
                    "trials_passed": passed_cnt,
                    "pass_hat_k": p_hat_k,
                    "pass_at_k": p_at_k,
                    "trial_scores": trial_scores,
                    "early_stopped": early_stopped,
                    "stopping_reason": stopping_reason,
                }
            ),
            all_entries,
        )

    async def _run_single_case(
        self,
        *,
        item: _ExpandedWorkItem,
        run_id: str,
        config: KalpaConfig,
        cache: ContentAddressableCache,
        billing: CreditCalculator,
        router: JudgeRouter,
        trial_index: int = 0,
        default_temperature: float = 0.0,
        span_overrides: dict[int, TraceSpan] | None = None,
    ) -> tuple[CaseResult, list[CreditLedgerEntry]]:
        case_start = time.perf_counter()
        error_msg: str | None = None

        with (
            trace_session(span_overrides=span_overrides) as recorder,
            assertion_session(case_input=item.case.input) as collector,
        ):
            ctx = EvalContext(
                case=item.case,
                model=item.model,
                config=config,
                cache=cache,
                billing=billing,
                recorder=recorder,
                run_id=run_id,
                trial_index=trial_index,
                default_temperature=default_temperature,
            )
            try:
                sig = inspect.signature(item.test.func)
                call_args: tuple[Any, ...] = (ctx,) if len(sig.parameters) > 0 else ()
                if inspect.iscoroutinefunction(item.test.func):
                    ret = await item.test.func(*call_args)
                else:
                    ret = item.test.func(*call_args)
                if isinstance(ret, str) and not ctx.output:
                    ctx.output = ret
            except Exception as exc:
                error_msg = f"{type(exc).__name__}: {exc}"

            case_duration_ms = round((time.perf_counter() - case_start) * 1000.0, 2)
            spans = recorder.spans
            ledger_entries = list(ctx.ledger_entries)

            # Evaluate all queued assertions concurrently
            eval_tasks = [
                router.evaluate(
                    spec,
                    run_id=run_id,
                    case_output=ctx.output,
                    spans=spans,
                    case_duration_ms=case_duration_ms,
                    case_credits=ctx.actual_credits,
                )
                for spec in collector.specs
            ]
            evaluated = await asyncio.gather(*eval_tasks) if eval_tasks else []

        outcomes = []
        assertion_actual_credits = 0.0
        assertion_naive_credits = 0.0
        assertion_cache_hits = 0

        for outcome, entries in evaluated:
            outcomes.append(outcome)
            ledger_entries.extend(entries)
            assertion_actual_credits += outcome.credits_used
            assertion_naive_credits += outcome.naive_credits
            if outcome.cache_hit:
                assertion_cache_hits += 1

        total_actual = round(ctx.actual_credits + assertion_actual_credits, 6)
        total_naive = round(ctx.naive_credits + assertion_naive_credits, 6)
        allowed_tools_raw = item.case.metadata.get("allowed_tools")
        allowed_tools = [str(x) for x in allowed_tools_raw] if isinstance(allowed_tools_raw, list) else None
        trace_diags = analyze_trace(spans, allowed_tools=allowed_tools)
        cluster_raw = item.case.metadata.get("cluster")
        cluster_id = str(cluster_raw) if cluster_raw is not None else None

        if error_msg is not None:
            status = CaseStatus.ERROR
            score = 0.0
        elif not outcomes:
            status = CaseStatus.PASSED
            score = 1.0
        else:
            has_uncertain_outcome = any(o.status == "uncertain" for o in outcomes)
            has_failed_outcome = any(not o.passed and o.status != "uncertain" for o in outcomes)
            if has_failed_outcome:
                status = CaseStatus.FAILED
            elif has_uncertain_outcome:
                status = CaseStatus.UNCERTAIN
            else:
                status = CaseStatus.PASSED
            score = round(sum(o.score for o in outcomes) / len(outcomes), 4)

        return (
            CaseResult(
                case_id=item.case.case_id,
                test_name=item.test.meta.name,
                status=status,
                score=score,
                output=ctx.output,
                spans=spans,
                assertions=outcomes,
                token_usage=ctx.token_usage,
                duration_ms=case_duration_ms,
                cache_hits=ctx.cache_hits + assertion_cache_hits,
                actual_credits=total_actual,
                naive_credits=total_naive,
                tags=item.case.tags,
                error=error_msg,
                cluster_id=cluster_id,
                trials_total=1,
                trials_passed=1 if status == CaseStatus.PASSED else 0,
                pass_hat_k=1.0 if status == CaseStatus.PASSED else 0.0,
                pass_at_k=1.0 if status == CaseStatus.PASSED else 0.0,
                trial_scores=[score],
                trace_diagnostics=trace_diags,
            ),
            ledger_entries,
        )

    @staticmethod
    def _summarize_economy(
        results: list[CaseResult],
        *,
        billing: CreditCalculator,
        cache: ContentAddressableCache,
        planned_trials_per_case: int = 1,
    ) -> EconomySummary:
        total = len(results)
        passed = sum(1 for r in results if r.status == CaseStatus.PASSED)
        failed = sum(1 for r in results if r.status == CaseStatus.FAILED)
        uncertain = sum(1 for r in results if r.status == CaseStatus.UNCERTAIN)
        errors = sum(1 for r in results if r.status == CaseStatus.ERROR)
        trials_saved = sum(
            max(0, planned_trials_per_case - r.trials_total)
            for r in results
            if r.early_stopped
        )

        tier1 = 0
        tier1_5 = 0
        tier2 = 0
        tier3 = 0
        escalations = 0
        for r in results:
            for a in r.assertions:
                if a.tier_used == AssertionTier.TIER1_DETERMINISTIC:
                    tier1 += 1
                elif a.tier_used == AssertionTier.TIER1_5_LOCAL_GROUNDING:
                    tier1_5 += 1
                elif a.tier_used == AssertionTier.TIER2_FAST_JUDGE:
                    tier2 += 1
                elif a.tier_used == AssertionTier.TIER3_HEAVY_JUDGE:
                    tier3 += 1
                if a.escalated:
                    escalations += 1

        actual_credits = round(sum(r.actual_credits for r in results), 6)
        naive_credits = round(sum(r.naive_credits for r in results), 6)
        saved_credits = max(0.0, round(naive_credits - actual_credits, 6))
        savings_pct = round((saved_credits / naive_credits) * 100.0, 2) if naive_credits > 0 else 0.0

        total_lookups = cache.hits + cache.misses
        hit_rate = round((cache.hits / total_lookups) * 100.0, 2) if total_lookups > 0 else 0.0

        return EconomySummary(
            total_cases=total,
            passed_cases=passed,
            failed_cases=failed,
            uncertain_cases=uncertain,
            error_cases=errors,
            cache_hits=cache.hits,
            cache_misses=cache.misses,
            cache_hit_rate=hit_rate,
            tier1_count=tier1,
            tier1_5_count=tier1_5,
            tier2_count=tier2,
            tier3_count=tier3,
            escalations_count=escalations,
            is_offpeak=billing.is_offpeak,
            rate_multiplier=billing.rate_multiplier,
            actual_credits=actual_credits,
            naive_credits=naive_credits,
            saved_credits=saved_credits,
            savings_pct=savings_pct,
            adaptive_trials_saved=trials_saved,
        )
