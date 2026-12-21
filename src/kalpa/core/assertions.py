from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from kalpa.economy.router import AssertionSpec
from kalpa.models import AssertionTier, ModelResponse

_assertion_queue_var: ContextVar[list[AssertionSpec] | None] = ContextVar(
    "kalpa_assertion_queue", default=None
)
_case_input_var: ContextVar[Any] = ContextVar("kalpa_case_input", default=None)


class AssertionCollector:
    """Task-local collector for fluent expect() assertions."""

    def __init__(self, case_input: Any = None) -> None:
        self.specs: list[AssertionSpec] = []
        self.case_input = case_input


@contextmanager
def assertion_session(case_input: Any = None) -> Iterator[AssertionCollector]:
    """Create an isolated assertion queue for the current evaluation case."""
    collector = AssertionCollector(case_input=case_input)
    tok_q = _assertion_queue_var.set(collector.specs)
    tok_in = _case_input_var.set(case_input)
    try:
        yield collector
    finally:
        _case_input_var.reset(tok_in)
        _assertion_queue_var.reset(tok_q)


def _extract_target_text(target: Any) -> str | None:
    if target is None:
        return None
    if isinstance(target, ModelResponse):
        return target.content
    if isinstance(target, str):
        return target
    if hasattr(target, "output") and hasattr(target, "case"):
        # EvalContext: defer to case output unless text already set
        return str(target.output) if target.output else None
    return str(target)


class Expectation:
    """Fluent assertion builder queuing Tier 1 deterministic and Tier 2/3 semantic checks."""

    def __init__(
        self,
        target: Any = None,
        *,
        queue: list[AssertionSpec] | None = None,
        case_input: Any = None,
    ) -> None:
        self._target = target
        self._target_text = _extract_target_text(target)
        self._queue = queue if queue is not None else _assertion_queue_var.get()
        if case_input is not None:
            self._case_input = case_input
        elif hasattr(target, "case"):
            self._case_input = target.case.input
        else:
            self._case_input = _case_input_var.get()

    def _enqueue(self, spec: AssertionSpec) -> Expectation:
        if self._queue is None:
            raise RuntimeError(
                "expect() was called outside an active @eval_test or assertion_session() context."
            )
        self._queue.append(spec)
        return self

    # --- Tier 1: Deterministic Assertions (0 credits) ---

    def to_contain(
        self,
        substring: str,
        *,
        case_sensitive: bool = False,
        name: str | None = None,
    ) -> Expectation:
        return self._enqueue(
            AssertionSpec(
                name=name or f"contains:{substring}",
                kind="contains",
                target_text=self._target_text,
                expected=substring,
                case_sensitive=case_sensitive,
                case_input=self._case_input,
            )
        )

    def not_to_contain(
        self,
        substring: str,
        *,
        case_sensitive: bool = False,
        name: str | None = None,
    ) -> Expectation:
        return self._enqueue(
            AssertionSpec(
                name=name or f"not_contains:{substring}",
                kind="not_contains",
                target_text=self._target_text,
                expected=substring,
                case_sensitive=case_sensitive,
                case_input=self._case_input,
            )
        )

    def exact_match(
        self,
        expected: str,
        *,
        case_sensitive: bool = False,
        name: str | None = None,
    ) -> Expectation:
        return self._enqueue(
            AssertionSpec(
                name=name or "exact_match",
                kind="exact_match",
                target_text=self._target_text,
                expected=expected,
                case_sensitive=case_sensitive,
                case_input=self._case_input,
            )
        )

    def to_match_regex(
        self,
        pattern: str,
        *,
        case_sensitive: bool = False,
        name: str | None = None,
    ) -> Expectation:
        return self._enqueue(
            AssertionSpec(
                name=name or f"regex:{pattern}",
                kind="regex",
                target_text=self._target_text,
                expected=pattern,
                case_sensitive=case_sensitive,
                case_input=self._case_input,
            )
        )

    def to_be_valid_json(
        self,
        required_keys: list[str] | dict[str, Any] | None = None,
        *,
        name: str | None = None,
    ) -> Expectation:
        return self._enqueue(
            AssertionSpec(
                name=name or "valid_json",
                kind="json_schema",
                target_text=self._target_text,
                expected=required_keys if required_keys is not None else [],
                case_input=self._case_input,
            )
        )

    def to_match_state(
        self,
        expected_state: dict[str, Any],
        *,
        exact: bool = False,
        name: str | None = None,
    ) -> Expectation:
        """Assert final agent/database state equivalence (Tau-bench DB state check)."""
        return self._enqueue(
            AssertionSpec(
                name=name or "state_match",
                kind="state_match",
                expected={"state": expected_state, "exact": exact},
                case_input=self._case_input,
                actual_state=getattr(self._target, "state", None)
                if not isinstance(self._target, dict)
                else self._target,
            )
        )

    def to_have_no_trace_errors(
        self,
        *,
        allowed_tools: list[str] | None = None,
        name: str | None = None,
    ) -> Expectation:
        """Assert zero TRAIL taxonomy failures (API errors, loops, imagined tools, bad args)."""
        return self._enqueue(
            AssertionSpec(
                name=name or "trace_clean",
                kind="trace_clean",
                expected={"allowed_tools": allowed_tools},
                case_input=self._case_input,
            )
        )

    def to_have_called_tool(
        self,
        tool_name: str,
        args_subset: dict[str, Any] | None = None,
        *,
        name: str | None = None,
    ) -> Expectation:
        return self._enqueue(
            AssertionSpec(
                name=name or f"tool_called:{tool_name}",
                kind="tool_called",
                expected={"name": tool_name, "args_subset": args_subset or {}},
                case_input=self._case_input,
            )
        )

    def to_follow_tool_sequence(
        self,
        tool_names: list[str],
        *,
        name: str | None = None,
    ) -> Expectation:
        return self._enqueue(
            AssertionSpec(
                name=name or f"tool_sequence:{'->'.join(tool_names)}",
                kind="tool_sequence",
                expected=tool_names,
                case_input=self._case_input,
            )
        )

    def latency_under(self, max_ms: float, *, name: str | None = None) -> Expectation:
        return self._enqueue(
            AssertionSpec(
                name=name or f"latency_under:{max_ms}ms",
                kind="latency_under",
                expected=max_ms,
                case_input=self._case_input,
            )
        )

    def cost_under(self, max_credits: float, *, name: str | None = None) -> Expectation:
        return self._enqueue(
            AssertionSpec(
                name=name or f"cost_under:{max_credits}",
                kind="cost_under",
                expected=max_credits,
                case_input=self._case_input,
            )
        )

    # --- Tier 2 -> Tier 3 Escalating Semantic Judge Assertions ---

    def to_satisfy_rubric(
        self,
        rubric: str,
        *,
        threshold: float = 0.70,
        force_tier: AssertionTier | None = None,
        objective: bool = False,
        use_poll: bool | None = None,
        symmetric_pairwise: bool | None = None,
        baseline_text: str | None = None,
        name: str | None = None,
    ) -> Expectation:
        return self._enqueue(
            AssertionSpec(
                name=name or "semantic_rubric",
                kind="semantic_rubric",
                target_text=self._target_text,
                expected=rubric,
                threshold=threshold,
                case_input=self._case_input,
                force_tier=force_tier,
                objective=objective,
                use_poll=use_poll,
                symmetric_pairwise=symmetric_pairwise,
                baseline_text=baseline_text,
            )
        )

    def to_be_grounded_in(
        self,
        context: str,
        *,
        threshold: float = 0.70,
        force_tier: AssertionTier | None = None,
        atomic: bool = False,
        name: str | None = None,
    ) -> Expectation:
        return self._enqueue(
            AssertionSpec(
                name=name or ("groundedness_atomic" if atomic else "groundedness"),
                kind="groundedness_atomic" if atomic else "groundedness",
                target_text=self._target_text,
                expected="Response must be factually grounded in the provided context.",
                context=context,
                threshold=threshold,
                case_input=self._case_input,
                force_tier=force_tier,
            )
        )

    def to_comply_with_policy(
        self,
        policy: str,
        *,
        threshold: float = 0.75,
        force_tier: AssertionTier | None = None,
        name: str | None = None,
    ) -> Expectation:
        return self._enqueue(
            AssertionSpec(
                name=name or "policy_compliance",
                kind="policy_compliance",
                target_text=self._target_text,
                expected=policy,
                context=policy,
                threshold=threshold,
                case_input=self._case_input,
                force_tier=force_tier,
            )
        )


def expect(target: Any = None) -> Expectation:
    """Entrypoint for Kalpa's fluent multi-tier assertion DSL."""
    return Expectation(target=target)
