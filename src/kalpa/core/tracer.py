from __future__ import annotations

import functools
import inspect
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, overload

from kalpa.models import SpanKind, SpanStatus, TokenUsage, TraceSpan

# PEP 695 type parameters used directly on trace_span


def _sanitize_value(value: Any, *, depth: int = 0) -> Any:
    """Convert arbitrary Python values into JSON-safe primitives for span storage."""
    if depth > 4:
        return repr(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): _sanitize_value(v, depth=depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(v, depth=depth + 1) for v in value]
    if hasattr(value, "model_dump"):
        return _sanitize_value(value.model_dump(mode="json"), depth=depth + 1)
    return repr(value)


class TraceRecorder:
    """Task-local collector holding all spans emitted during one evaluation case."""

    def __init__(
        self,
        trace_id: str | None = None,
        *,
        span_overrides: dict[int, TraceSpan] | None = None,
    ) -> None:
        self.trace_id = trace_id or uuid.uuid4().hex[:16]
        self._spans: list[TraceSpan] = []
        self._span_overrides: dict[int, TraceSpan] = dict(span_overrides or {})
        self._next_ordinal: int = 0

    def next_span_ordinal(self) -> int:
        """Reserve and return the next sequential span ordinal within this trace."""
        idx = self._next_ordinal
        self._next_ordinal += 1
        return idx

    def get_override(self, ordinal: int, expected_name: str | None = None) -> TraceSpan | None:
        """Return a baseline TraceSpan override for ordinal if bisect splicing is active."""
        ov = self._span_overrides.get(ordinal)
        if ov is None:
            return None
        if expected_name is not None and ov.name != expected_name:
            return None
        return ov

    def add_span(self, span: TraceSpan) -> None:
        """Append a completed TraceSpan."""
        self._spans.append(span)

    @property
    def spans(self) -> list[TraceSpan]:
        """Return a snapshot list of recorded spans ordered by start time."""
        return sorted(self._spans, key=lambda s: s.start_time_ns)


_active_trace_var: ContextVar[TraceRecorder | None] = ContextVar("kalpa_active_trace", default=None)
_span_stack_var: ContextVar[tuple[str, ...]] = ContextVar("kalpa_span_stack", default=())
_current_span_mut_var: ContextVar[dict[str, Any] | None] = ContextVar(
    "kalpa_current_span_mut", default=None
)


def active_trace() -> TraceRecorder | None:
    """Return the active TraceRecorder for the current async task, if any."""
    return _active_trace_var.get()


@contextmanager
def trace_session(
    trace_id: str | None = None,
    *,
    span_overrides: dict[int, TraceSpan] | None = None,
) -> Iterator[TraceRecorder]:
    """Create an isolated TraceRecorder scope for the current async task."""
    recorder = TraceRecorder(trace_id=trace_id, span_overrides=span_overrides)
    tok_trace = _active_trace_var.set(recorder)
    tok_stack = _span_stack_var.set(())
    try:
        yield recorder
    finally:
        _span_stack_var.reset(tok_stack)
        _active_trace_var.reset(tok_trace)


class _SpanHandle:
    """Mutable handle allowing code inside a span to attach attributes and token usage."""

    def __init__(self, span_id: str) -> None:
        self.span_id = span_id
        self.outputs: Any = None
        self.attributes: dict[str, Any] = {}
        self.token_usage: TokenUsage | None = None
        self.status: SpanStatus = SpanStatus.OK
        self.error: str | None = None

    def set_output(self, output: Any) -> None:
        self.outputs = _sanitize_value(output)

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = _sanitize_value(value)

    def set_token_usage(self, usage: TokenUsage) -> None:
        self.token_usage = usage


@contextmanager
def trace_span_ctx(
    name: str,
    *,
    kind: SpanKind | str = SpanKind.CUSTOM,
    inputs: dict[str, Any] | None = None,
) -> Iterator[_SpanHandle]:
    """Synchronous/async-safe context manager recording a single child TraceSpan."""
    recorder = _active_trace_var.get()
    resolved_kind = SpanKind(kind) if isinstance(kind, str) else kind
    span_id = uuid.uuid4().hex[:12]
    handle = _SpanHandle(span_id=span_id)

    if recorder is None:
        yield handle
        return

    stack = _span_stack_var.get()
    parent_span_id = stack[-1] if stack else None
    tok_stack = _span_stack_var.set((*stack, span_id))
    start_ns = time.perf_counter_ns()
    try:
        yield handle
    except Exception as exc:
        handle.status = SpanStatus.ERROR
        handle.error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        end_ns = time.perf_counter_ns()
        _span_stack_var.reset(tok_stack)
        duration_ms = round((end_ns - start_ns) / 1_000_000.0, 3)
        recorder.add_span(
            TraceSpan(
                span_id=span_id,
                parent_span_id=parent_span_id,
                trace_id=recorder.trace_id,
                name=name,
                kind=resolved_kind,
                start_time_ns=start_ns,
                end_time_ns=end_ns,
                duration_ms=duration_ms,
                inputs=_sanitize_value(inputs or {}),
                outputs=handle.outputs,
                attributes=handle.attributes,
                token_usage=handle.token_usage,
                status=handle.status,
                error=handle.error,
            )
        )


def _bind_call_inputs(
    func: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    try:
        sig = inspect.signature(func)
        bound = sig.bind_partial(*args, **kwargs)
        result: dict[str, Any] = {}
        for k, v in bound.arguments.items():
            if k in {"self", "cls", "ctx"}:
                continue
            result[k] = _sanitize_value(v)
        return result
    except Exception:
        return {"args": _sanitize_value(args), "kwargs": _sanitize_value(kwargs)}


@overload
def trace_span[**P, R](
    fn_or_name: Callable[P, R],
    *,
    kind: SpanKind | str = SpanKind.CUSTOM,
) -> Callable[P, R]: ...


@overload
def trace_span[**P, R](
    fn_or_name: str | None = None,
    *,
    kind: SpanKind | str = SpanKind.CUSTOM,
) -> Callable[[Callable[P, R]], Callable[P, R]]: ...


def trace_span[**P, R](
    fn_or_name: Callable[P, R] | str | None = None,
    *,
    kind: SpanKind | str = SpanKind.CUSTOM,
) -> Callable[[Callable[P, R]], Callable[P, R]] | Callable[P, R]:
    """Decorator recording nested spans for sync or async functions via contextvars."""

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        span_name = fn_or_name if isinstance(fn_or_name, str) else func.__name__

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                inputs = _bind_call_inputs(func, args, kwargs)
                rec = _active_trace_var.get()
                with trace_span_ctx(span_name, kind=kind, inputs=inputs) as handle:
                    if rec is not None:
                        ordinal = rec.next_span_ordinal()
                        override = rec.get_override(ordinal, span_name)
                        if override is not None:
                            handle.set_output(override.outputs)
                            handle.set_attribute("bisect_spliced", True)
                            return override.outputs
                    result = await func(*args, **kwargs)
                    handle.set_output(result)
                    return result

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(func)
        def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            inputs = _bind_call_inputs(func, args, kwargs)
            rec = _active_trace_var.get()
            with trace_span_ctx(span_name, kind=kind, inputs=inputs) as handle:
                if rec is not None:
                    ordinal = rec.next_span_ordinal()
                    override = rec.get_override(ordinal, span_name)
                    if override is not None:
                        handle.set_output(override.outputs)
                        handle.set_attribute("bisect_spliced", True)
                        return override.outputs  # type: ignore[no-any-return]
                result = func(*args, **kwargs)
                handle.set_output(result)
                return result

        return sync_wrapper

    if callable(fn_or_name):
        return decorator(fn_or_name)
    return decorator
