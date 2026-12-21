from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Literal

from kalpa.models import SpanKind, SpanStatus, TraceDiagnostic, TraceSpan

_HTTP_PATTERNS: tuple[tuple[re.Pattern[str], str, Literal["high", "medium", "low"]], ...] = (
    (re.compile(r"\b429\b|rate.?limit", re.I), "Execution::API::RateLimit", "high"),
    (re.compile(r"\b(401|403)\b|unauthorized|forbidden|auth.*fail", re.I), "Execution::API::AuthError", "high"),
    (re.compile(r"\b404\b|not found", re.I), "Execution::API::NotFound", "medium"),
    (re.compile(r"\b(500|502|503|504)\b|internal server error|service unavailable", re.I), "Execution::API::ServiceError", "high"),
    (re.compile(r"timeout|timed out|deadline exceeded", re.I), "Execution::Timeout", "high"),
)


def _extract_called_tools(spans: list[TraceSpan]) -> list[tuple[TraceSpan, str, dict[str, Any]]]:
    called: list[tuple[TraceSpan, str, dict[str, Any]]] = []
    for sp in spans:
        if sp.kind in {SpanKind.TOOL, SpanKind.RETRIEVAL, SpanKind.GUARDRAIL}:
            called.append((sp, sp.name, sp.inputs))
        for tc in sp.attributes.get("tool_calls", []):
            if isinstance(tc, dict) and "name" in tc:
                args = tc.get("arguments")
                called.append((sp, str(tc["name"]), dict(args) if isinstance(args, dict) else {}))
    return called


def analyze_trace(
    spans: list[TraceSpan],
    *,
    allowed_tools: list[str] | None = None,
    loop_threshold: int = 3,
) -> list[TraceDiagnostic]:
    """Classify structured TraceSpan failures into the TRAIL error taxonomy (arXiv:2505.08638)."""
    diagnostics: list[TraceDiagnostic] = []
    if not spans:
        return diagnostics

    allowed_set = set(allowed_tools) if allowed_tools is not None else None
    tool_invocations: Counter[tuple[str, str]] = Counter()

    for sp in spans:
        combined_text = " ".join(
            part for part in (sp.error or "", str(sp.outputs or "")) if part
        )

        # 1. Execution::API & Timeout diagnostics
        matched_http = False
        for pattern, category, severity in _HTTP_PATTERNS:
            if pattern.search(combined_text):
                diagnostics.append(
                    TraceDiagnostic(
                        span_id=sp.span_id,
                        span_name=sp.name,
                        branch="execution",
                        category=category,
                        severity=severity,
                        detail=combined_text[:180],
                    )
                )
                matched_http = True
                break

        if sp.status == SpanStatus.ERROR and not matched_http:
            diagnostics.append(
                TraceDiagnostic(
                    span_id=sp.span_id,
                    span_name=sp.name,
                    branch="execution",
                    category="Execution::RuntimeError",
                    severity="high",
                    detail=(sp.error or "Span terminated with ERROR status")[:180],
                )
            )

    for sp, tool_name, args in _extract_called_tools(spans):
        # 2. Reasoning::FormattingError (malformed JSON arguments captured by adapter)
        if "raw" in args and len(args) == 1 and isinstance(args["raw"], str):
            diagnostics.append(
                TraceDiagnostic(
                    span_id=sp.span_id,
                    span_name=sp.name,
                    branch="reasoning",
                    category="Reasoning::FormattingError",
                    severity="high",
                    detail=f"Malformed tool JSON arguments for '{tool_name}': {args['raw'][:120]}",
                )
            )

        # 3. Reasoning::Hallucination::ImaginedTool (Gorilla / BFCL ungrounded API check)
        if allowed_set is not None and tool_name not in allowed_set:
            diagnostics.append(
                TraceDiagnostic(
                    span_id=sp.span_id,
                    span_name=sp.name,
                    branch="reasoning",
                    category="Reasoning::Hallucination::ImaginedTool",
                    severity="high",
                    detail=f"Tool '{tool_name}' is not in declared tool allowlist {sorted(allowed_set)}.",
                )
            )

        sig_key = (tool_name, json.dumps(args, sort_keys=True, default=str))
        tool_invocations[sig_key] += 1

    # 4. Planning::ResourceAbuse (repeated identical tool invocations / infinite retry loops)
    for (tool_name, _args_json), count in tool_invocations.items():
        if count >= loop_threshold:
            diagnostics.append(
                TraceDiagnostic(
                    span_id=spans[-1].span_id,
                    span_name=tool_name,
                    branch="planning",
                    category="Planning::ResourceAbuse",
                    severity="medium",
                    detail=f"Repeated identical call to '{tool_name}' {count}x (>= {loop_threshold}).",
                )
            )

    return diagnostics
