from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(UTC).isoformat()


class TokenUsage(BaseModel):
    """Token accounting and unit-economics metadata for a model invocation or case."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    credits: float = 0.0


class ToolCall(BaseModel):
    """Normalized tool call emitted by an agent or LLM provider."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: Any = None


class ModelResponse(BaseModel):
    """Normalized response returned by all kalpa provider adapters."""

    content: str
    model: str
    provider: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = 0.0
    cache_hit: bool = False
    raw: dict[str, Any] = Field(default_factory=dict)


class SpanKind(StrEnum):
    """Semantic classification of a trace span."""

    LLM = "llm"
    TOOL = "tool"
    RETRIEVAL = "retrieval"
    GUARDRAIL = "guardrail"
    AGENT = "agent"
    CUSTOM = "custom"


class SpanStatus(StrEnum):
    """Execution outcome of a trace span."""

    OK = "ok"
    ERROR = "error"


class TraceSpan(BaseModel):
    """Single node in an isolated execution trace tree."""

    span_id: str
    parent_span_id: str | None = None
    trace_id: str
    name: str
    kind: SpanKind = SpanKind.CUSTOM
    start_time_ns: int
    end_time_ns: int
    duration_ms: float
    inputs: dict[str, Any] = Field(default_factory=dict)
    outputs: Any = None
    attributes: dict[str, Any] = Field(default_factory=dict)
    token_usage: TokenUsage | None = None
    status: SpanStatus = SpanStatus.OK
    error: str | None = None


class AssertionTier(StrEnum):
    """3-tier judge escalation tier used to evaluate an assertion."""

    TIER1_DETERMINISTIC = "tier1_deterministic"
    TIER2_FAST_JUDGE = "tier2_fast_judge"
    TIER3_HEAVY_JUDGE = "tier3_heavy_judge"


class AssertionOutcome(BaseModel):
    """Evaluation result for a single assertion, including tier escalation and billing info."""

    assertion_id: str
    name: str
    kind: str
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    tier_used: AssertionTier
    escalated: bool = False
    escalation_reason: str | None = None
    cache_hit: bool = False
    expected: Any = None
    actual: Any = None
    reason: str = ""
    credits_used: float = 0.0
    naive_credits: float = 0.0
    latency_ms: float = 0.0


class EvalCase(BaseModel):
    """Single evaluation input case loaded from dataset or inline definition."""

    case_id: str
    name: str
    input: dict[str, Any] = Field(default_factory=dict)
    expected: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class CaseStatus(StrEnum):
    """Overall execution outcome of an eval case."""

    PASSED = "passed"
    FAILED = "failed"
    ERROR = "error"


class CaseResult(BaseModel):
    """Full execution record for a single eval case including every span and assertion."""

    case_id: str
    test_name: str
    status: CaseStatus
    score: float = Field(ge=0.0, le=1.0)
    output: str = ""
    spans: list[TraceSpan] = Field(default_factory=list)
    assertions: list[AssertionOutcome] = Field(default_factory=list)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    duration_ms: float = 0.0
    cache_hits: int = 0
    actual_credits: float = 0.0
    naive_credits: float = 0.0
    tags: list[str] = Field(default_factory=list)
    error: str | None = None


class EconomySummary(BaseModel):
    """DeepSeek-style unit-economics and savings telemetry for an evaluation run."""

    total_cases: int = 0
    passed_cases: int = 0
    failed_cases: int = 0
    error_cases: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    cache_hit_rate: float = 0.0
    tier1_count: int = 0
    tier2_count: int = 0
    tier3_count: int = 0
    escalations_count: int = 0
    is_offpeak: bool = False
    rate_multiplier: float = 1.0
    actual_credits: float = 0.0
    naive_credits: float = 0.0
    saved_credits: float = 0.0
    savings_pct: float = 0.0


class EvalRun(BaseModel):
    """Complete persisted evaluation run with full results, economy summary, and Merkle root."""

    run_id: str
    git_commit: str = "unknown"
    git_branch: str = "unknown"
    git_dirty: bool = False
    model: str
    judge_fast_model: str
    judge_heavy_model: str
    suite_path: str
    started_at: str = Field(default_factory=utc_now_iso)
    finished_at: str = Field(default_factory=utc_now_iso)
    is_offpeak: bool = False
    results: list[CaseResult] = Field(default_factory=list)
    economy: EconomySummary = Field(default_factory=EconomySummary)
    merkle_root: str = ""

    @property
    def pass_rate(self) -> float:
        """Compute fraction of passed cases."""
        if not self.results:
            return 0.0
        passed = sum(1 for r in self.results if r.status == CaseStatus.PASSED)
        return passed / len(self.results)

    @property
    def avg_score(self) -> float:
        """Compute average case score across the run."""
        if not self.results:
            return 0.0
        return sum(r.score for r in self.results) / len(self.results)


class CaseDiffStatus(StrEnum):
    """Classification of baseline vs candidate outcome transition."""

    UNCHANGED = "unchanged"
    IMPROVED = "improved"
    REGRESSED = "regressed"
    NEW_PASS = "new_pass"
    NEW_FAIL = "new_fail"
    ADDED = "added"
    REMOVED = "removed"


class AssertionDiff(BaseModel):
    """Per-assertion delta between baseline and candidate."""

    name: str
    baseline_passed: bool | None = None
    candidate_passed: bool | None = None
    baseline_score: float | None = None
    candidate_score: float | None = None
    tier_baseline: AssertionTier | None = None
    tier_candidate: AssertionTier | None = None


class CaseDiff(BaseModel):
    """Complete case-level comparison between baseline and candidate runs."""

    case_id: str
    test_name: str
    status: CaseDiffStatus
    baseline_score: float | None = None
    candidate_score: float | None = None
    score_delta: float = 0.0
    baseline_passed: bool | None = None
    candidate_passed: bool | None = None
    baseline_output: str = ""
    candidate_output: str = ""
    baseline_spans: list[TraceSpan] = Field(default_factory=list)
    candidate_spans: list[TraceSpan] = Field(default_factory=list)
    assertion_diffs: list[AssertionDiff] = Field(default_factory=list)
    latency_delta_ms: float = 0.0
    credits_delta: float = 0.0


class RunDiff(BaseModel):
    """Full diff report and CI gate verdict comparing baseline and candidate runs."""

    baseline_run_id: str
    candidate_run_id: str
    baseline_model: str
    candidate_model: str
    case_diffs: list[CaseDiff] = Field(default_factory=list)
    pass_rate_baseline: float = 0.0
    pass_rate_candidate: float = 0.0
    avg_score_baseline: float = 0.0
    avg_score_candidate: float = 0.0
    regressions_count: int = 0
    improvements_count: int = 0
    gate_passed: bool = True
    gate_failures: list[str] = Field(default_factory=list)


class MerkleProofStep(BaseModel):
    """Single sibling step in a binary Merkle inclusion proof."""

    sibling_hash: str
    position: Literal["left", "right"]


class RunAttestation(BaseModel):
    """Cryptographically verifiable SHA-256 Merkle attestation for an evaluation run."""

    schema_version: str = "kalpa.attestation.v1"
    run_id: str
    merkle_root: str
    leaf_hashes: dict[str, str] = Field(default_factory=dict)
    leaf_count: int = 0
    proofs_by_case: dict[str, list[MerkleProofStep]] = Field(default_factory=dict)
    git_commit: str = "unknown"
    git_branch: str = "unknown"
    model: str
    suite_path: str
    pass_rate: float
    avg_score: float
    economy: EconomySummary
    created_at: str = Field(default_factory=utc_now_iso)
    manifest_sha256: str = ""


class CreditLedgerEntry(BaseModel):
    """Individual billing ledger record stored in SQLite."""

    entry_id: int | None = None
    run_id: str
    timestamp: str = Field(default_factory=utc_now_iso)
    category: str
    model: str
    is_offpeak: bool
    rate_multiplier: float
    actual_credits: float
    naive_credits: float
    saved_credits: float
    details: dict[str, Any] = Field(default_factory=dict)
