from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from kalpa.config import KalpaConfig
from kalpa.core.runner import EvalRunner
from kalpa.economy.billing import CreditCalculator
from kalpa.economy.cache import ContentAddressableCache, canonical_sha256
from kalpa.economy.router import AssertionSpec, JudgeRouter, _compute_geval_logprob_score
from kalpa.models import (
    AssertionOutcome,
    AssertionTier,
    CaseStatus,
    ModelResponse,
    TokenUsage,
)
from kalpa.providers.base import BaseProvider
from kalpa.providers.mock import MockProvider
from kalpa.storage.database import KalpaDatabase


def _build_token_stream(
    pieces: list[tuple[str, dict[str, float] | None]],
) -> tuple[str, list[str], list[dict[str, float]]]:
    tokens = [tok for tok, _ in pieces]
    logprobs = [
        (lp if lp is not None else {tok: 0.999}) for tok, lp in pieces
    ]
    return "".join(tokens), tokens, logprobs


def test_geval_logprob_reads_only_score_value_tokens_on_unit_scale() -> None:
    # 1. score 0.5 MUST NOT trigger old 1-5 rating map to (1.0, 1.0)
    txt_05, toks_05, lps_05 = _build_token_stream(
        [
            ('{"evidence": "Step ', None),
            ("2", {"2": 0.95, "3": 0.05}),
            (' looks fine", "score": ', None),
            ("0", {"0": 0.99}),
            (".", {".": 0.99}),
            ("5", {"5": 0.70, "6": 0.20, "4": 0.10}),
            (', "confidence": 0.88}', None),
        ]
    )
    sc_05, conf_05 = _compute_geval_logprob_score(lps_05, tokens=toks_05, content=txt_05)
    assert sc_05 is not None and conf_05 is not None
    assert 0.45 <= sc_05 <= 0.60
    assert sc_05 != 1.0

    # 2. score 1.0 MUST NOT trigger old 1-5 rating map to (0.0, 1.0)
    txt_10, toks_10, lps_10 = _build_token_stream(
        [
            ('{"evidence": "Strong answer", "score": ', None),
            ("1", {"1": 0.90, "0": 0.10}),
            (".", {".": 0.99}),
            ("0", {"0": 0.99}),
            (', "confidence": 0.95}', None),
        ]
    )
    sc_10, _conf_10 = _compute_geval_logprob_score(lps_10, tokens=toks_10, content=txt_10)
    if sc_10 is not None:
        assert sc_10 >= 0.80
        assert sc_10 != 0.0

    # 3. A "2" inside evidence text with unreliable score-token probs MUST return (None, None)
    txt_ev, toks_ev, lps_ev = _build_token_stream(
        [
            ('{"evidence": "Item ', None),
            ("2", {"2": 0.96, "3": 0.04}),
            (' has issues", "score": ', None),
            ("0", {"0": 0.99}),
            (".", {".": 0.99}),
            ("8", {"8": 0.15}),  # below 0.25 valid mass -> unreliable
            (', "confidence": 0.61}', None),
        ]
    )
    assert _compute_geval_logprob_score(lps_ev, tokens=toks_ev, content=txt_ev) == (None, None)

    # 4. Legacy token-less dicts cannot isolate score position -> (None, None)
    assert _compute_geval_logprob_score([{"5": 0.95, "4": 0.05}]) == (None, None)


def test_mock_provider_judge_emits_realistic_multitoken_logprobs() -> None:
    async def _run() -> ModelResponse:
        mock = MockProvider()
        return await mock.complete(
            [
                {"role": "system", "content": "You are a strict evaluation judge. Return valid JSON."},
                {"role": "user", "content": "RUBRIC: Helpful.\nINPUT: x\nRESPONSE: Refund approved under policy."},
            ],
            model="mock://judge-fast",
            logprobs=True,
            top_logprobs=5,
        )

    resp = asyncio.run(_run())
    assert len(resp.logprobs) > 5
    assert len(resp.logprob_tokens) == len(resp.logprobs)
    assert "".join(resp.logprob_tokens) == resp.content
    lp_score, lp_conf = _compute_geval_logprob_score(
        resp.logprobs, tokens=resp.logprob_tokens, content=resp.content
    )
    parsed = json.loads(resp.content)
    assert lp_score is not None and lp_conf is not None
    assert abs(lp_score - float(parsed["score"])) <= 0.15


def test_pairwise_labels_no_clash_pos_flip_escalation_and_uncertain(monkeypatch: Any) -> None:
    class _SpyJudgeProvider(BaseProvider):
        def __init__(self, *, has_tier3: bool = True) -> None:
            self.prompts: list[str] = []
            self.models: list[str] = []
            self.has_tier3 = has_tier3

        async def complete(
            self,
            messages: list[dict[str, Any]],
            *,
            model: str,
            temperature: float = 0.0,
            max_tokens: int = 1024,
            tools: list[dict[str, Any]] | None = None,
            response_format: dict[str, Any] | None = None,
            **kwargs: Any,
        ) -> ModelResponse:
            user_msg = str(messages[-1]["content"])
            self.prompts.append(user_msg)
            self.models.append(model)
            # Fast judge suffers extreme position bias (picks FIRST RESPONSE regardless of content)
            is_fast = model == "spy://judge-fast"
            if is_fast:
                is_ab = "FIRST RESPONSE: RespOne" in user_msg
                score = 0.92 if is_ab else 0.15  # clear pos_flip!
                payload = {"evidence": "Step 2 check", "score": score, "confidence": 0.95}
            else:
                # Tier-3 heavy judge cleanly prefers RespOne consistently across both orders
                payload = {"evidence": "Consistent heavy judgment", "score": 0.91, "confidence": 0.94}
            content = json.dumps(payload)
            return ModelResponse(
                content=content,
                model=model,
                provider="spy",
                usage=TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
                logprobs=[{content: 0.99}],
                logprob_tokens=[content],
            )

    import kalpa.economy.router as router_mod

    # 1. With Tier-3 configured: non-clashing labels & escalates to Tier 3 on pos_flip
    spy = _SpyJudgeProvider(has_tier3=True)
    monkeypatch.setattr(router_mod, "resolve_provider", lambda _m, _c: spy)
    cfg = KalpaConfig()
    cfg.providers.judge_fast_model = "spy://judge-fast"
    cfg.providers.judge_heavy_model = "spy://judge-heavy"
    router = JudgeRouter(config=cfg, cache=ContentAddressableCache(enabled=False), billing=CreditCalculator(cfg.economy))

    bpc_spec = AssertionSpec(
        name="bpc_check",
        kind="semantic_rubric",
        target_text="RespOne",
        baseline_text="RespTwo",
        expected="Which answer is correct? Pick A, B, or C.",
        symmetric_pairwise=True,
    )
    out_t3, _ = asyncio.run(
        router.evaluate(bpc_spec, run_id="r1", case_output="", spans=[], case_duration_ms=1.0, case_credits=0.0)
    )
    assert all("CANDIDATE A" not in p and "CANDIDATE B" not in p for p in spy.prompts)
    assert all("FIRST RESPONSE" in p and "SECOND RESPONSE" in p for p in spy.prompts)
    assert out_t3.escalated is True
    assert out_t3.tier_used == AssertionTier.TIER3_HEAVY_JUDGE
    assert out_t3.passed is True
    assert out_t3.status == "passed"

    # 2. Without any Tier-3 model configured: pos_flip MUST return "uncertain", NOT a normal pass
    spy_no_t3 = _SpyJudgeProvider(has_tier3=False)
    monkeypatch.setattr(router_mod, "resolve_provider", lambda _m, _c: spy_no_t3)
    cfg_no_t3 = KalpaConfig()
    cfg_no_t3.providers.judge_fast_model = "spy://judge-fast"
    cfg_no_t3.providers.judge_heavy_model = ""
    cfg_no_t3.providers.judge_reasoning_model = None
    cfg_no_t3.economy.enable_poll_jury = False
    router_no_t3 = JudgeRouter(
        config=cfg_no_t3, cache=ContentAddressableCache(enabled=False), billing=CreditCalculator(cfg_no_t3.economy)
    )
    out_unc, _ = asyncio.run(
        router_no_t3.evaluate(bpc_spec, run_id="r2", case_output="", spans=[], case_duration_ms=1.0, case_credits=0.0)
    )
    assert out_unc.status == "uncertain"
    assert out_unc.passed is False


def test_judge_cache_key_version_invalidates_v1_and_separates_bpc_orders(tmp_path: Path) -> None:
    db = KalpaDatabase(tmp_path / "state.db")
    cache = ContentAddressableCache(db, enabled=True)

    # Old v1 judge key must never collide with new make_judge_key
    legacy_v1_key = canonical_sha256(
        {
            "v": 1,
            "kind": "judge",
            "judge_model": "mock://judge-fast",
            "assertion_kind": "semantic_rubric",
            "rubric": "Helpful",
            "case_input": {"q": "hi"},
            "output_text": "hello",
            "context": "",
            "threshold": 0.7,
        }
    )
    cache.set_judge_verdict(
        legacy_v1_key,
        judge_model="mock://judge-fast",
        verdict={"score": 0.99, "confidence": 1.0, "reason": "stale v1", "naive_credits": 0.1},
    )

    new_key_ab = ContentAddressableCache.make_judge_key(
        judge_model="mock://judge-fast",
        assertion_kind="semantic_rubric",
        rubric="Helpful",
        case_input={"q": "hi"},
        output_text="hello",
        context="",
        threshold=0.7,
        prompt_variant="bpc_ab",
    )
    new_key_ba = ContentAddressableCache.make_judge_key(
        judge_model="mock://judge-fast",
        assertion_kind="semantic_rubric",
        rubric="Helpful",
        case_input={"q": "hi"},
        output_text="hello",
        context="",
        threshold=0.7,
        prompt_variant="bpc_ba",
    )
    assert new_key_ab != legacy_v1_key
    assert new_key_ab != new_key_ba
    assert cache.get_judge_verdict(new_key_ab) is None


def test_runner_marks_case_uncertain_never_passed(tmp_path: Path, monkeypatch: Any) -> None:
    class _AlwaysFlipProvider(BaseProvider):
        async def complete(
            self,
            messages: list[dict[str, Any]],
            *,
            model: str,
            temperature: float = 0.0,
            max_tokens: int = 1024,
            tools: list[dict[str, Any]] | None = None,
            response_format: dict[str, Any] | None = None,
            **kwargs: Any,
        ) -> ModelResponse:
            user_msg = str(messages[-1]["content"])
            score = 0.95 if "FIRST RESPONSE: CandidateOut" in user_msg else 0.10
            txt = json.dumps({"evidence": "flip", "score": score, "confidence": 0.9})
            return ModelResponse(content=txt, model=model, provider="flip")

    import kalpa.economy.router as router_mod

    monkeypatch.setattr(router_mod, "resolve_provider", lambda _m, _c: _AlwaysFlipProvider())

    suite_file = tmp_path / "test_bpc_uncertain.py"
    suite_file.write_text(
        """
from kalpa import EvalContext, eval_test, expect

@eval_test(name="bpc_case")
async def test_bpc_flip(ctx: EvalContext) -> None:
    ctx.output = "CandidateOut"
    ctx.expect("CandidateOut").to_satisfy_rubric(
        "Compare", baseline_text="BaselineOut", symmetric_pairwise=True, threshold=0.50
    )
""",
        encoding="utf-8",
    )

    cfg = KalpaConfig(db_path=tmp_path / ".kalpa" / "state.db")
    cfg.providers.judge_heavy_model = ""
    cfg.economy.enable_poll_jury = False
    db = KalpaDatabase(cfg.db_path)
    runner = EvalRunner(config=cfg, db=db)
    run = asyncio.run(runner.run(suite_file))
    assert len(run.results) == 1
    assert run.results[0].status == CaseStatus.UNCERTAIN
    assert run.economy.passed_cases == 0
    assert run.pass_rate == 0.0
    assert run.results[0].assertions[0].status == "uncertain"
    assert run.results[0].assertions[0].passed is False
    # Verify AssertionOutcome default back-compat when status omitted
    legacy_out = AssertionOutcome(
        assertion_id="a1",
        name="n",
        kind="k",
        passed=False,
        score=0.2,
        tier_used=AssertionTier.TIER1_DETERMINISTIC,
    )
    assert legacy_out.status == "failed"


def test_tier3_bpc_flip_returns_uncertain_with_both_scores(monkeypatch: Any) -> None:
    class _BothOrdersFlipProvider(BaseProvider):
        async def complete(
            self,
            messages: list[dict[str, Any]],
            *,
            model: str,
            temperature: float = 0.0,
            max_tokens: int = 1024,
            tools: list[dict[str, Any]] | None = None,
            response_format: dict[str, Any] | None = None,
            **kwargs: Any,
        ) -> ModelResponse:
            user_msg = str(messages[-1]["content"])
            is_ab = "FIRST RESPONSE: RespOne" in user_msg
            # Both Tier 2 and Tier 3 disagree strongly across AB vs BA
            score = (0.92 if is_ab else 0.15) if model == "spy://judge-fast" else (0.88 if is_ab else 0.12)
            txt = json.dumps({"evidence": "Order flip check", "score": score, "confidence": 0.9})
            return ModelResponse(content=txt, model=model, provider="flip")

    import kalpa.economy.router as router_mod

    monkeypatch.setattr(router_mod, "resolve_provider", lambda _m, _c: _BothOrdersFlipProvider())
    cfg = KalpaConfig()
    cfg.providers.judge_fast_model = "spy://judge-fast"
    cfg.providers.judge_heavy_model = "spy://judge-heavy"
    router = JudgeRouter(
        config=cfg, cache=ContentAddressableCache(enabled=False), billing=CreditCalculator(cfg.economy)
    )
    spec = AssertionSpec(
        name="bpc_t3_flip",
        kind="semantic_rubric",
        target_text="RespOne",
        baseline_text="RespTwo",
        expected="Pick better response",
        symmetric_pairwise=True,
    )
    out, _ = asyncio.run(
        router.evaluate(spec, run_id="r_t3", case_output="", spans=[], case_duration_ms=1.0, case_credits=0.0)
    )
    assert out.escalated is True
    assert out.tier_used == AssertionTier.TIER3_HEAVY_JUDGE
    assert out.status == "uncertain"
    assert out.passed is False
    assert "0.88" in out.reason and "0.12" in out.reason


def test_poll_jury_pairwise_sees_both_responses_and_handles_flips(monkeypatch: Any) -> None:
    class _PollPairwiseProvider(BaseProvider):
        def __init__(self, *, jury_flips: bool) -> None:
            self.calls: list[tuple[str, str]] = []
            self.jury_flips = jury_flips

        async def complete(
            self,
            messages: list[dict[str, Any]],
            *,
            model: str,
            temperature: float = 0.0,
            max_tokens: int = 1024,
            tools: list[dict[str, Any]] | None = None,
            response_format: dict[str, Any] | None = None,
            **kwargs: Any,
        ) -> ModelResponse:
            user_msg = str(messages[-1]["content"])
            self.calls.append((model, user_msg))
            is_ab = "FIRST RESPONSE: RespOne" in user_msg
            if model == "spy://judge-fast":
                score = 0.90 if is_ab else 0.10  # Tier 2 flips -> escalates to PoLL jury
            elif self.jury_flips:
                score = 0.86 if is_ab else 0.14  # PoLL jurors also flip
            else:
                score = 0.89  # PoLL jurors consistently prefer RespOne in both orders
            txt = json.dumps({"evidence": "PoLL pairwise check", "score": score, "confidence": 0.92})
            return ModelResponse(content=txt, model=model, provider="poll_spy")

    import kalpa.economy.router as router_mod

    spec = AssertionSpec(
        name="bpc_poll",
        kind="semantic_rubric",
        target_text="RespOne",
        baseline_text="RespTwo",
        expected="Pick better response",
        symmetric_pairwise=True,
        use_poll=True,
    )

    # 1. Consistent PoLL jury sees BOTH responses and both orders and resolves to pass
    spy_ok = _PollPairwiseProvider(jury_flips=False)
    monkeypatch.setattr(router_mod, "resolve_provider", lambda _m, _c: spy_ok)
    cfg = KalpaConfig()
    cfg.providers.judge_fast_model = "spy://judge-fast"
    cfg.providers.judge_poll_models = ["spy://poll-1", "spy://poll-2"]
    cfg.economy.enable_poll_jury = True
    router_ok = JudgeRouter(
        config=cfg, cache=ContentAddressableCache(enabled=False), billing=CreditCalculator(cfg.economy)
    )
    out_ok, _ = asyncio.run(
        router_ok.evaluate(spec, run_id="r_p1", case_output="", spans=[], case_duration_ms=1.0, case_credits=0.0)
    )
    poll_msgs = [msg for mdl, msg in spy_ok.calls if mdl.startswith("spy://poll-")]
    assert len(poll_msgs) == 4  # 2 jurors x 2 orders
    assert all("FIRST RESPONSE" in m and "SECOND RESPONSE" in m for m in poll_msgs)
    assert out_ok.escalated is True
    assert out_ok.status == "passed"
    assert out_ok.passed is True

    # 2. Flipping PoLL jury returns uncertain, never pass/fail
    spy_flip = _PollPairwiseProvider(jury_flips=True)
    monkeypatch.setattr(router_mod, "resolve_provider", lambda _m, _c: spy_flip)
    router_flip = JudgeRouter(
        config=cfg, cache=ContentAddressableCache(enabled=False), billing=CreditCalculator(cfg.economy)
    )
    out_unc, _ = asyncio.run(
        router_flip.evaluate(spec, run_id="r_p2", case_output="", spans=[], case_duration_ms=1.0, case_credits=0.0)
    )
    assert out_unc.escalated is True
    assert out_unc.status == "uncertain"
    assert out_unc.passed is False
    assert "0.86" in out_unc.reason and "0.14" in out_unc.reason


def test_uncertain_counts_dashboard_filter_cli_strict_and_diff_ci(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from typer.testing import CliRunner

    import kalpa.economy.router as router_mod
    from kalpa.cli import app
    from kalpa.reporting.html_dashboard import generate_html_dashboard
    from kalpa.reporting.terminal import render_run_report

    class _MixedCliProvider(BaseProvider):
        async def complete(
            self,
            messages: list[dict[str, Any]],
            *,
            model: str,
            temperature: float = 0.0,
            max_tokens: int = 1024,
            tools: list[dict[str, Any]] | None = None,
            response_format: dict[str, Any] | None = None,
            **kwargs: Any,
        ) -> ModelResponse:
            user_msg = str(messages[-1]["content"])
            # Candidate flipped across orders when running as candidate; baseline passes cleanly
            if "CandidateOut" in user_msg and "FIRST RESPONSE: CandidateOut" in user_msg:
                score = 0.95
            elif "CandidateOut" in user_msg:
                score = 0.10
            else:
                score = 0.92
            txt = json.dumps({"evidence": "cli test", "score": score, "confidence": 0.92})
            return ModelResponse(content=txt, model=model, provider="cli_mix")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(router_mod, "resolve_provider", lambda _m, _c: _MixedCliProvider())

    base_suite = tmp_path / "test_base.py"
    base_suite.write_text(
        """
from kalpa import EvalContext, eval_test

@eval_test(name="base_case")
async def test_ok(ctx: EvalContext) -> None:
    ctx.output = "BaseOut"
    ctx.expect("BaseOut").to_satisfy_rubric(
        "Compare", baseline_text="OtherOut", symmetric_pairwise=True, threshold=0.50
    )
""",
        encoding="utf-8",
    )
    cand_suite = tmp_path / "test_cand.py"
    cand_suite.write_text(
        """
from kalpa import EvalContext, eval_test

@eval_test(name="base_case")
async def test_flip(ctx: EvalContext) -> None:
    ctx.output = "CandidateOut"
    ctx.expect("CandidateOut").to_satisfy_rubric(
        "Compare", baseline_text="OtherOut", symmetric_pairwise=True, threshold=0.50
    )
""",
        encoding="utf-8",
    )

    # Configure no Tier 3 model in kalpa.toml so pos_flip resolves to CaseStatus.UNCERTAIN
    runner_cli = CliRunner()
    assert runner_cli.invoke(app, ["init"]).exit_code == 0
    cfg_path = tmp_path / "kalpa.toml"
    cfg_path.write_text(
        cfg_path.read_text(encoding="utf-8").replace(
            'judge_heavy_model = "mock://judge-heavy"',
            'judge_heavy_model = ""',
        ),
        encoding="utf-8",
    )

    # 1. Baseline passes cleanly
    res_base = runner_cli.invoke(
        app, ["run", str(base_suite), "--save-baseline", "--baseline-name", "main", "--strict"]
    )
    assert res_base.exit_code == 0, res_base.output

    # 2. Candidate produces UNCERTAIN -> `kalpa run --strict` MUST exit 1, counts add up, HTML filter works
    cand_json = tmp_path / "cand.json"
    cand_html = tmp_path / "cand.html"
    res_cand = runner_cli.invoke(
        app,
        ["run", str(cand_suite), "--strict", "--json-out", str(cand_json), "--html", str(cand_html)],
    )
    assert res_cand.exit_code == 1
    assert "uncertain=1" in res_cand.output
    run_data = json.loads(cand_json.read_text(encoding="utf-8"))
    econ = run_data["economy"]
    assert econ["uncertain_cases"] == 1
    assert (
        econ["passed_cases"] + econ["failed_cases"] + econ["uncertain_cases"] + econ["error_cases"]
        == econ["total_cases"]
    )

    # HTML dashboard & terminal report surface uncertain counts and filter button
    html_txt = cand_html.read_text(encoding="utf-8")
    assert "1 uncertain" in html_txt
    assert "setFilter('uncertain', this)" in html_txt
    assert "Uncertain (1)" in html_txt

    # 3. `kalpa diff --ci` treats UNCERTAIN as non-passing and fails gate
    res_diff = runner_cli.invoke(app, ["diff", "main", "--ci"])
    assert res_diff.exit_code == 1
    assert "GATE FAILED" in res_diff.output

    # Keep direct references checked cleanly
    assert callable(generate_html_dashboard) and callable(render_run_report)
