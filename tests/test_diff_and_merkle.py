from __future__ import annotations

from kalpa.config import GateConfig
from kalpa.diff.engine import diff_runs
from kalpa.diff.merkle import (
    build_merkle_tree,
    create_attestation,
    hash_case_leaf,
    verify_attestation,
    verify_inclusion_proof,
)
from kalpa.models import CaseDiffStatus, CaseResult, CaseStatus, EconomySummary, EvalRun


def _make_run(run_id: str, model: str, scores: list[tuple[str, CaseStatus, float]]) -> EvalRun:
    results = [
        CaseResult(
            case_id=cid,
            test_name="test_case",
            status=st,
            score=sc,
            output=f"{model}:{cid}:{sc}",
        )
        for cid, st, sc in scores
    ]
    tree = build_merkle_tree(results)
    passed = sum(1 for _, st, _ in scores if st == CaseStatus.PASSED)
    return EvalRun(
        run_id=run_id,
        model=model,
        judge_fast_model="mock://judge-fast",
        judge_heavy_model="mock://judge-heavy",
        suite_path="suite.py",
        results=results,
        economy=EconomySummary(total_cases=len(results), passed_cases=passed),
        merkle_root=tree.root,
    )


def test_merkle_tree_proofs_and_tamper_detection() -> None:
    run = _make_run(
        "run_merkle_1",
        "mock://support-agent-v1",
        [
            ("c3", CaseStatus.PASSED, 0.95),
            ("c1", CaseStatus.PASSED, 0.90),
            ("c2", CaseStatus.FAILED, 0.40),
        ],
    )
    tree = build_merkle_tree(run.results)
    assert tree.ordered_case_ids == ["c1", "c2", "c3"]

    for res in run.results:
        proof = tree.get_inclusion_proof(res.case_id)
        assert verify_inclusion_proof(hash_case_leaf(res), proof, tree.root) is True

    att = create_attestation(run)
    ok, errors = verify_attestation(att, run=run)
    assert ok is True
    assert errors == []

    # Mutate one character in a case output -> tamper detection must fail
    tampered = run.model_copy(deep=True)
    tampered.results[0].output += "!"
    ok_tampered, err_tampered = verify_attestation(att, run=tampered)
    assert ok_tampered is False
    assert len(err_tampered) >= 1

    # Mutate attestation manifest itself -> fails standalone verification
    bad_att = att.model_copy(deep=True)
    bad_att.pass_rate = 0.0
    ok_bad, err_bad = verify_attestation(bad_att)
    assert ok_bad is False
    assert any("Manifest SHA-256 mismatch" in e for e in err_bad)


def test_diff_engine_regressions_and_ci_gate() -> None:
    baseline = _make_run(
        "run_base",
        "v1",
        [
            ("case_1", CaseStatus.PASSED, 0.95),
            ("case_2", CaseStatus.PASSED, 0.90),
            ("case_3", CaseStatus.FAILED, 0.30),
        ],
    )
    candidate = _make_run(
        "run_cand",
        "v2",
        [
            ("case_1", CaseStatus.PASSED, 0.95),
            ("case_2", CaseStatus.FAILED, 0.25),  # regression (new_fail)
            ("case_3", CaseStatus.PASSED, 0.88),  # improvement (new_pass)
            ("case_4", CaseStatus.PASSED, 0.92),  # added
        ],
    )

    diff = diff_runs(baseline, candidate, gate_config=GateConfig(max_regressions=0, min_pass_rate=0.70))
    assert diff.regressions_count == 1
    assert diff.improvements_count == 1
    assert diff.gate_passed is False
    assert len(diff.case_diffs) == 4

    by_id = {cd.case_id: cd for cd in diff.case_diffs}
    assert by_id["case_1"].status == CaseDiffStatus.UNCHANGED
    assert by_id["case_2"].status == CaseDiffStatus.NEW_FAIL
    assert by_id["case_3"].status == CaseDiffStatus.NEW_PASS
    assert by_id["case_4"].status == CaseDiffStatus.ADDED
