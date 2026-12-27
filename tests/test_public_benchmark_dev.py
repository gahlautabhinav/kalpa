from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.public_benchmark import (  # noqa: E402
    JudgeBenchItem,
    RAGTruthItem,
    UniformQwenJudge,
    balanced_accuracy,
    chunk_tokens_with_tokenizer,
    cluster_bootstrap_metric,
    dual_rate_random_ragtruth_control,
    first_differing_token_ids,
    parse_pairwise_verdict,
    partition_judgebench_items,
    partition_ragtruth_items,
    question_cluster_id,
    random_escalation_verdict,
    score_deberta_ragtruth,
)


def test_judgebench_shared_questions_stay_in_same_split() -> None:
    items = [
        JudgeBenchItem(
            pair_id="gpt:1",
            question_cluster=question_cluster_id("What is 2+2?"),
            subset="gpt",
            source="math",
            question="What is 2+2?",
            response_a="4",
            response_b="5",
            gold="A",
        ),
        JudgeBenchItem(
            pair_id="claude:1",
            question_cluster=question_cluster_id("  What is 2+2? "),
            subset="claude",
            source="math",
            question="What is 2+2?",
            response_a="Four",
            response_b="Three",
            gold="A",
        ),
    ]
    for i in range(10):
        items.append(
            JudgeBenchItem(
                pair_id=f"gpt:u{i}",
                question_cluster=question_cluster_id(f"Unique Q {i}"),
                subset="gpt",
                source="logic",
                question=f"Unique Q {i}",
                response_a="yes",
                response_b="no",
                gold="A",
            )
        )
    dev, test = partition_judgebench_items(items, target_dev_pairs=3, seed=42)
    dev_q = {it.question_cluster for it in dev}
    test_q = {it.question_cluster for it in test}
    assert dev_q.isdisjoint(test_q)


def test_ragtruth_source_clustering_and_dual_rate_control() -> None:
    train_pool: list[RAGTruthItem] = []
    for task in ("QA", "Data2txt", "Summary"):
        for d in range(4):
            sid = f"{task}_tr_{d}"
            for r in range(6):
                train_pool.append(
                    RAGTruthItem(
                        response_id=f"{sid}_{r}",
                        source_id=sid,
                        task_type=task,
                        model_name="m",
                        quality="good",
                        context="Doc text.",
                        prompt="P",
                        response="Ans",
                        supported_primary=(r % 2 == 0),
                        supported_implicit_ok=True,
                        has_implicit_true_only=False,
                    )
                )
    test_pool = [
        RAGTruthItem(
            response_id=f"te_{i}",
            source_id=f"QA_te_{i // 6}",
            task_type="QA",
            model_name="m",
            quality="good",
            context="Doc",
            prompt="P",
            response="Ans",
            supported_primary=True,
            supported_implicit_ok=True,
            has_implicit_true_only=False,
        )
        for i in range(12)
    ]
    dev, test = partition_ragtruth_items(train_pool, test_pool, dev_docs_per_task=2, test_docs_per_task=2, seed=42)
    assert len(dev) == 3 * 2 * 6
    assert len(test) == 12
    assert {x.source_id for x in dev}.isdisjoint({x.source_id for x in test})

    ctrl = dual_rate_random_ragtruth_control(
        [True, False, True, False],
        [True, False, True, True],
        [True, False, False, False],
        [True, False, False, False],
        1.0,
        [0.5] * 4,
        [1.0] * 4,
        r1_rate=0.5,
        r2_rate=0.25,
        n_draws=200,
    )
    assert ctrl["r1_rate"] == 0.5 and ctrl["r2_rate"] == 0.25
    assert random_escalation_verdict(0.01, 0.05) == "Win"
    assert random_escalation_verdict(-0.05, -0.01) == "Loss"
    assert random_escalation_verdict(-0.02, 0.03) == "Unclear"
    assert balanced_accuracy([True, False], [True, False]) == 1.0


def test_deberta_sentence_chunking_on_few_dev_rows() -> None:
    import importlib.util

    import pytest

    if importlib.util.find_spec("transformers") is None:
        pytest.skip("transformers extra not installed")

    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained("cross-encoder/nli-deberta-v3-small", local_files_only=True)
    except OSError:
        pytest.skip("nli-deberta-v3-small not cached locally")
    filler = " ".join([f"Paragraph {i}: regional failover nodes sync telemetry logs every minute." for i in range(60)])
    long_doc = (
        f"Acme Cloud provides a 99.95% monthly uptime SLA with multi-AZ failover. {filler} "
        "Enterprise workspaces retain backups for 365 days and encrypt data with AES-256."
    )
    chunks = chunk_tokens_with_tokenizer(tok, long_doc, max_chunk_tokens=300, stride=64)
    assert len(chunks) >= 2
    assert all(len(tok.encode(c, add_special_tokens=False)) <= 300 for c in chunks)

    rows = [
        RAGTruthItem(
            response_id="d1",
            source_id="s1",
            task_type="QA",
            model_name="m",
            quality="good",
            context=long_doc,
            prompt="P",
            response="Acme Cloud provides a 99.95% monthly uptime SLA. Enterprise workspaces retain backups for 365 days.",
            supported_primary=True,
            supported_implicit_ok=True,
            has_implicit_true_only=False,
        ),
        RAGTruthItem(
            response_id="d2",
            source_id="s2",
            task_type="QA",
            model_name="m",
            quality="good",
            context=long_doc,
            prompt="P",
            response="Acme Cloud operates quantum teleportation satellites and deletes backups after 1 day.",
            supported_primary=False,
            supported_implicit_ok=False,
            has_implicit_true_only=False,
        ),
    ]
    scored = score_deberta_ragtruth(rows)
    assert len(scored) == 2
    assert scored[0]["score"] > scored[1]["score"]

    # Cluster bootstrap sanity
    lo_pt = cluster_bootstrap_metric({"s1": [1.0, 1.0], "s2": [0.0, 0.0]}, lambda rs: sum(rs) / len(rs), n_boot=200)
    assert 0.0 <= lo_pt[1] <= lo_pt[0] <= lo_pt[2] <= 1.0


def test_qwen25_real_tokenizer_first_differing_verdict_tokens() -> None:
    import importlib.util

    import pytest

    if importlib.util.find_spec("transformers") is None:
        pytest.skip("transformers extra not installed")

    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct", local_files_only=True)
    except OSError:
        pytest.skip("Qwen/Qwen2.5-3B-Instruct tokenizer not cached locally")

    # Non-clashing FIRST/SECOND labels must resolve to distinct compared token IDs
    first_id, second_id = first_differing_token_ids(tok, "FIRST", "SECOND")
    assert first_id != second_id
    assert tok.encode("FIRST", add_special_tokens=False) == [first_id]
    assert tok.encode("SECOND", add_special_tokens=False) == [second_id]

    # SUPPORTED/UNSUPPORTED share suffix token 'UPPORTED'; first_differing_token_ids must pick distinct prefix tokens
    sup_ids = tok.encode("SUPPORTED", add_special_tokens=False)
    unsup_ids = tok.encode("UNSUPPORTED", add_special_tokens=False)
    assert sup_ids[-1] == unsup_ids[-1]
    sup_id, unsup_id = first_differing_token_ids(tok, "SUPPORTED", "UNSUPPORTED")
    assert sup_id != unsup_id
    assert sup_id == sup_ids[0] and unsup_id == unsup_ids[0]

    # Identical or prefix-overlapping pairs sharing the compared token MUST fail cleanly
    with pytest.raises(ValueError, match="share every prefix token"):
        first_differing_token_ids(tok, "WIN", "WIN")
    with pytest.raises(ValueError, match="share every prefix token"):
        first_differing_token_ids(tok, "UPPORTED", "UPPORTED")


def test_pairwise_verdict_only_parser_ignores_option_letters() -> None:
    assert parse_pairwise_verdict('{"verdict": "FIRST"}') == ("FIRST", 0.50)
    assert parse_pairwise_verdict('{"verdict": "SECOND"}') == ("SECOND", 0.50)
    assert parse_pairwise_verdict('{"verdict": "E"}') == (None, 0.50)
    assert parse_pairwise_verdict('{"winner": "A"}') == (None, 0.50)
    assert parse_pairwise_verdict('The correct option is B.') == (None, 0.50)


def test_run_chat_refuses_silent_prompt_truncation(monkeypatch: Any) -> None:
    import types

    import pytest

    # Simulate CI environment without torch installed so truncation guard MUST trigger before importing torch
    monkeypatch.setitem(sys.modules, "torch", None)

    class _FakeTok:
        def apply_chat_template(self, msgs: list[dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = True) -> str:
            return " ".join(m["content"] for m in msgs)

        def __call__(self, prompt: str, return_tensors: str = "pt", truncation: bool = False) -> dict[str, Any]:
            assert truncation is False
            return {"input_ids": types.SimpleNamespace(shape=(1, 20000))}

    fake_judge: Any = UniformQwenJudge.__new__(UniformQwenJudge)
    fake_judge.model_id = "Qwen/Qwen2.5-3B-Instruct"
    fake_judge.tok = _FakeTok()
    fake_judge.mod = types.SimpleNamespace(config=types.SimpleNamespace(max_position_embeddings=32768))
    fake_judge.input_device = "cpu"

    with pytest.raises(RuntimeError, match="refusing silent truncation"):
        UniformQwenJudge._run_chat(fake_judge, "sys", "very long user prompt", ("FIRST", "SECOND"), max_new_tokens=16)
