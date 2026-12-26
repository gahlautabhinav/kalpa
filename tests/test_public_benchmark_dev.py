from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.public_benchmark import (  # noqa: E402
    JudgeBenchItem,
    RAGTruthItem,
    balanced_accuracy,
    chunk_tokens_with_tokenizer,
    cluster_bootstrap_metric,
    dual_rate_random_ragtruth_control,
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
