
import pytest

from labs.week_05.lab02_retrieval_metrics import (
    evaluate,
    evaluate_benchmark,
)


def test_perfect_ranking():
    result = evaluate(
        ["A", "B", "C"],
        {"A", "B", "C"},
        k=3
    )

    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["reciprocal_rank"] == 1.0
    assert result["ndcg"] == pytest.approx(1.0)
    assert result["hit_rate"] == 1.0


def test_no_relevant_documents_retrieved():
    result = evaluate(
        ["X", "Y", "Z"],
        {"A", "B", "C"},
        k=3
    )

    assert all(v == 0.0 for v in result.values())


def test_ranking_order():
    relevant = {"A", "B", "C"}

    good = evaluate(
        ["A", "X", "B", "Y", "C"],
        relevant,
        k=3
    )

    bad = evaluate(
        ["X", "A", "B", "Y", "C"],
        relevant,
        k=3
    )

    assert good["precision"] == bad["precision"]
    assert good["recall"] == bad["recall"]

    assert good["ndcg"] > bad["ndcg"]
    assert good["reciprocal_rank"] == 1.0
    assert bad["reciprocal_rank"] == 0.5


def test_recall_not_equal_to_ndcg():
    result = evaluate(
        ["X", "A", "B"],
        {"A", "B"},
        k=3
    )

    assert result["recall"] == 1.0
    assert result["ndcg"] < 1.0


def test_invalid_k():
    with pytest.raises(ValueError):
        evaluate(["A"], {"A"}, k=0)


def test_empty_ground_truth():
    with pytest.raises(ValueError):
        evaluate(["A"], set(), k=1)


def test_duplicate_documents():
    with pytest.raises(ValueError):
        evaluate(["A", "A"], {"A"}, k=2)


def test_benchmark_mrr():
    cases = [
        {
            "ranked_ids": ["A", "X"],
            "relevant_ids": {"A"}
        },
        {
            "ranked_ids": ["X", "A"],
            "relevant_ids": {"A"}
        }
    ]

    result = evaluate_benchmark(cases, k=2)

    assert result["num_queries"] == 2
    assert result["mrr"] == pytest.approx(0.75)


def test_empty_benchmark():
    with pytest.raises(ValueError):
        evaluate_benchmark([], k=3)
