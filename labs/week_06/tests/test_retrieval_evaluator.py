import pytest

from labs.week_06.retrieval_evaluator import (
    score_ranking,
    evaluate_dataset,
    analyze_failure
)


def test_perfect_ranking():

    scores = score_ranking(
        ["D01", "D02"],
        {"D01": 2, "D02": 1},
        k=2
    )

    assert all(
        score == pytest.approx(1.0)
        for score in scores.values()
    )


def test_average_precision():

    scores = score_ranking(
        ["D03", "D01", "D02"],
        {"D01": 2, "D02": 1},
        k=3
    )

    assert scores["map"] == pytest.approx(
        (1 / 2 + 2 / 3) / 2
    )

    assert scores["mrr"] == pytest.approx(0.5)
    assert scores["recall"] == pytest.approx(1.0)
    assert scores["hit_rate"] == 1.0


def test_no_hit():

    scores = score_ranking(
        ["D03"],
        {"D01": 2},
        k=1
    )

    assert all(
        score == 0
        for score in scores.values()
    )


def test_duplicate_results():

    with pytest.raises(ValueError):

        score_ranking(
            ["D01", "D01"],
            {"D01": 2},
            k=2
        )


def test_aggregate_metrics():

    rows = [
        {
            "qrels": {"D01": 2},
            "methods": {"dense": ["D01"]}
        },
        {
            "qrels": {"D02": 2},
            "methods": {"dense": ["D03"]}
        }
    ]

    summary = evaluate_dataset(
        rows, k_values=[1]
    )

    assert summary["dense"]["1"]["map"] == 0.5
    assert summary["dense"]["1"]["hit_rate"] == 0.5


def test_failure_analysis():

    result = analyze_failure(
        qrels={
            "D01": 2,
            "D02": 2,
            "D03": 2,
            "D04": 2
        },
        union_ids=["D01", "D02", "D03"],
        candidate_ids=["D01", "D02"],
        final_ids=["D01"]
    )

    assert result == {
        "candidate_generation_failure": ["D04"],
        "fusion_failure": ["D03"],
        "final_ranking_failure": ["D02"]
    }