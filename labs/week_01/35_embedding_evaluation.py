"""Lab 35: Compare lexical and embedding evaluation metrics."""

import json
import runpy
import time

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd


# ============================================================
# 1. Load existing lab components
# ============================================================


LAB_DIRECTORY = Path(__file__).resolve().parent


rouge_lab = runpy.run_path(
    str(LAB_DIRECTORY / "33_rouge_evaluation.py")
)

embedding_lab = runpy.run_path(
    str(LAB_DIRECTORY / "34_embedding_diagnostics.py")
)


REFERENCE = rouge_lab["REFERENCE"]
CASES = rouge_lab["CASES"]

rouge_n = rouge_lab["rouge_n"]
rouge_l = rouge_lab["rouge_l"]

embed = embedding_lab["embed"]
similarity_scores = embedding_lab["similarity_scores"]
preprocess = embedding_lab["preprocess"]
get_environment = embedding_lab["get_environment"]


OUTPUT_DIRECTORY = (
    LAB_DIRECTORY.parents[1]
    / "outputs"
    / "evaluations"
)


METRICS = [
    "rouge_1",
    "rouge_2",
    "rouge_l",
    "embedding_raw",
    "embedding_lowercase",
]


THRESHOLDS = [
    0.30,
    0.50,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
    1.00,
]


# ============================================================
# 2. Calculate embedding similarities
# ============================================================


def evaluate_embeddings(
    lowercase: bool,
) -> np.ndarray:

    texts = [
        REFERENCE,
        *[case.response for case in CASES],
    ]

    prepared = [
        preprocess(
            text,
            lowercase=lowercase,
            prefix="",
        )
        for text in texts
    ]

    vectors = embed(prepared)

    scores = similarity_scores(vectors)

    scores = np.clip(scores, -1.0, 1.0)

    # Remove insignificant floating-point differences
    # when comparing an identical reference.

    scores[np.isclose(
        scores,
        1.0,
        atol=1e-12,
        rtol=0,
    )] = 1.0

    return scores[1:]


# ============================================================
# 3. Evaluate all five metrics
# ============================================================


def evaluate_cases() -> pd.DataFrame:

    raw_scores = evaluate_embeddings(
        lowercase=False,
    )

    lowercase_scores = evaluate_embeddings(
        lowercase=True,
    )

    records = []

    for index, case in enumerate(CASES):

        records.append(
            {
                "id": case.case_id,

                "variation": case.variation,

                "response": case.response,

                "correct": case.expected_correct,

                "rouge_1": rouge_n(
                    REFERENCE,
                    case.response,
                    1,
                ).f1,

                "rouge_2": rouge_n(
                    REFERENCE,
                    case.response,
                    2,
                ).f1,

                "rouge_l": rouge_l(
                    REFERENCE,
                    case.response,
                ).f1,

                "embedding_raw": float(
                    raw_scores[index]
                ),

                "embedding_lowercase": float(
                    lowercase_scores[index]
                ),
            }
        )

    return pd.DataFrame(records)


# ============================================================
# 4. Calculate pairwise ranking performance
# ============================================================


def calculate_auc(
    labels: np.ndarray,
    scores: np.ndarray,
) -> dict:

    positive = scores[labels]
    negative = scores[~labels]

    wins = 0
    losses = 0
    ties = 0

    for correct_score in positive:

        for incorrect_score in negative:

            if correct_score > incorrect_score:
                wins += 1

            elif correct_score < incorrect_score:
                losses += 1

            else:
                ties += 1

    total = wins + losses + ties

    if total == 0:
        raise ValueError(
            "AUC requires both positive and negative cases."
        )

    auc = (wins + 0.5 * ties) / total

    return {
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "total_pairs": total,
        "auc": auc,
    }


# ============================================================
# 5. Compare score distributions
# ============================================================


def evaluate_ranking(
    dataset: pd.DataFrame,
) -> pd.DataFrame:

    records = []

    labels = dataset["correct"].to_numpy(
        dtype=bool
    )

    for metric in METRICS:

        scores = dataset[metric].to_numpy(
            dtype=float
        )

        positive = scores[labels]
        negative = scores[~labels]

        ranking = calculate_auc(
            labels,
            scores,
        )

        records.append(
            {
                "metric": metric,
                "correct_mean": positive.mean(),
                "incorrect_mean": negative.mean(),
                "mean_gap": (
                    positive.mean() - negative.mean()
                ),
                "min_correct": positive.min(),
                "max_incorrect": negative.max(),
                "separation": (
                    positive.min() - negative.max()
                ),
                **ranking,
            }
        )

    return pd.DataFrame(records)


# ============================================================
# 6. Threshold-based evaluation
# ============================================================


def evaluate_thresholds(
    dataset: pd.DataFrame,
) -> pd.DataFrame:

    records = []

    actual = dataset["correct"].to_numpy(
        dtype=bool
    )

    for metric in METRICS:

        scores = dataset[metric].to_numpy()

        for threshold in THRESHOLDS:

            accepted = scores >= threshold

            true_accept = int(
                np.sum(accepted & actual)
            )

            true_reject = int(
                np.sum(~accepted & ~actual)
            )

            false_accept = int(
                np.sum(accepted & ~actual)
            )

            false_reject = int(
                np.sum(~accepted & actual)
            )

            agreement = (
                true_accept + true_reject
            ) / len(dataset)

            records.append(
                {
                    "metric": metric,
                    "threshold": threshold,
                    "agreement": agreement,
                    "true_accept": true_accept,
                    "true_reject": true_reject,
                    "false_accept": false_accept,
                    "false_reject": false_reject,
                }
            )

    return pd.DataFrame(records)


# ============================================================
# 7. Investigate preprocessing impact
# ============================================================


def evaluate_preprocessing(
    dataset: pd.DataFrame,
) -> pd.DataFrame:

    comparison = dataset[
        [
            "id",
            "variation",
            "correct",
            "embedding_raw",
            "embedding_lowercase",
        ]
    ].copy()

    comparison["change"] = (
        comparison["embedding_lowercase"]
        - comparison["embedding_raw"]
    )

    comparison["preferred_direction"] = np.where(
        comparison["correct"],
        "higher",
        "lower",
    )

    return comparison


# ============================================================
# 8. Save evaluation report
# ============================================================


def save_report(report: dict) -> Path:

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = (
        OUTPUT_DIRECTORY
        / f"embedding_evaluation_{report['experiment_id']}.json"
    )

    path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return path


# ============================================================
# 9. Main experiment
# ============================================================


def main() -> None:

    start = time.perf_counter()

    experiment_id = str(uuid4())

    environment = get_environment()

    print("=== 1. EXPERIMENT INFORMATION ===")

    print("Experiment ID:", experiment_id)
    print("Model:", environment["model"])
    print("Ollama:", environment["ollama_version"])
    print("Reference:", REFERENCE)
    print("Evaluation cases:", len(CASES))


    dataset = evaluate_cases()

    print("\n=== 2. METRIC COMPARISON ===\n")

    print(
        dataset.drop(
            columns=["response"]
        ).to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )


    ranking = evaluate_ranking(dataset)

    print("\n=== 3. SCORE DISTRIBUTIONS ===\n")

    print(
        ranking[
            [
                "metric",
                "correct_mean",
                "incorrect_mean",
                "mean_gap",
                "min_correct",
                "max_incorrect",
                "separation",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )


    print("\n=== 4. PAIRWISE RANKING ===\n")

    print(
        ranking[
            [
                "metric",
                "wins",
                "losses",
                "ties",
                "total_pairs",
                "auc",
            ]
        ].sort_values(
            "auc",
            ascending=False,
        ).to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )


    thresholds = evaluate_thresholds(dataset)

    print("\n=== 5. THRESHOLD AGREEMENT ===\n")

    agreement_table = thresholds.pivot(
        index="threshold",
        columns="metric",
        values="agreement",
    )

    print(
        agreement_table.to_string(
            float_format=lambda x: f"{x:.1%}"
        )
    )


    print("\n=== 6. BEST TESTED THRESHOLDS ===\n")

    best = (
        thresholds
        .sort_values(
            [
                "agreement",
                "false_accept",
                "threshold",
            ],
            ascending=[False, True, True],
        )
        .drop_duplicates("metric")
    )

    print(
        best[
            [
                "metric",
                "threshold",
                "agreement",
                "false_accept",
                "false_reject",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}",
        )
    )


    preprocessing = evaluate_preprocessing(dataset)

    print("\n=== 7. PREPROCESSING IMPACT ===\n")

    print(
        preprocessing.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )


    print("\n=== 8. PERFECT SEPARATION CHECK ===\n")

    for _, row in ranking.iterrows():

        possible = row["separation"] > 0

        print(
            f"{row['metric']:<25}"
            f"Perfect threshold possible: {possible}"
        )


    print("\n=== 9. BASELINE ===")

    always_accept = dataset["correct"].mean()

    always_reject = (
        ~dataset["correct"]
    ).mean()

    print(f"Always accept: {always_accept:.2%}")
    print(f"Always reject: {always_reject:.2%}")


    duration = time.perf_counter() - start

    report = {
        "experiment_id": experiment_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "environment": environment,
        "reference": REFERENCE,
        "cases": dataset.to_dict(orient="records"),
        "ranking": ranking.to_dict(orient="records"),
        "thresholds": thresholds.to_dict(orient="records"),
        "preprocessing": preprocessing.to_dict(
            orient="records"
        ),
        "duration_seconds": duration,
    }

    path = save_report(report)

    print("\n=== EXPERIMENT COMPLETE ===")

    print(f"Duration: {duration:.3f}s")
    print("Report saved to:", path)


if __name__ == "__main__":
    main()