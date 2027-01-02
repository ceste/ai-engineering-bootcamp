from statistics import mean

from labs.week_06.retrieval_metrics import (
    evaluate_ranking
)


def score_ranking(ranked_ids, qrels, k):

    if k < 1:
        raise ValueError("K must be positive")

    if len(ranked_ids) != len(set(ranked_ids)):
        raise ValueError("Duplicate ranked document IDs")

    relevant_ids = {
        doc_id
        for doc_id, grade in qrels.items()
        if grade > 0
    }

    if not relevant_ids:
        raise ValueError(
            "Answerable-query metrics require relevant documents"
        )

    metrics = evaluate_ranking(
        ranked_ids, qrels, k
    )

    hits = 0
    precision_sum = 0.0

    for rank, doc_id in enumerate(
        ranked_ids[:k], start=1
    ):

        if doc_id in relevant_ids:
            hits += 1
            precision_sum += hits / rank

    metrics["hit_rate"] = float(hits > 0)

    metrics["map"] = (
        precision_sum
        / min(len(relevant_ids), k)
    )

    return metrics


def evaluate_dataset(rows, k_values):

    summary = {}

    methods = list(rows[0]["methods"])

    for method in methods:

        summary[method] = {}

        for k in k_values:

            scores = [
                score_ranking(
                    row["methods"][method],
                    row["qrels"],
                    k
                )
                for row in rows
            ]

            summary[method][str(k)] = {
                metric: mean(
                    score[metric] for score in scores
                )
                for metric in scores[0]
            }

    return summary


def analyze_failure(
    qrels,
    union_ids,
    candidate_ids,
    final_ids
):

    relevant = {
        doc_id
        for doc_id, grade in qrels.items()
        if grade > 0
    }

    union = set(union_ids)
    candidates = set(candidate_ids)
    final = set(final_ids)

    if not final <= candidates <= union:
        raise ValueError("Invalid retrieval stages")

    return {
        "candidate_generation_failure": sorted(
            relevant - union
        ),
        "fusion_failure": sorted(
            (relevant & union) - candidates
        ),
        "final_ranking_failure": sorted(
            (relevant & candidates) - final
        )
    }