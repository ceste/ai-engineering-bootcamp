import math


def dcg(grades):
    return sum(
        (2 ** grade - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(grades, start=1)
    )


def evaluate_ranking(ranked_ids, qrels, k):

    retrieved = ranked_ids[:k]

    grades = [
        qrels.get(doc_id, 0)
        for doc_id in retrieved
    ]

    relevant_count = sum(
        grade > 0 for grade in grades
    )

    total_relevant = sum(
        grade > 0 for grade in qrels.values()
    )

    precision = relevant_count / k

    recall = (
        relevant_count / total_relevant
        if total_relevant else 0.0
    )

    reciprocal_rank = next(
        (
            1 / rank
            for rank, grade in enumerate(grades, 1)
            if grade > 0
        ),
        0.0
    )

    ideal_grades = sorted(
        qrels.values(), reverse=True
    )[:k]

    ideal_dcg = dcg(ideal_grades)

    ndcg = (
        dcg(grades) / ideal_dcg
        if ideal_dcg else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "mrr": reciprocal_rank,
        "ndcg": ndcg
    }