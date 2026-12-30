
import math


def precision_at_k(ranked_ids, relevant_ids, k):
    retrieved = ranked_ids[:k]

    hits = sum(
        doc_id in relevant_ids
        for doc_id in retrieved
    )

    return hits / k


def recall_at_k(ranked_ids, relevant_ids, k):
    retrieved = ranked_ids[:k]

    hits = sum(
        doc_id in relevant_ids
        for doc_id in retrieved
    )

    return hits / len(relevant_ids)


def reciprocal_rank_at_k(ranked_ids, relevant_ids, k):
    for rank, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in relevant_ids:
            return 1 / rank

    return 0.0


def hit_rate_at_k(ranked_ids, relevant_ids, k):
    return float(
        any(doc_id in relevant_ids
            for doc_id in ranked_ids[:k])
    )


def ndcg_at_k(ranked_ids, relevant_ids, k):
    dcg = 0.0

    for rank, doc_id in enumerate(ranked_ids[:k], start=1):
        relevance = int(doc_id in relevant_ids)

        dcg += relevance / math.log2(rank + 1)

    ideal_hits = min(len(relevant_ids), k)

    idcg = sum(
        1 / math.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )

    return dcg / idcg if idcg else 0.0


def evaluate(ranked_ids, relevant_ids, k):
    if k <= 0:
        raise ValueError("k must be positive")

    if not relevant_ids:
        raise ValueError("Ground truth must not be empty")

    if len(ranked_ids) != len(set(ranked_ids)):
        raise ValueError("Duplicate document IDs")

    return {
        "precision": precision_at_k(
            ranked_ids, relevant_ids, k
        ),
        "recall": recall_at_k(
            ranked_ids, relevant_ids, k
        ),
        "reciprocal_rank": reciprocal_rank_at_k(
            ranked_ids, relevant_ids, k
        ),
        "ndcg": ndcg_at_k(
            ranked_ids, relevant_ids, k
        ),
        "hit_rate": hit_rate_at_k(
            ranked_ids, relevant_ids, k
        ),
    }

def evaluate_benchmark(cases, k):
    if not cases:
        raise ValueError("Benchmark must not be empty")

    results = [
        evaluate(
            case["ranked_ids"],
            case["relevant_ids"],
            k
        )
        for case in cases
    ]

    return {
        "num_queries": len(results),
        "precision": sum(
            r["precision"] for r in results
        ) / len(results),
        "recall": sum(
            r["recall"] for r in results
        ) / len(results),
        "mrr": sum(
            r["reciprocal_rank"] for r in results
        ) / len(results),
        "ndcg": sum(
            r["ndcg"] for r in results
        ) / len(results),
        "hit_rate": sum(
            r["hit_rate"] for r in results
        ) / len(results),
    }

def main():
    relevant_ids = {"D01", "D02", "D05"}

    rankings = {
        "Q01_English": [
            "D01", "D03", "D02", "D04", "D05"
        ],
        "Q02_Indonesian": [
            "D05", "D04", "D01", "D03", "D02"
        ],
        "Synthetic_Bad_Ranking": [
            "D03", "D01", "D02", "D04", "D05"
        ],
    }

    for query_id, ranked_ids in rankings.items():
        print(f"\n=== {query_id} ===")

        for k in [1, 3, 5]:
            results = evaluate(
                ranked_ids,
                relevant_ids,
                k
            )

            print(f"\nk = {k}")

            for metric, score in results.items():
                print(f"{metric:20s}: {score:.4f}")


    benchmark = [
        {
            "query_id": query_id,
            "ranked_ids": rankings[query_id],
            "relevant_ids": relevant_ids
        }
        for query_id in [
            "Q01_English",
            "Q02_Indonesian"
        ]
    ]

    print("\n=== BENCHMARK SUMMARY ===")

    for k in [1, 3, 5]:
        results = evaluate_benchmark(benchmark, k)

        print(f"\nk = {k}")

        for metric, score in results.items():
            print(f"{metric:20s}: {score:.4f}")

if __name__ == "__main__":
    main()
