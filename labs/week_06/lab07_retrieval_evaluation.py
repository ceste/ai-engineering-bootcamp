import json
from pathlib import Path
from statistics import mean

from labs.week_06.retrieval_benchmark import (
    DOCUMENTS,
    QUERIES
)

from labs.week_06.retrieval_metrics import (
    evaluate_ranking
)

from labs.week_06.lab02_dense_retrieval import (
    build_index,
    search
)

from labs.week_06.lab04_sparse_retrieval import BM25

from labs.week_06.lab05_hybrid_retrieval import (
    reciprocal_rank_fusion
)

from labs.week_06.lab06_reranking import Reranker


K_VALUES = [1, 3, 5]
CANDIDATE_K = 8

REPORT_PATH = (
    Path(__file__).resolve().parent
    / "reports"
    / "lab07_retrieval_evaluation.json"
)


def main():

    dense_index = build_index(DOCUMENTS)
    sparse_engine = BM25(DOCUMENTS)
    reranker = Reranker()

    report = []

    for item in QUERIES:

        query = item["text"]
        qrels = item["qrels"]

        dense = search(
            query,
            DOCUMENTS,
            dense_index,
            top_k=CANDIDATE_K
        )

        sparse = sparse_engine.search(
            query,
            top_k=CANDIDATE_K
        )

        hybrid = reciprocal_rank_fusion(
            dense, sparse
        )[:CANDIDATE_K]

        reranked = reranker.rerank(
            query, hybrid
        )

        rankings = {
            "dense": dense,
            "sparse": sparse,
            "hybrid": hybrid,
            "reranked": reranked
        }

        query_report = {
            "query_id": item["id"],
            "query": query,
            "qrels": qrels,
            "methods": {}
        }

        print(f"\n=== {item['id']}: {query} ===")

        for method, results in rankings.items():

            ranked_ids = [
                result["id"]
                for result in results
            ]

            metrics = {
                str(k): evaluate_ranking(
                    ranked_ids, qrels, k
                )
                for k in K_VALUES
            }

            query_report["methods"][method] = {
                "results": results,
                "metrics": metrics
            }

            print(method, ranked_ids[:5])

        report.append(query_report)

    methods = [
        "dense", "sparse", "hybrid", "reranked"
    ]

    print("\n=== AGGREGATE RESULTS ===")

    for k in K_VALUES:

        print(f"\n--- K = {k} ---")

        for method in methods:

            scores = [
                row["methods"][method]["metrics"][str(k)]
                for row in report
            ]

            averages = {
                metric: mean(
                    score[metric] for score in scores
                )
                for metric in scores[0]
            }

            print(
                f"{method:10s} | "
                f"P={averages['precision']:.4f} | "
                f"R={averages['recall']:.4f} | "
                f"MRR={averages['mrr']:.4f} | "
                f"NDCG={averages['ndcg']:.4f}"
            )

    REPORT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    REPORT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\nReport saved:", REPORT_PATH)


if __name__ == "__main__":
    main()