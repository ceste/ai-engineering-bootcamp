import json
import time
from pathlib import Path
from statistics import mean

import numpy as np

from labs.week_06.retrieval_benchmark import (
    DOCUMENTS,
    QUERIES
)

from labs.week_06.retrieval_validation import (
    CALIBRATION_UNANSWERABLE,
    HOLDOUT_QUERIES
)

from labs.week_06.retrieval_evaluator import (
    score_ranking
)

from labs.week_06.lab02_dense_retrieval import build_index
from labs.week_06.lab04_sparse_retrieval import BM25
from labs.week_06.lab05_hybrid_retrieval import hybrid_search
from labs.week_06.lab06_reranking import Reranker

from labs.week_06.lab12_query_transformation import (
    transform_query
)

from labs.week_06.lab13_multi_query_retrieval import (
    deduplicate_variants,
    multi_query_fusion
)


REPORTS = Path(__file__).resolve().parent / "reports"

CANDIDATE_K = 8
FINAL_K = 3


def run_pipeline(
    query,
    documents,
    dense_index,
    sparse_engine,
    reranker,
    multi_query=False
):

    start = time.perf_counter()

    variants = {
        "original": {"query": query}
    }

    if multi_query:

        transformed = transform_query(query)

        variants["rewritten"] = {
            "query": transformed.rewritten_query
        }

        variants["expanded"] = {
            "query": (
                query + " "
                + " ".join(transformed.expansion_terms)
            )
        }

        variants = deduplicate_variants(variants)

    transformation_time = time.perf_counter() - start

    for variant in variants.values():

        variant["results"] = hybrid_search(
            variant["query"],
            documents,
            dense_index,
            sparse_engine,
            candidate_k=CANDIDATE_K,
            top_k=CANDIDATE_K
        )

    if multi_query:

        candidates = multi_query_fusion(
            variants
        )[:CANDIDATE_K]

    else:

        candidates = variants["original"]["results"]

    retrieval_time = (
        time.perf_counter()
        - start
        - transformation_time
    )

    reranked = reranker.rerank(query, candidates)

    total_latency = time.perf_counter() - start

    return {
        "results": reranked,
        "variants": variants,
        "latency": {
            "transformation": transformation_time,
            "retrieval": retrieval_time,
            "reranking": (
                total_latency
                - transformation_time
                - retrieval_time
            ),
            "total": total_latency
        }
    }


def main():

    dense_index = build_index(DOCUMENTS)
    sparse_engine = BM25(DOCUMENTS)
    reranker = Reranker()

    # Warm both pipelines before measuring.
    print("Warming up models...")

    for multi in [False, True]:

        run_pipeline(
            QUERIES[0]["text"],
            DOCUMENTS,
            dense_index,
            sparse_engine,
            reranker,
            multi_query=multi
        )

    report = []

    datasets = {
        "calibration": CALIBRATION_UNANSWERABLE,
        "holdout": HOLDOUT_QUERIES
    }

    for split, queries in datasets.items():

        print(f"\n=== {split.upper()} ===")

        for idx, item in enumerate(queries):

            query = item["text"]
            qrels = item["qrels"]

            record = {
                "query_id": item["id"],
                "query": query,
                "qrels": qrels,
                "split": split,
                "methods": {}
            }

            methods = [
                ("baseline", False),
                ("multi_query", True)
            ]

            # Alternate execution order.
            if idx % 2:
                methods.reverse()

            print(f"\n{item['id']}: {query}")

            for method, multi in methods:

                result = run_pipeline(
                    query,
                    DOCUMENTS,
                    dense_index,
                    sparse_engine,
                    reranker,
                    multi_query=multi
                )

                ids = [
                    doc["id"]
                    for doc in result["results"]
                ]

                result["metrics"] = (
                    score_ranking(ids, qrels, FINAL_K)
                    if qrels else None
                )

                record["methods"][method] = result

                print(
                    f"{method:12s} | "
                    f"Top-3: {ids[:FINAL_K]} | "
                    f"Latency: "
                    f"{result['latency']['total']:.3f}s"
                )

            report.append(record)

    print("\n=== HELD-OUT RESULTS ===")

    holdout = [
        row for row in report
        if row["split"] == "holdout"
    ]

    for method in ["baseline", "multi_query"]:

        answerable = [
            row["methods"][method]["metrics"]
            for row in holdout
            if row["qrels"]
        ]

        latencies = [
            row["methods"][method]["latency"]["total"]
            for row in holdout
        ]

        print(f"\n--- {method.upper()} ---")

        for metric in answerable[0]:

            print(
                f"{metric}: "
                f"{mean(m[metric] for m in answerable):.4f}"
            )

        print(f"P50 latency: {np.median(latencies):.3f}s")

        print(
            f"P95 latency: "
            f"{np.percentile(latencies, 95):.3f}s"
        )

    output = REPORTS / "lab15a_holdout_validation.json"

    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\nReport saved:", output)


if __name__ == "__main__":
    main()