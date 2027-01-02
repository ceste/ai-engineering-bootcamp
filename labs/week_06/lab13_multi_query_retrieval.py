import json
from pathlib import Path
from statistics import mean

from labs.week_06.retrieval_metrics import (
    evaluate_ranking
)

from labs.week_06.lab06_reranking import Reranker


REPORTS = Path(__file__).resolve().parent / "reports"

INPUT_PATH = REPORTS / "lab12_query_transformation.json"

OUTPUT_PATH = REPORTS / "lab13_multi_query_retrieval.json"

CANDIDATE_K = 8
FINAL_K = 3


def normalize_query(query):

    return " ".join(
        query.casefold().split()
    ).rstrip("?.!")


def deduplicate_variants(variants):

    unique = {}

    seen = set()

    for name, variant in variants.items():

        normalized = normalize_query(
            variant["query"]
        )

        if normalized in seen:
            continue

        seen.add(normalized)
        unique[name] = variant

    return unique


def multi_query_fusion(variants, k=60):

    fused = {}

    for name, variant in variants.items():

        for rank, result in enumerate(
            variant["results"],
            start=1
        ):

            doc_id = result["id"]

            if doc_id not in fused:

                fused[doc_id] = {
                    "id": doc_id,
                    "text": result["text"],
                    "rrf_score": 0.0,
                    "source_ranks": {}
                }

            fused[doc_id]["rrf_score"] += (
                1 / (k + rank)
            )

            fused[doc_id]["source_ranks"][name] = rank

    return sorted(
        fused.values(),
        key=lambda item: (
            -item["rrf_score"],
            item["id"]
        )
    )


def main():

    previous_report = json.loads(
        INPUT_PATH.read_text(encoding="utf-8")
    )

    reranker = Reranker()

    report = []

    for item in previous_report:

        variants = item["variants"]
        qrels = item["qrels"]

        original_query = variants["original"]["query"]

        original_candidates = (
            variants["original"]["results"][:CANDIDATE_K]
        )

        unique_variants = deduplicate_variants(variants)

        combined = multi_query_fusion(
            unique_variants
        )

        multi_candidates = combined[:CANDIDATE_K]

        original_reranked = reranker.rerank(
            original_query,
            original_candidates
        )

        multi_reranked = reranker.rerank(
            original_query,
            multi_candidates
        )

        methods = {
            "original_hybrid": original_candidates,
            "multi_query": multi_candidates,
            "original_reranked": original_reranked,
            "multi_reranked": multi_reranked
        }

        relevant_ids = {
            doc_id
            for doc_id, grade in qrels.items()
            if grade > 0
        }

        union_ids = {
            doc["id"] for doc in combined
        }

        union_recall = (
            len(union_ids & relevant_ids)
            / len(relevant_ids)
        )

        record = {
            "query_id": item["query_id"],
            "query": original_query,
            "qrels": qrels,
            "unique_variants": list(unique_variants),
            "candidate_pool_size": len(combined),
            "union_recall": union_recall,
            "methods": {}
        }

        print(f"\n=== {item['query_id']} ===")
        print(original_query)
        print("Unique variants:", list(unique_variants))
        print("Candidate union:", len(combined))
        print(f"Union recall: {union_recall:.4f}")

        for method, results in methods.items():

            ranked_ids = [
                result["id"]
                for result in results
            ]

            metrics = {
                str(k): evaluate_ranking(
                    ranked_ids, qrels, k
                )
                for k in [FINAL_K, CANDIDATE_K]
            }

            record["methods"][method] = {
                "results": results,
                "metrics": metrics
            }

            print(
                f"{method:20s} | "
                f"Recall@3={metrics['3']['recall']:.4f} | "
                f"Recall@8={metrics['8']['recall']:.4f}"
            )

        report.append(record)

    print("\n=== AGGREGATE RESULTS ===")

    for method in [
        "original_hybrid",
        "multi_query",
        "original_reranked",
        "multi_reranked"
    ]:

        print(f"\n--- {method.upper()} ---")

        for k in [FINAL_K, CANDIDATE_K]:

            scores = [
                row["methods"][method]["metrics"][str(k)]
                for row in report
            ]

            print(
                f"K={k} | "
                f"P={mean(s['precision'] for s in scores):.4f} | "
                f"R={mean(s['recall'] for s in scores):.4f} | "
                f"NDCG={mean(s['ndcg'] for s in scores):.4f}"
            )

    print(
        "\nMean full-union recall:",
        mean(row["union_recall"] for row in report)
    )

    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("Report saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()