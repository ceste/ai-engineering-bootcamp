import json
from pathlib import Path
from statistics import mean


REPORT_PATH = (
    Path(__file__).resolve().parent
    / "reports"
    / "lab07_retrieval_evaluation.json"
)

THRESHOLDS = [
    0.0, 0.001, 0.005, 0.01,
    0.02, 0.05, 0.10, 0.15,
    0.20, 0.30, 0.50, 0.70, 0.90
]

MAX_K_VALUES = [3, 5, 8]

RECALL_TARGET = 0.95


def evaluate_threshold(report, threshold, max_k):

    total_selected = 0
    total_relevant_selected = 0

    query_recalls = []
    empty_queries = 0

    for item in report:

        qrels = item["qrels"]

        relevant_ids = {
            doc_id
            for doc_id, grade in qrels.items()
            if grade > 0
        }

        candidates = (
            item["methods"]["reranked"]["results"]
        )

        selected = [
            doc for doc in candidates
            if doc["reranker_score"] >= threshold
        ][:max_k]

        selected_ids = {
            doc["id"] for doc in selected
        }

        true_positives = len(
            selected_ids & relevant_ids
        )

        total_selected += len(selected_ids)

        total_relevant_selected += true_positives

        if not selected:
            empty_queries += 1

        if relevant_ids:
            query_recalls.append(
                true_positives / len(relevant_ids)
            )

    precision = (
        total_relevant_selected / total_selected
        if total_selected else 0.0
    )

    recall = (
        mean(query_recalls)
        if query_recalls else 0.0
    )

    return {
        "threshold": threshold,
        "max_k": max_k,
        "precision": precision,
        "recall": recall,
        "avg_chunks": total_selected / len(report),
        "empty_queries": empty_queries
    }


def main():

    report = json.loads(
        REPORT_PATH.read_text(encoding="utf-8")
    )

    results = []

    print("=== THRESHOLD OPTIMIZATION ===")

    for max_k in MAX_K_VALUES:

        print(f"\n--- Maximum K = {max_k} ---")

        for threshold in THRESHOLDS:

            result = evaluate_threshold(
                report,
                threshold,
                max_k
            )

            results.append(result)

            print(
                f"T={threshold:.3f} | "
                f"P={result['precision']:.4f} | "
                f"R={result['recall']:.4f} | "
                f"Chunks={result['avg_chunks']:.2f} | "
                f"Empty={result['empty_queries']}"
            )

    feasible = [
        result for result in results
        if result["recall"] >= RECALL_TARGET
    ]

    print("\n=== OPTIMAL CONFIGURATION ===")

    if feasible:

        best = max(
            feasible,
            key=lambda x: (
                x["precision"],
                -x["avg_chunks"],
                x["recall"]
            )
        )

        print("Recall target achieved.")
        print(json.dumps(best, indent=2))

    else:

        best = max(
            results,
            key=lambda x: (
                x["recall"],
                x["precision"],
                -x["avg_chunks"]
            )
        )

        print("Recall target NOT achieved.")
        print("Best available configuration:")
        print(json.dumps(best, indent=2))

    print("\n=== CANDIDATE RECALL CEILING ===")

    ceiling = evaluate_threshold(
        report,
        threshold=0.0,
        max_k=8
    )

    print(
        f"Maximum available recall: "
        f"{ceiling['recall']:.4f}"
    )


if __name__ == "__main__":
    main()