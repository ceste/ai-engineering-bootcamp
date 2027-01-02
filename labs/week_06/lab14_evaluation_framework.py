import json
from pathlib import Path

from labs.week_06.retrieval_evaluator import (
    score_ranking,
    evaluate_dataset,
    analyze_failure
)


REPORTS = Path(__file__).resolve().parent / "reports"


def load_report(filename):

    return json.loads(
        (REPORTS / filename).read_text(
            encoding="utf-8"
        )
    )


def get_ids(results):

    return [doc["id"] for doc in results]


def main():

    lab07 = load_report(
        "lab07_retrieval_evaluation.json"
    )

    lab12 = load_report(
        "lab12_query_transformation.json"
    )

    lab13 = load_report(
        "lab13_multi_query_retrieval.json"
    )

    transformations = {
        row["query_id"]: row
        for row in lab12
    }

    multi_query = {
        row["query_id"]: row
        for row in lab13
    }

    rows = []
    failures = []

    for item in lab07:

        query_id = item["query_id"]
        qrels = item["qrels"]

        transformed = transformations[query_id]
        multi = multi_query[query_id]

        assert qrels == transformed["qrels"]
        assert qrels == multi["qrels"]

        methods = {
            name: get_ids(data["results"])
            for name, data in item["methods"].items()
        }

        for name in ["multi_query", "multi_reranked"]:

            methods[name] = get_ids(
                multi["methods"][name]["results"]
            )

        rows.append({
            "query_id": query_id,
            "query": item["query"],
            "qrels": qrels,
            "methods": methods
        })

        union_ids = set()

        for variant in multi["unique_variants"]:

            results = (
                transformed["variants"][variant]["results"]
            )

            union_ids.update(get_ids(results))

        failure = analyze_failure(
            qrels=qrels,
            union_ids=union_ids,
            candidate_ids=methods["multi_query"],
            final_ids=methods["multi_reranked"][:3]
        )

        failures.append({
            "query_id": query_id,
            **failure
        })

    summary = evaluate_dataset(
        rows,
        k_values=[1, 3, 5, 8]
    )

    print("=== RETRIEVAL EVALUATION ===")

    for k in ["1", "3", "5", "8"]:

        print(f"\n--- K = {k} ---")

        for method, results in summary.items():

            m = results[k]

            print(
                f"{method:16s} | "
                f"P={m['precision']:.4f} | "
                f"R={m['recall']:.4f} | "
                f"Hit={m['hit_rate']:.4f} | "
                f"MRR={m['mrr']:.4f} | "
                f"MAP={m['map']:.4f} | "
                f"NDCG={m['ndcg']:.4f}"
            )

    print("\n=== FAILURE ANALYSIS ===")

    for failure in failures:

        if any(
            value
            for key, value in failure.items()
            if key != "query_id"
        ):
            print(json.dumps(failure, indent=2))

    for row in rows:

        row["metrics"] = {
            method: {
                str(k): score_ranking(
                    ranked_ids, row["qrels"], k
                )
                for k in [1, 3, 5, 8]
            }
            for method, ranked_ids in row["methods"].items()
        }

    output = REPORTS / "lab14_evaluation_framework.json"

    output.write_text(
        json.dumps(
            {
                "summary": summary,
                "per_query": rows,
                "failures": failures
            },
            indent=2
        ),
        encoding="utf-8"
    )

    print("\nReport saved:", output)


if __name__ == "__main__":
    main()