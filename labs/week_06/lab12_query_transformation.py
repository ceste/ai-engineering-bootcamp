import json
import time

from pathlib import Path
from statistics import mean

import requests

from pydantic import BaseModel, ConfigDict, Field

from labs.week_06.retrieval_benchmark import (
    DOCUMENTS,
    QUERIES
)

from labs.week_06.retrieval_metrics import (
    evaluate_ranking
)

from labs.week_06.lab02_dense_retrieval import build_index

from labs.week_06.lab04_sparse_retrieval import BM25

from labs.week_06.lab05_hybrid_retrieval import (
    hybrid_search
)


MODEL = "qwen3:4b"
URL = "http://localhost:11434/api/chat"

CANDIDATE_K = 8

REPORT_PATH = (
    Path(__file__).resolve().parent
    / "reports"
    / "lab12_query_transformation.json"
)


class QueryTransformation(BaseModel):

    model_config = ConfigDict(
        strict=True,
        extra="forbid"
    )

    rewritten_query: str = Field(min_length=1)

    expansion_terms: list[str] = Field(
        min_length=1,
        max_length=4
    )


SYSTEM_PROMPT = """
You are a search query optimization assistant.

Produce a rewritten query and up to four
synonyms or alternative search phrases.

Rules:
- Preserve the original user intent.
- Preserve entities, numbers, dates and negations.
- Do not answer the question.
- Do not introduce unsupported facts.
- Rewrite in the original language.
- Expansion terms may include equivalent English
  or Indonesian search phrases.
- Return only the required structured output.
"""


def transform_query(query):

    response = requests.post(
        URL,
        json={
            "model": MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": query
                }
            ],
            "format": (
                QueryTransformation.model_json_schema()
            ),
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0,
                "num_predict": 256
            }
        },
        timeout=90
    )

    response.raise_for_status()

    content = response.json()["message"]["content"]

    return QueryTransformation.model_validate_json(
        content
    )


def main():

    dense_index = build_index(DOCUMENTS)

    sparse_engine = BM25(DOCUMENTS)

    report = []

    for item in QUERIES:

        query = item["text"]

        start = time.perf_counter()

        transformed = transform_query(query)

        elapsed = time.perf_counter() - start

        expanded = (
            query + " "
            + " ".join(transformed.expansion_terms)
        )

        variants = {
            "original": query,
            "rewritten": transformed.rewritten_query,
            "expanded": expanded
        }

        print(f"\n=== {item['id']} ===")
        print("Original:", query)
        print("Rewritten:", transformed.rewritten_query)
        print("Expansion:", transformed.expansion_terms)
        print(f"Transformation latency: {elapsed:.3f}s")

        record = {
            "query_id": item["id"],
            "qrels": item["qrels"],
            "transformation_latency": elapsed,
            "variants": {}
        }

        for method, search_query in variants.items():

            results = hybrid_search(
                search_query,
                DOCUMENTS,
                dense_index,
                sparse_engine,
                candidate_k=CANDIDATE_K,
                top_k=CANDIDATE_K
            )

            ranked_ids = [
                result["id"] for result in results
            ]

            metrics = {
                str(k): evaluate_ranking(
                    ranked_ids,
                    item["qrels"],
                    k
                )
                for k in [3, 8]
            }

            record["variants"][method] = {
                "query": search_query,
                "results": results,
                "metrics": metrics
            }

            print(
                f"{method:10s} | "
                f"Recall@3: "
                f"{metrics['3']['recall']:.4f} | "
                f"Recall@8: "
                f"{metrics['8']['recall']:.4f}"
            )

        report.append(record)

    print("\n=== AGGREGATE RESULTS ===")

    for method in ["original", "rewritten", "expanded"]:

        print(f"\n--- {method.upper()} ---")

        for k in [3, 8]:

            scores = [
                row["variants"][method]["metrics"][str(k)]
                for row in report
            ]

            print(
                f"K={k} | "
                f"P={mean(s['precision'] for s in scores):.4f} | "
                f"R={mean(s['recall'] for s in scores):.4f} | "
                f"NDCG={mean(s['ndcg'] for s in scores):.4f}"
            )

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\nReport saved:", REPORT_PATH)


if __name__ == "__main__":
    main()