
import time

import numpy as np
import requests

from labs.week_05.lab02_retrieval_metrics import (
    evaluate_benchmark,
)
from labs.week_05.lab03_benchmark_data import (
    DOCUMENTS,
    QUERIES,
)


URL = "http://localhost:11434/api/embed"

CONFIGS = [
    ("nomic_raw", "nomic-embed-text", False),
    ("nomic_prefixed", "nomic-embed-text", True),
    ("bge_m3", "bge-m3", False),
]


def embed(model, texts):
    start = time.perf_counter()

    response = requests.post(
        URL,
        json={
            "model": model,
            "input": texts,
            "truncate": False,
        },
        timeout=120
    )

    response.raise_for_status()

    vectors = np.asarray(
        response.json()["embeddings"],
        dtype=np.float32
    )

    elapsed = time.perf_counter() - start

    norms = np.linalg.norm(
        vectors, axis=1, keepdims=True
    )

    if np.any(norms == 0):
        raise ValueError("Zero embedding detected")

    return vectors / norms, elapsed


def run_model(name, model, use_prefix):
    doc_ids = [d[0] for d in DOCUMENTS]
    doc_texts = [d[2] for d in DOCUMENTS]
    query_texts = [q[2] for q in QUERIES]

    if use_prefix:
        doc_texts = [
            f"search_document: {t}"
            for t in doc_texts
        ]
        query_texts = [
            f"search_query: {t}"
            for t in query_texts
        ]

    # Warm up the model before measuring latency.
    embed(model, [doc_texts[0]])

    doc_vectors, doc_time = embed(
        model, doc_texts
    )

    query_vectors, query_time = embed(
        model, query_texts
    )

    # All query-document cosine similarities.
    similarity = query_vectors @ doc_vectors.T

    cases = []

    for i, query in enumerate(QUERIES):
        query_id, language, text, relevant_ids = query

        order = np.argsort(
            -similarity[i],
            kind="stable"
        )

        ranked_ids = [
            doc_ids[j] for j in order
        ]

        cases.append({
            "query_id": query_id,
            "language": language,
            "ranked_ids": ranked_ids,
            "relevant_ids": relevant_ids,
        })

    print(f"\n=== {name} ===")
    print(f"Dimensions: {doc_vectors.shape[1]}")
    print(f"Vector memory: {doc_vectors.nbytes} bytes")
    print(f"Document batch: {doc_time:.3f}s")
    print(f"Query batch: {query_time:.3f}s")

    return cases


def print_metrics(label, cases, k):
    result = evaluate_benchmark(cases, k)

    print(
        f"{label:15s} "
        f"k={k} "
        f"N={result['num_queries']:2d} "
        f"P={result['precision']:.3f} "
        f"R={result['recall']:.3f} "
        f"MRR={result['mrr']:.3f} "
        f"NDCG={result['ndcg']:.3f} "
        f"Hit={result['hit_rate']:.3f}"
    )


def main():
    for name, model, use_prefix in CONFIGS:
        cases = run_model(
            name,
            model,
            use_prefix
        )

        print("\nOverall results:")

        for k in [1, 3, 5]:
            print_metrics("overall", cases, k)

        print("\nLanguage results:")

        for language in ["en", "id", "mixed"]:
            subset = [
                c for c in cases
                if c["language"] == language
            ]

            print_metrics(language, subset, k=3)

        print("\nIncomplete retrieval at k=3:")

        for case in cases:
            retrieved = set(case["ranked_ids"][:3])

            missing = (
                case["relevant_ids"] - retrieved
            )

            if missing:
                print(
                    case["query_id"],
                    "Top 3:", case["ranked_ids"][:3],
                    "Missing:", sorted(missing)
                )


if __name__ == "__main__":
    main()
