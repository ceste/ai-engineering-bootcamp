import json
import numpy as np
import requests

from labs.week_05.lab01_ingest_documents import BASE_DIR


MODEL = "nomic-embed-text"

URL = "http://localhost:11434/api/embed"

BENCHMARK = [
    {
        "query_id": "Q01",
        "query": (
            "Where should confirmed duplicate payments "
            "be escalated and when did this rule become effective?"
        ),
        "evidence": [
            (
                "billing_policy_update.txt",
                "Effective date: 2026-12-01"
            ),
            (
                "billing_policy_update.txt",
                "Confirmed duplicate payments must now be escalated "
                "to the Payment Resolution Desk instead of Billing Operations."
            ),
        ],
    },
    {
        "query_id": "Q02",
        "query": (
            "How do current and previous MAU reconcile?"
        ),
        "evidence": [
            (
                "mau_governance.md",
                "Current MAU consists of retained and gained users."
            ),
            (
                "mau_governance.md",
                "Previous MAU consists of retained and lost users."
            ),
        ],
    },
    {
        "query_id": "Q03",
        "query": (
            "What evidence is required for duplicate payments "
            "and where should confirmed duplicates be escalated?"
        ),
        "evidence": [
            (
                "billing_procedure_v1.pdf",
                "Collect the customer account identifier, "
                "transaction references, payment dates, "
                "amounts and supporting receipts."
            ),
            (
                "billing_policy_update.txt",
                "Confirmed duplicate payments must now be escalated "
                "to the Payment Resolution Desk instead of Billing Operations."
            ),
        ],
    },
]

def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def embed(texts, prefix):

    response = requests.post(
        URL,
        json={
            "model": MODEL,
            "input": [
                f"{prefix}: {text}"
                for text in texts
            ],
            "truncate": False,
        },
        timeout=120
    )

    response.raise_for_status()

    vectors = np.asarray(
        response.json()["embeddings"],
        dtype=np.float32
    )

    norms = np.linalg.norm(
        vectors, axis=1, keepdims=True
    )

    if (
        not np.isfinite(vectors).all()
        or np.any(norms == 0)
    ):
        raise ValueError("Invalid embeddings")

    return vectors / norms

def retrieve(query_vector, document_vectors, children, k):

    scores = document_vectors @ query_vector

    ranking = np.argsort(
        -scores,
        kind="stable"
    )[:k]

    return [
        {
            **children[i],
            "similarity": float(scores[i])
        }
        for i in ranking
    ]

def expand_parents(retrieved_children, parents):

    results = []
    seen = set()

    for child in retrieved_children:

        parent_id = child["parent_id"]

        if parent_id in seen:
            continue

        results.append(parents[parent_id])

        seen.add(parent_id)

    return results

def normalize(text):
    return " ".join(text.casefold().split())


def evaluate_context(contexts, evidence):

    found = 0
    missing = []

    for source_path, expected_text in evidence:

        match = any(
            context["source_path"] == source_path
            and normalize(expected_text)
            in normalize(context["text"])
            for context in contexts
        )

        if match:
            found += 1
        else:
            missing.append({
                "source_path": source_path,
                "evidence": expected_text,
            })

    return {
        "evidence_found": found,
        "evidence_total": len(evidence),
        "evidence_recall": found / len(evidence),
        "context_words": sum(
            len(c["text"].split())
            for c in contexts
        ),
        "missing": missing,
    }

def main():

    parents = {
        p["parent_id"]: p
        for p in load_jsonl(
            BASE_DIR / "parents_structure_100.jsonl"
        )
    }

    children = [
        c for c in load_jsonl(
            BASE_DIR / "children_structure_35.jsonl"
        )
        if c["indexable"]
    ]

    document_vectors = embed(
        [c["embedding_text"] for c in children],
        "search_document"
    )

    query_vectors = embed(
        [q["query"] for q in BENCHMARK],
        "search_query"
    )

    results = []

    for k in [1, 3]:

        for i, case in enumerate(BENCHMARK):

            retrieved = retrieve(
                query_vectors[i],
                document_vectors,
                children,
                k
            )

            expanded = expand_parents(
                retrieved, parents
            )

            baseline = evaluate_context(
                retrieved,
                case["evidence"]
            )

            improved = evaluate_context(
                expanded,
                case["evidence"]
            )

            print(f"\n=== {case['query_id']} | k={k} ===")
            print(case["query"])

            for child in retrieved:
                print(
                    child["source_path"],
                    round(child["similarity"], 4)
                )

            print("\nCHILD ONLY:")
            print(json.dumps(baseline, indent=2))

            print("\nPARENT EXPANSION:")
            print(json.dumps(improved, indent=2))

            results.append({
                "query_id": case["query_id"],
                "k": k,
                "baseline": baseline,
                "parent_expansion": improved,
                "retrieved_child_ids": [
                    c["chunk_id"] for c in retrieved
                ],
                "returned_parent_ids": [
                    p["parent_id"] for p in expanded
                ],
            })

    output = BASE_DIR / "parent_child_retrieval_report.json"

    output.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8"
    )

    print(f"\nReport: {output}")


if __name__ == "__main__":
    main()
            
