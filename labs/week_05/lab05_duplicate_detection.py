import hashlib
import json
import shutil

from pathlib import Path
from itertools import combinations

import numpy as np
import requests

from labs.week_05.lab03_fixed_chunking import (
    load_documents,
    flatten_document,
)

BASE_DIR = (
    Path(__file__).resolve().parent
    / "data"
    / "document_engineering"
)

RAW_DIR = BASE_DIR / "raw"
DEMO_DIR = BASE_DIR / "duplicate_demo"


def prepare_duplicates():
    DEMO_DIR.mkdir(parents=True, exist_ok=True)

    source = RAW_DIR / "billing_policy_update.txt"

    original = source.read_text(encoding="utf-8")

    # Exact binary duplicate
    shutil.copy2(
        source,
        DEMO_DIR / "exact_copy.txt",
    )

    # Formatting duplicate
    normalized = " ".join(original.split())

    (DEMO_DIR / "formatting_copy.txt").write_text(
        normalized + "\n",
        encoding="utf-8",
    )

    # Semantic duplicate
    paraphrase = """
Operational policy amendment
Document ID: KB-NOTICE-001
Effective date: 2026-12-01

This amendment replaces the escalation rule
in section 3 of KB-BILL-001 version 1.0.

Verified double payments should be referred
to the Payment Resolution Desk rather than
Billing Operations.

The remaining requirements continue to apply.
"""

    (DEMO_DIR / "semantic_copy.txt").write_text(
        paraphrase,
        encoding="utf-8",
    )

    # Contradictory policy
    contradiction = original.replace(
        "Payment Resolution Desk instead of Billing Operations.",
        "Billing Operations instead of Payment Resolution Desk.",
    )

    if contradiction == original:
        raise ValueError(
            "Failed to construct contradiction"
        )

    (DEMO_DIR / "contradictory_policy.txt").write_text(
        contradiction,
        encoding="utf-8",
    )

def normalize(text):
    return " ".join(text.split())


def hash_text(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def build_record(doc_id, path, text):
    return {
        "doc_id": doc_id,
        "source_path": str(path),
        "file_hash": hashlib.sha256(
            path.read_bytes()
        ).hexdigest(),
        "text_hash": hash_text(normalize(text)),
        "text": text,
    }


def build_corpus():
    documents = {
        str(doc.source_path): doc
        for doc in load_documents()
    }

    sources = [
        ("D01", "billing_policy_update.txt"),
        ("D02", "billing_procedure_v1.pdf"),
        ("D03", "internet_faq.html"),
        ("D04", "mau_governance.md"),
    ]

    corpus = []

    for doc_id, filename in sources:
        path = RAW_DIR / filename

        if filename.endswith(".txt"):
            text = path.read_text(encoding="utf-8")
        else:
            text, _ = flatten_document(
                documents[filename]
            )

        corpus.append(
            build_record(doc_id, path, text)
        )

    fixtures = [
        ("D05", "exact_copy.txt"),
        ("D06", "formatting_copy.txt"),
        ("D07", "semantic_copy.txt"),
        ("D08", "contradictory_policy.txt"),
    ]

    for doc_id, filename in fixtures:
        path = DEMO_DIR / filename

        corpus.append(
            build_record(
                doc_id,
                path,
                path.read_text(encoding="utf-8"),
            )
        )

    return corpus

def embed_documents(corpus):
    response = requests.post(
        "http://localhost:11434/api/embed",
        json={
            "model": "nomic-embed-text",
            "input": [
                f"clustering: {doc['text']}"
                for doc in corpus
            ],
        },
        timeout=120,
    )

    response.raise_for_status()

    vectors = np.array(
        response.json()["embeddings"],
        dtype=np.float32,
    )

    norms = np.linalg.norm(
        vectors,
        axis=1,
        keepdims=True,
    )

    if np.any(norms == 0):
        raise ValueError("Zero embedding detected")

    return vectors / norms

def compare_documents(corpus, vectors):
    similarity_matrix = vectors @ vectors.T

    pairs = []

    for i, j in combinations(
        range(len(corpus)), 2
    ):
        a = corpus[i]
        b = corpus[j]

        pairs.append({
            "document_a": a["doc_id"],
            "document_b": b["doc_id"],
            "exact_file_match": (
                a["file_hash"] == b["file_hash"]
            ),
            "normalized_text_match": (
                a["text_hash"] == b["text_hash"]
            ),
            "similarity": float(
                similarity_matrix[i, j]
            ),
        })

    return similarity_matrix, pairs

DUPLICATE_GROUP = {
    "D01", "D05", "D06", "D07"
}


def is_duplicate(pair):
    return (
        pair["document_a"] in DUPLICATE_GROUP
        and pair["document_b"] in DUPLICATE_GROUP
    )


def evaluate_threshold(pairs, threshold):
    tp = fp = fn = tn = 0

    for pair in pairs:
        actual = is_duplicate(pair)

        predicted = (
            pair["similarity"] >= threshold
        )

        if actual and predicted:
            tp += 1

        elif not actual and predicted:
            fp += 1

        elif actual and not predicted:
            fn += 1

        else:
            tn += 1

    precision = tp / (tp + fp) if tp + fp else 0

    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0
    )

    return {
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

def main():
    prepare_duplicates()

    corpus = build_corpus()

    print("=== CORPUS ===")

    for doc in corpus:
        print(
            doc["doc_id"],
            Path(doc["source_path"]).name,
        )

    vectors = embed_documents(corpus)

    matrix, pairs = compare_documents(
        corpus,
        vectors,
    )

    print("\nEmbedding shape:", vectors.shape)
    print("Similarity shape:", matrix.shape)
    print("Unique pairs:", len(pairs))

    print("\n=== SIMILARITY MATRIX ===")
    print(np.round(matrix, 4))

    print("\n=== RANKED PAIRS ===")

    for pair in sorted(
        pairs,
        key=lambda p: p["similarity"],
        reverse=True,
    ):
        print(
            pair["document_a"],
            pair["document_b"],
            f'{pair["similarity"]:.4f}',
            "Exact:", pair["exact_file_match"],
            "Normalized:",
            pair["normalized_text_match"],
            "Duplicate:", is_duplicate(pair),
        )

    results = []

    print("\n=== THRESHOLD BENCHMARK ===")

    for threshold in [
        0.65, 0.70, 0.75, 0.80,
        0.85, 0.90, 0.95, 0.99,
    ]:
        result = evaluate_threshold(
            pairs,
            threshold,
        )

        results.append(result)

        print(result)

    report = {
        "model": "nomic-embed-text",
        "task_prefix": "clustering",
        "document_count": len(corpus),
        "similarity_matrix": matrix.tolist(),
        "pairs": pairs,
        "threshold_results": results,
    }

    output = DEMO_DIR / "duplicate_report.json"

    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nReport:", output)


if __name__ == "__main__":
    main()

        