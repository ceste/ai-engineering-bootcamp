import json
import time
from pathlib import Path

import numpy as np

from labs.week_05.lab01_embeddings import (
    MODEL,
    embed,
    cosine_similarity,
)


BASE_DIR = Path(__file__).resolve().parent

DOCUMENTS = {
    "D01": {
        "text": (
            "MAU measures the number of unique subscribers "
            "active in the application during a calendar month."
        ),
        "label": "relevant",
    },
    "D02": {
        "text": (
            "Monthly active users count distinct subscribers "
            "who use the app at least once in a calendar month."
        ),
        "label": "relevant_paraphrase",
    },
    "D03": {
        "text": (
            "DAU measures the number of unique subscribers "
            "active during a day."
        ),
        "label": "hard_negative",
    },
    "D04": {
        "text": (
            "MAU counts every app session during a calendar "
            "month, including repeat visits."
        ),
        "label": "contradiction",
    },
    "D05": {
        "text": (
            "Customers can purchase internet packages "
            "through the application."
        ),
        "label": "unrelated",
    },
    "D06": {
        "text": (
            "MAU adalah jumlah pelanggan unik yang aktif "
            "di aplikasi setidaknya sekali dalam satu "
            "bulan kalender."
        ),
        "label": "relevant_indonesian",
    },
}

QUERIES = {
    "Q01": "How do we define monthly active users?",
    "Q02": "Bagaimana definisi pengguna aktif bulanan?",
}


def contrastive_loss(
    similarities: list[float],
    positive_index: int,
    temperature: float = 0.2,
) -> tuple[np.ndarray, float]:

    scores = np.asarray(
        similarities,
        dtype=np.float64,
    )

    if scores.ndim != 1 or len(scores) < 2:
        raise ValueError("Expected at least two scores")

    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite")

    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive")

    if not 0 <= positive_index < len(scores):
        raise ValueError("Invalid positive index")

    logits = scores / temperature

    # Numerically stable softmax
    shifted = logits - np.max(logits)
    exp_logits = np.exp(shifted)

    probabilities = exp_logits / exp_logits.sum()

    # Stable negative log probability
    loss = (
        np.log(exp_logits.sum())
        - shifted[positive_index]
    )

    return probabilities, float(loss)


def run_contrastive_demo():

    experiments = {
        "before": [0.8, 0.6, 0.0],
        "improved": [0.95, 0.2, 0.0],
        "collapsed": [0.8, 0.8, 0.8],
    }

    results = {}

    print("\n=== CONTRASTIVE LEARNING ===")

    for name, scores in experiments.items():

        probabilities, loss = contrastive_loss(
            similarities=scores,
            positive_index=0,
            temperature=0.2,
        )

        print(f"\nExperiment: {name}")
        print(f"Similarities: {scores}")
        print(f"Probabilities: {probabilities.round(4)}")
        print(f"Loss: {loss:.4f}")

        results[name] = {
            "similarities": scores,
            "probabilities": probabilities.tolist(),
            "loss": loss,
        }

    return results


def run_embedding_demo():

    document_inputs = [
        f"search_document: {doc['text']}"
        for doc in DOCUMENTS.values()
    ]

    query_inputs = [
        f"search_query: {query}"
        for query in QUERIES.values()
    ]

    start = time.perf_counter()

    vectors = embed(document_inputs + query_inputs)

    elapsed = time.perf_counter() - start

    if vectors.shape[1] != 768:
        raise ValueError(
            f"Expected 768 dimensions, got {vectors.shape[1]}"
        )

    document_vectors = vectors[:len(DOCUMENTS)]
    query_vectors = vectors[len(DOCUMENTS):]

    print("\n=== REAL EMBEDDING EXPERIMENT ===")
    print(f"Model: {MODEL}")
    print(f"Embedding shape: {vectors.shape}")
    print(f"Embedding latency: {elapsed:.3f} seconds")

    results = {}

    for query_id, query_vector in zip(
        QUERIES, query_vectors
    ):

        print(f"\n=== {query_id} ===")
        print(QUERIES[query_id])

        ranking = []

        for doc_id, doc_vector in zip(
            DOCUMENTS, document_vectors
        ):

            score = cosine_similarity(
                query_vector,
                doc_vector,
            )

            ranking.append({
                "document_id": doc_id,
                "score": score,
                "label": DOCUMENTS[doc_id]["label"],
                "text": DOCUMENTS[doc_id]["text"],
            })

        ranking.sort(
            key=lambda item: item["score"],
            reverse=True,
        )

        for rank, item in enumerate(ranking, start=1):

            item["rank"] = rank

            print(
                f"{rank}. {item['document_id']} "
                f"| {item['score']:.4f} "
                f"| {item['label']}"
            )
            print(f"   {item['text']}")

        results[query_id] = {
            "query": QUERIES[query_id],
            "ranking": ranking,
        }

    return {
        "model": MODEL,
        "embedding_shape": list(vectors.shape),
        "embedding_batch_latency_seconds": elapsed,
        "queries": results,
    }


def main():

    report = {
        "contrastive_learning": run_contrastive_demo(),
        "embedding_experiment": run_embedding_demo(),
    }

    report_path = (
        BASE_DIR
        / "reports"
        / "lab01_sentence_embeddings.json"
    )

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\nReport saved: {report_path}")


if __name__ == "__main__":
    main()