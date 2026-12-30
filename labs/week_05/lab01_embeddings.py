import time

import numpy as np
import requests


MODEL = "nomic-embed-text:latest"
OLLAMA_URL = "http://localhost:11434/api/embed"


DOCUMENTS = {
    "D01": "Report a lost employee access card to the security office.",
    "D02": "If your staff badge goes missing, notify building security.",
    "D03": "Visitors must return their temporary access cards.",
    "D04": "Employees may request annual leave through the HR portal.",
    "D05": "Laporkan kehilangan kartu akses karyawan kepada petugas keamanan.",
}


QUERIES = {
    "Q01": "What should I do if I lose my employee access card?",
    "Q02": "Apa yang harus saya lakukan jika kartu akses saya hilang?",
}


def embed(texts: list[str]) -> np.ndarray:
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "input": texts,
            "truncate": False,
        },
        timeout=120,
    )

    response.raise_for_status()

    vectors = np.asarray(
        response.json()["embeddings"],
        dtype=np.float32,
    )

    if vectors.ndim != 2 or len(vectors) != len(texts):
        raise ValueError("Unexpected embedding shape")

    if not np.isfinite(vectors).all():
        raise ValueError("Non-finite embedding values")

    return vectors


def cosine_similarity(
    a: np.ndarray,
    b: np.ndarray,
) -> float:

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        raise ValueError("Zero-length vector")

    return float(np.dot(a, b) / denominator)


def main():
    document_inputs = [
        f"search_document: {text}"
        for text in DOCUMENTS.values()
    ]

    query_inputs = [
        f"search_query: {text}"
        for text in QUERIES.values()
    ]

    start = time.perf_counter()

    vectors = embed(document_inputs + query_inputs)

    elapsed = time.perf_counter() - start

    document_vectors = vectors[:len(DOCUMENTS)]
    query_vectors = vectors[len(DOCUMENTS):]

    print(f"Model: {MODEL}")
    print(f"Embedding matrix shape: {vectors.shape}")
    print(f"Embedding dimensions: {vectors.shape[1]}")
    print(f"Data type: {vectors.dtype}")
    print(f"Memory usage: {vectors.nbytes} bytes")
    print(f"Batch latency: {elapsed:.3f} seconds")

    print("\nFirst 10 embedding values:")
    print(document_vectors[0][:10])

    print("\nVector norms:")

    for doc_id, vector in zip(
        DOCUMENTS, document_vectors
    ):
        print(f"{doc_id}: {np.linalg.norm(vector):.6f}")

    for query_id, query_vector in zip(
        QUERIES, query_vectors
    ):
        print(f"\n=== {query_id} ===")
        print(QUERIES[query_id])

        scores = [
            (
                doc_id,
                cosine_similarity(query_vector, doc_vector),
            )
            for doc_id, doc_vector in zip(
                DOCUMENTS, document_vectors
            )
        ]

        scores.sort(
            key=lambda item: item[1],
            reverse=True,
        )

        for rank, (doc_id, score) in enumerate(
            scores, start=1
        ):
            print(f"{rank}. {doc_id}: {score:.4f}")
            print(f"   {DOCUMENTS[doc_id]}")


if __name__ == "__main__":
    main()