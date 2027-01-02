import numpy as np
import requests

MODEL = "nomic-embed-text:latest"
URL = "http://localhost:11434/api/embed"


DOCUMENTS = [
    {
        "id": "D01",
        "text": "I purchased a new automobile."
    },
    {
        "id": "D02",
        "text": "The car is parked outside."
    },
    {
        "id": "D03",
        "text": "I purchased a new laptop."
    },
    {
        "id": "D04",
        "text": "Customers can reset their passwords."
    },
    {
        "id": "D05",
        "text": "Electric vehicles require charging."
    },
    {
        "id": "D06",
        "text": "Saya membeli mobil baru."
    }
]


def embed(texts, prefix):
    inputs = [
        f"{prefix}: {text}"
        for text in texts
    ]

    response = requests.post(
        URL,
        json={
            "model": MODEL,
            "input": inputs,
            "truncate": False
        },
        timeout=60
    )

    response.raise_for_status()

    return np.asarray(
        response.json()["embeddings"],
        dtype=np.float32
    )


def build_index(documents):
    texts = [doc["text"] for doc in documents]

    return embed(texts, "search_document")


def search(query, documents, index, top_k=3):
    query_vector = embed(
        [query],
        "search_query"
    )[0]

    scores = index @ query_vector

    ranked_indices = np.argsort(
        -scores, kind="stable"
    )[:top_k]

    results = []

    for idx in ranked_indices:
        results.append({
            "id": documents[idx]["id"],
            "text": documents[idx]["text"],
            "score": float(scores[idx])
        })

    return results


def main():
    index = build_index(DOCUMENTS)

    print("=== DOCUMENT INDEX ===")
    print("Shape:", index.shape)
    print("Dtype:", index.dtype)
    print("Vector norms:", np.linalg.norm(index, axis=1))

    queries = [
        "buy a car",
        "membeli mobil",
        "how to change my password"
    ]

    for query in queries:
        print(f"\n=== QUERY: {query} ===")

        results = search(
            query, DOCUMENTS, index, top_k=3
        )

        for rank, result in enumerate(results, 1):
            print(
                f"{rank}. {result['id']} | "
                f"{result['score']:.4f} | "
                f"{result['text']}"
            )


if __name__ == "__main__":
    main()