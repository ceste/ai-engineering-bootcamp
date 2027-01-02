import argparse
import json
from pathlib import Path

import numpy as np

from labs.week_06.lab02_dense_retrieval import (
    DOCUMENTS,
    MODEL,
    build_index,
    search,
)


INDEX_PATH = (
    Path(__file__).resolve().parent
    / "data"
    / "dense_index.npz"
)


def save_index(path, documents, embeddings):
    path.parent.mkdir(parents=True, exist_ok=True)

    metadata = {
        "model": MODEL,
        "dimensions": embeddings.shape[1],
        "documents": documents
    }

    np.savez_compressed(
        path,
        embeddings=embeddings,
        metadata=json.dumps(metadata)
    )


def load_index(path):
    with np.load(path, allow_pickle=False) as data:
        embeddings = data["embeddings"]
        metadata = json.loads(data["metadata"].item())

    if metadata["model"] != MODEL:
        raise ValueError("Embedding model mismatch")

    documents = metadata["documents"]

    expected_shape = (
        len(documents),
        metadata["dimensions"]
    )

    if embeddings.shape != expected_shape:
        raise ValueError("Index shape mismatch")

    return documents, embeddings


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=["build", "search"]
    )

    parser.add_argument("--query")
    parser.add_argument("--top-k", type=int, default=3)

    args = parser.parse_args()

    if args.mode == "build":
        index = build_index(DOCUMENTS)

        save_index(
            INDEX_PATH,
            DOCUMENTS,
            index
        )

        print("Index saved:", INDEX_PATH)
        print("Shape:", index.shape)
        print("Raw vector bytes:", index.nbytes)
        print("Saved file bytes:", INDEX_PATH.stat().st_size)

    elif args.mode == "search":
        if not args.query:
            parser.error("--query is required for search")

        documents, index = load_index(INDEX_PATH)

        print("Existing index loaded.")
        print("Shape:", index.shape)
        print("Query:", args.query)

        results = search(
            args.query,
            documents,
            index,
            top_k=args.top_k
        )

        for rank, result in enumerate(results, 1):
            print(
                f"{rank}. {result['id']} | "
                f"{result['score']:.4f} | "
                f"{result['text']}"
            )


if __name__ == "__main__":
    main()