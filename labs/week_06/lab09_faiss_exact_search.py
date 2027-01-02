import faiss
import numpy as np

from labs.week_06.lab02_dense_retrieval import embed

from labs.week_06.lab03_index_persistence import (
    INDEX_PATH,
    load_index
)


FAISS_PATH = INDEX_PATH.with_name("dense_faiss.index")


def main():

    documents, vectors = load_index(INDEX_PATH)

    vectors = np.array(
        vectors,
        dtype=np.float32,
        order="C",
        copy=True
    )

    faiss.normalize_L2(vectors)

    dimensions = vectors.shape[1]

    # Build the FAISS index
    index = faiss.IndexFlatIP(dimensions)

    index.add(vectors)

    print("=== FAISS INDEX ===")
    print("Dimensions:", index.d)
    print("Indexed vectors:", index.ntotal)
    print("Is trained:", index.is_trained)

    # Save and reload the index
    faiss.write_index(index, str(FAISS_PATH))

    index = faiss.read_index(str(FAISS_PATH))

    print("Index saved:", FAISS_PATH)

    queries = [
        "buy a car",
        "membeli mobil",
        "how to change my password"
    ]

    top_k = 3

    for query in queries:

        query_vector = embed(
            [query], "search_query"
        )

        query_vector = np.ascontiguousarray(
            query_vector,
            dtype=np.float32
        )

        faiss.normalize_L2(query_vector)

        # FAISS search
        scores, indices = index.search(
            query_vector,
            top_k
        )

        # NumPy search using the same embedding
        numpy_scores = (
            vectors @ query_vector[0]
        )

        numpy_indices = np.argsort(
            -numpy_scores,
            kind="stable"
        )[:top_k]

        print(f"\n=== QUERY: {query} ===")

        print("FAISS results:")

        for rank, (idx, score) in enumerate(
            zip(indices[0], scores[0]),
            start=1
        ):
            print(
                f"{rank}. {documents[idx]['id']} | "
                f"{score:.4f} | "
                f"{documents[idx]['text']}"
            )

        # Verify correctness
        same_ranking = np.array_equal(
            indices[0],
            numpy_indices
        )

        same_scores = np.allclose(
            scores[0],
            numpy_scores[numpy_indices],
            atol=1e-5
        )

        print("Same ranking:", same_ranking)
        print("Same scores:", same_scores)


if __name__ == "__main__":
    main()