from labs.week_06.lab02_dense_retrieval import search
from labs.week_06.lab03_index_persistence import (
    INDEX_PATH,
    load_index
)
from labs.week_06.lab04_sparse_retrieval import BM25


def reciprocal_rank_fusion(
    dense_results,
    sparse_results,
    k=60
):
    fused = {}

    rankings = {
        "dense": dense_results,
        "sparse": sparse_results
    }

    for engine, results in rankings.items():

        for rank, result in enumerate(results, start=1):

            doc_id = result["id"]

            if doc_id not in fused:
                fused[doc_id] = {
                    "id": doc_id,
                    "text": result["text"],
                    "rrf_score": 0.0,
                    "dense_rank": None,
                    "sparse_rank": None
                }

            contribution = 1 / (k + rank)

            fused[doc_id]["rrf_score"] += contribution
            fused[doc_id][f"{engine}_rank"] = rank

    return sorted(
        fused.values(),
        key=lambda item: (-item["rrf_score"], item["id"])
    )


def hybrid_search(
    query,
    documents,
    dense_index,
    sparse_engine,
    candidate_k=3,
    top_k=3
):
    dense_results = search(
        query,
        documents,
        dense_index,
        top_k=candidate_k
    )

    sparse_results = sparse_engine.search(
        query,
        top_k=candidate_k
    )

    fused_results = reciprocal_rank_fusion(
        dense_results,
        sparse_results
    )

    return fused_results[:top_k]


def main():

    documents, dense_index = load_index(INDEX_PATH)
    sparse_engine = BM25(documents)

    queries = [
        "buy a car",
        "membeli mobil",
        "how to change my password"
    ]

    for query in queries:

        print(f"\n=== QUERY: {query} ===")

        results = hybrid_search(
            query,
            documents,
            dense_index,
            sparse_engine
        )

        for rank, result in enumerate(results, 1):

            print(
                f"{rank}. {result['id']} | "
                f"RRF: {result['rrf_score']:.6f} | "
                f"Dense rank: {result['dense_rank']} | "
                f"Sparse rank: {result['sparse_rank']} | "
                f"{result['text']}"
            )


if __name__ == "__main__":
    main()