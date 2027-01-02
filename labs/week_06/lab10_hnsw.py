import time

import faiss
import numpy as np


N_VECTORS = 20_000
DIMENSIONS = 128
N_QUERIES = 100
K = 10

M = 16
EF_CONSTRUCTION = 100

# EF_SEARCH_VALUES = [10, 20, 40, 80, 160]
EF_SEARCH_VALUES = [
    10, 20, 40, 80, 160,
    320, 640, 1280
]

def ann_recall(exact_ids, approximate_ids):

    recalls = []

    for exact, approx in zip(
        exact_ids, approximate_ids
    ):

        overlap = (
            set(exact.tolist())
            & set(approx.tolist())
        )

        recalls.append(
            len(overlap) / len(exact)
        )

    return float(np.mean(recalls))


def benchmark(index, queries, k, repeats=5):

    # Warm-up
    index.search(queries[:5], k)

    times = []

    for _ in range(repeats):

        start = time.perf_counter()

        scores, indices = index.search(
            queries, k
        )

        elapsed = time.perf_counter() - start

        times.append(elapsed)

    batch_ms = np.median(times) * 1000

    return scores, indices, batch_ms


def main():

    faiss.omp_set_num_threads(1)

    rng = np.random.default_rng(42)

    vectors = rng.standard_normal(
        (N_VECTORS, DIMENSIONS)
    ).astype(np.float32)

    queries = rng.standard_normal(
        (N_QUERIES, DIMENSIONS)
    ).astype(np.float32)

    faiss.normalize_L2(vectors)
    faiss.normalize_L2(queries)

    print("=== DATASET ===")
    print("Vectors:", vectors.shape)
    print("Queries:", queries.shape)
    print("Top K:", K)

    # ---------------------------------
    # Exact search
    # ---------------------------------

    exact = faiss.IndexFlatIP(DIMENSIONS)

    start = time.perf_counter()

    exact.add(vectors)

    exact_build_time = time.perf_counter() - start

    _, exact_ids, exact_ms = benchmark(
        exact, queries, K
    )

    print("\n=== EXACT SEARCH ===")
    print(f"Build time: {exact_build_time:.4f}s")
    print(f"Batch latency: {exact_ms:.4f}ms")
    print(f"Amortized per query: {exact_ms / N_QUERIES:.4f}ms")
    print("ANN recall: 1.0000")

    # ---------------------------------
    # HNSW
    # ---------------------------------

    hnsw = faiss.IndexHNSWFlat(
        DIMENSIONS,
        M,
        faiss.METRIC_INNER_PRODUCT
    )

    hnsw.hnsw.efConstruction = EF_CONSTRUCTION

    start = time.perf_counter()

    hnsw.add(vectors)

    hnsw_build_time = time.perf_counter() - start

    print("\n=== HNSW INDEX ===")
    print("M:", M)
    print("efConstruction:", EF_CONSTRUCTION)
    print(f"Build time: {hnsw_build_time:.4f}s")

    for ef in EF_SEARCH_VALUES:

        hnsw.hnsw.efSearch = ef

        _, approximate_ids, batch_ms = benchmark(
            hnsw, queries, K
        )

        recall = ann_recall(
            exact_ids, approximate_ids
        )

        speedup = exact_ms / batch_ms

        print(
            f"efSearch={ef:3d} | "
            f"Recall@{K}={recall:.4f} | "
            f"Batch={batch_ms:.4f}ms | "
            f"Speedup={speedup:.2f}x"
        )


if __name__ == "__main__":
    main()