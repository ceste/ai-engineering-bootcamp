import time
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from labs.week_06.lab03_index_persistence import (
    INDEX_PATH,
    load_index
)

from labs.week_06.lab04_sparse_retrieval import BM25
from labs.week_06.lab05_hybrid_retrieval import hybrid_search


RERANKER_MODEL = (
    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
)


class Reranker:

    def __init__(self):

        self.device = (
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            RERANKER_MODEL
        )

        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(RERANKER_MODEL)
            .to(self.device)
        )

        self.model.eval()


    def rerank(self, query, candidates):

        if not candidates:
            return []

        queries = [query] * len(candidates)

        texts = [
            candidate["text"]
            for candidate in candidates
        ]

        inputs = self.tokenizer(
            queries,
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(self.device)

        with torch.inference_mode():

            logits = self.model(**inputs).logits

            scores = (
                torch.sigmoid(logits)
                .reshape(-1)
                .cpu()
                .tolist()
            )

        results = []

        for rank, (candidate, score) in enumerate(
            zip(candidates, scores),
            start=1
        ):
            results.append({
                **candidate,
                "original_rank": rank,
                "reranker_score": score
            })

        return sorted(
            results,
            key=lambda item: item["reranker_score"],
            reverse=True
        )


def main():

    documents, dense_index = load_index(INDEX_PATH)

    sparse_engine = BM25(documents)

    reranker = Reranker()

    print("=== RERANKER ===")
    print("Model:", RERANKER_MODEL)
    print("Device:", reranker.device)

    queries = [
        "buy a car",
        "membeli mobil",
        "how to change my password"
    ]

    for query in queries:

        print(f"\n=== QUERY: {query} ===")

        candidates = hybrid_search(
            query,
            documents,
            dense_index,
            sparse_engine,
            candidate_k=3,
            top_k=3
        )

        start = time.perf_counter()

        results = reranker.rerank(query, candidates)

        elapsed = time.perf_counter() - start

        for rank, result in enumerate(results, 1):
            print(
                f"{rank}. {result['id']} | "
                f"Original rank: "
                f"{result['original_rank']} | "
                f"Relevance: "
                f"{result['reranker_score']:.4f} | "
                f"{result['text']}"
            )

        print(f"Reranking latency: {elapsed:.4f}s")


if __name__ == "__main__":
    main()