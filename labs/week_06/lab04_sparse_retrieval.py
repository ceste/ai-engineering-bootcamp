import math
import re
from collections import Counter

from labs.week_06.lab02_dense_retrieval import DOCUMENTS


def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


class BM25:

    def __init__(self, documents, k1=1.5, b=0.75):
        self.documents = documents
        self.k1 = k1
        self.b = b

        self.tokens = [
            tokenize(doc["text"])
            for doc in documents
        ]

        self.term_frequencies = [
            Counter(tokens)
            for tokens in self.tokens
        ]

        self.doc_lengths = [
            len(tokens)
            for tokens in self.tokens
        ]

        self.avgdl = (
            sum(self.doc_lengths) / len(documents)
        )

        self.document_frequency = Counter()

        for tokens in self.tokens:
            self.document_frequency.update(set(tokens))


    def idf(self, term):
        n = len(self.documents)
        df = self.document_frequency.get(term, 0)

        return math.log(
            1 + (n - df + 0.5) / (df + 0.5)
        )


    def score(self, query_tokens, doc_idx):
        score = 0.0

        frequencies = self.term_frequencies[doc_idx]
        dl = self.doc_lengths[doc_idx]

        for term in set(query_tokens):
            tf = frequencies.get(term, 0)

            if tf == 0:
                continue

            numerator = tf * (self.k1 + 1)

            denominator = tf + self.k1 * (
                1 - self.b
                + self.b * dl / self.avgdl
            )

            score += (
                self.idf(term)
                * numerator
                / denominator
            )

        return score


    def search(self, query, top_k=3):
        query_tokens = tokenize(query)

        results = []

        for idx, doc in enumerate(self.documents):
            score = self.score(query_tokens, idx)

            if score > 0:
                results.append({
                    "id": doc["id"],
                    "text": doc["text"],
                    "score": score
                })

        results.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        return results[:top_k]


def main():
    engine = BM25(DOCUMENTS)
    
    print("=== SPARSE INDEX ===")
    print("Documents:", len(DOCUMENTS))
    print("Vocabulary:", len(engine.document_frequency))
    print("Average document length:", engine.avgdl)

    print("\n=== IDF EXAMPLES ===")

    for term in ["a", "car", "purchased", "automobile"]:
        print(
            f"{term}: "
            f"df={engine.document_frequency[term]}, "
            f"idf={engine.idf(term):.4f}"
        )

    queries = [
        "buy a car",
        "membeli mobil",
        "how to change my password"
    ]

    for query in queries:
        print(f"\n=== QUERY: {query} ===")

        results = engine.search(query, top_k=3)

        if not results:
            print("No matching documents.")

        for rank, result in enumerate(results, 1):
            print(
                f"{rank}. {result['id']} | "
                f"{result['score']:.4f} | "
                f"{result['text']}"
            )


if __name__ == "__main__":
    main()