import argparse

from qdrant_client import QdrantClient, models

from labs.week_06.lab02_dense_retrieval import embed

from labs.week_06.lab03_index_persistence import (
    INDEX_PATH,
    load_index
)


COLLECTION = "week06_documents"

CATEGORIES = {
    "D01": "automotive",
    "D02": "automotive",
    "D03": "electronics",
    "D04": "account",
    "D05": "automotive",
    "D06": "automotive"
}


def connect():
    return QdrantClient(
        url="http://localhost:6333"
    )


def build_collection(client):

    documents, vectors = load_index(INDEX_PATH)

    if not client.collection_exists(COLLECTION):

        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=models.VectorParams(
                size=vectors.shape[1],
                distance=models.Distance.COSINE
            ),
            hnsw_config=models.HnswConfigDiff(
                m=16,
                ef_construct=100
            )
        )

        client.create_payload_index(
            collection_name=COLLECTION,
            field_name="category",
            field_schema=models.PayloadSchemaType.KEYWORD
        )

    points = []

    for idx, doc in enumerate(documents):

        points.append(
            models.PointStruct(
                id=idx + 1,
                vector=vectors[idx].tolist(),
                payload={
                    "doc_id": doc["id"],
                    "text": doc["text"],
                    "category": CATEGORIES[doc["id"]],
                    "version": 1
                }
            )
        )

    client.upsert(
        collection_name=COLLECTION,
        points=points,
        wait=True
    )

    count = client.count(
        collection_name=COLLECTION,
        exact=True
    ).count

    print("Collection:", COLLECTION)
    print("Total points:", count)


def search(client, query, category=None):

    query_vector = embed(
        [query],
        "search_query"
    )[0].tolist()

    query_filter = None

    if category:

        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="category",
                    match=models.MatchValue(
                        value=category
                    )
                )
            ]
        )

    results = client.query_points(
        collection_name=COLLECTION,
        query=query_vector,
        query_filter=query_filter,
        limit=3,
        with_payload=True
    ).points

    print(f"\nQuery: {query}")
    print("Category filter:", category)

    for rank, point in enumerate(results, 1):

        print(
            f"{rank}. "
            f"{point.payload['doc_id']} | "
            f"{point.score:.4f} | "
            f"{point.payload['text']}"
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=["build", "search", "inspect"]
    )

    args = parser.parse_args()

    client = connect()

    if args.mode == "build":

        build_collection(client)

    elif args.mode == "search":

        search(client, "buy a car")

        search(
            client,
            "buy a car",
            category="automotive"
        )

    elif args.mode == "inspect":

        info = client.get_collection(COLLECTION)

        print("Collection status:", info.status)
        print("Points:", info.points_count)
        print("Indexed vectors:", info.indexed_vectors_count)

    client.close()


if __name__ == "__main__":
    main()