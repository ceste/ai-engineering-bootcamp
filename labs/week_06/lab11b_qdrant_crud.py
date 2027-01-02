import numpy as np

from qdrant_client import models

from labs.week_06.lab02_dense_retrieval import embed

from labs.week_06.lab11_qdrant import (
    COLLECTION,
    connect
)


POINT_ID = 999001


def upsert_document(client, text, version):

    vector = embed(
        [text],
        "search_document"
    )[0].tolist()

    client.upsert(
        collection_name=COLLECTION,
        points=[
            models.PointStruct(
                id=POINT_ID,
                vector=vector,
                payload={
                    "doc_id": "D_TEST",
                    "text": text,
                    "category": "billing",
                    "version": version
                }
            )
        ],
        wait=True
    )


def read_document(client):

    records = client.retrieve(
        collection_name=COLLECTION,
        ids=[POINT_ID],
        with_payload=True,
        with_vectors=True
    )

    return records[0] if records else None


def count_points(client):

    return client.count(
        collection_name=COLLECTION,
        exact=True
    ).count


def main():

    client = connect()

    try:

        if read_document(client) is not None:
            raise ValueError("Test point already exists")

        initial_count = count_points(client)

        print("Initial count:", initial_count)

        # CREATE
        print("\n=== INSERT ===")

        upsert_document(
            client,
            "Refunds are processed within 7 days.",
            version=1
        )

        old = read_document(client)

        print("Payload:", old.payload)
        print("Vector dimensions:", len(old.vector))
        print("Count:", count_points(client))

        # UPDATE DOCUMENT CONTENT
        print("\n=== UPDATE CONTENT ===")

        upsert_document(
            client,
            "Refunds are processed within 3 days.",
            version=2
        )

        updated = read_document(client)

        print("Payload:", updated.payload)
        print("Count:", count_points(client))

        old_vector = np.asarray(old.vector)
        new_vector = np.asarray(updated.vector)

        similarity = float(
            old_vector @ new_vector
            / (
                np.linalg.norm(old_vector)
                * np.linalg.norm(new_vector)
            )
        )

        print("Old vs new embedding:", similarity)

        print(
            "Embedding changed:",
            not np.allclose(old_vector, new_vector)
        )

        # UPDATE METADATA ONLY
        print("\n=== UPDATE METADATA ===")

        client.set_payload(
            collection_name=COLLECTION,
            payload={"category": "refund"},
            points=[POINT_ID],
            wait=True
        )

        metadata_updated = read_document(client)

        print("Payload:", metadata_updated.payload)

        print(
            "Embedding unchanged:",
            np.allclose(
                new_vector,
                metadata_updated.vector
            )
        )

        # DELETE
        print("\n=== DELETE ===")

        client.delete(
            collection_name=COLLECTION,
            points_selector=models.PointIdsList(
                points=[POINT_ID]
            ),
            wait=True
        )

        print(
            "Point deleted:",
            read_document(client) is None
        )

        final_count = count_points(client)

        print("Final count:", final_count)

        assert final_count == initial_count

    finally:
        client.close()


if __name__ == "__main__":
    main()