
import json

from labs.week_05.lab03_fixed_chunking import (
    load_documents,
    flatten_document,
)

from labs.week_05.lab01_ingest_documents import BASE_DIR


EVIDENCE = [
    (
        "E01",
        "billing_procedure_v1.pdf",
        "Collect the customer account identifier, "
        "transaction references, payment dates, "
        "amounts and supporting receipts."
    ),
    (
        "E02",
        "billing_procedure_v1.pdf",
        "Successful duplicate | Refer to Billing Operations"
    ),
    (
        "E03",
        "billing_policy_update.txt",
        "Confirmed duplicate payments must now be escalated "
        "to the Payment Resolution Desk instead of Billing Operations."
    ),
    (
        "E04",
        "mau_governance.md",
        "MAU is the number of distinct users who perform "
        "a qualifying application activity during a calendar month."
    ),
    (
        "E05",
        "mau_governance.md",
        "Current MAU consists of retained and gained users. "
        "Previous MAU consists of retained and lost users."
    ),
    (
        "E06",
        "mau_governance.md",
        "Consumer App A | Brand A"
    ),
    (
        "E07",
        "internet_faq.html",
        "Hubungi layanan bantuan teknis jika masalah "
        "tidak dapat diselesaikan."
    ),
    (
        "E08",
        "internet_faq.html",
        "Nomor pelanggan Lokasi layanan Waktu mulai gangguan"
    ),
]


def normalize(text):
    return " ".join(text.casefold().split())


def evaluate(chunks, source_texts):

    source_found = 0
    contained = 0
    repeated = 0

    for evidence_id, filename, evidence in EVIDENCE:

        expected = normalize(evidence)

        in_source = (
            expected in normalize(source_texts[filename])
        )

        matching_chunks = [
            chunk for chunk in chunks
            if chunk["source_path"] == filename
            and expected in normalize(chunk["text"])
        ]

        source_found += int(in_source)

        if not in_source:
            status = "MISSING_FROM_SOURCE"

        elif not matching_chunks:
            status = "FRAGMENTED"

        else:
            status = "CONTAINED"
            contained += 1

        if in_source and len(matching_chunks) > 1:
            repeated += 1

        print(f"\n{evidence_id}: {status}")
        print(f"Source: {filename}")
        print(f"Evidence: {evidence}")
        print(f"Matching chunks: {len(matching_chunks)}")

        for chunk in matching_chunks:
            print(
                f"  Chunk {chunk['chunk_id'][:12]} "
                f"Words {chunk['start_word'] + 1}"
                f"-{chunk['end_word']}"
            )

    total = len(EVIDENCE)

    print("\n=== QUALITY SUMMARY ===")

    print(
        f"Source evidence coverage: "
        f"{source_found / total:.2%}"
    )

    if source_found:
        print(
            f"Evidence containment rate: "
            f"{contained / source_found:.2%}"
        )

    print(
        f"End-to-end evidence coverage: "
        f"{contained / total:.2%}"
    )

    print(
        f"Repeated evidence items: {repeated}"
    )


def main():

    documents = load_documents()

    source_texts = {
        doc.source_path: flatten_document(doc)[0]
        for doc in documents
    }

    for overlap in [0, 10]:

        filename = f"chunks_fixed_35_{overlap}.jsonl"

        path = BASE_DIR / filename

        with path.open(encoding="utf-8") as f:
            chunks = [
                json.loads(line)
                for line in f
            ]

        print(f"\n=== OVERLAP: {overlap} ===")
        print(f"Number of chunks: {len(chunks)}")

        evaluate(chunks, source_texts)


if __name__ == "__main__":
    main()
