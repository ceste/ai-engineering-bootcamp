
from labs.week_05.lab02_document_schema import Document

from labs.week_05.lab02_unified_documents import (
    OUTPUT_PATH,
)


EXPECTED = {
    "billing_procedure_v1.pdf": {
        "declared_document_id": "KB-BILL-001",
        "version": "1.0",
        "effective_date": "2026-10-01",
    },

    "billing_policy_update.txt": {
        "declared_document_id": "KB-NOTICE-001",
        "version": None,
        "effective_date": "2026-12-01",
    },

    "internet_faq.html": {
        "declared_document_id": None,
        "version": None,
        "effective_date": None,
    },

    "mau_governance.md": {
        "declared_document_id": "KB-KPI-001",
        "version": "1.0",
        "effective_date": None,
    },
}


def check_provenance(document, field):
    evidence = document.metadata.evidence.get(field)

    if evidence is None:
        return False

    blocks = {
        block.block_id: block
        for block in document.blocks
    }

    block = blocks.get(evidence.block_id)

    if block is None:
        return False

    return (
        evidence.page == block.page
        and evidence.quote in block.text
    )


def main():
    documents = {}

    with OUTPUT_PATH.open(encoding="utf-8") as f:
        for line in f:
            document = Document.model_validate_json(line)

            if document.source_path in documents:
                raise ValueError("Duplicate source document")

            documents[document.source_path] = document

    total = 0
    correct = 0

    known = 0
    known_correct = 0

    unknown = 0
    false_fills = 0

    supported = 0

    for filename, expected in EXPECTED.items():

        document = documents[filename]

        print(f"\n=== {filename} ===")

        for field, expected_value in expected.items():

            actual = getattr(
                document.metadata, field
            )

            match = actual == expected_value

            total += 1
            correct += int(match)

            print(f"\nField: {field}")
            print(f"Expected: {expected_value}")
            print(f"Actual:   {actual}")
            print(f"Match:    {match}")

            if expected_value is not None:
                known += 1
                known_correct += int(match)

                provenance = (
                    match
                    and check_provenance(document, field)
                )

                supported += int(provenance)

                print(f"Provenance: {provenance}")

            else:
                unknown += 1

                if actual is not None:
                    false_fills += 1

    print("\n=== METADATA QUALITY SUMMARY ===")

    print(f"Fields evaluated: {total}")

    print(
        f"Field accuracy: "
        f"{correct / total:.2%}"
    )

    print(
        f"Known-field accuracy: "
        f"{known_correct / known:.2%}"
    )

    print(
        f"False-fill rate: "
        f"{false_fills / unknown:.2%}"
    )

    print(
        f"Provenance coverage: "
        f"{supported / known:.2%}"
    )


if __name__ == "__main__":
    main()
