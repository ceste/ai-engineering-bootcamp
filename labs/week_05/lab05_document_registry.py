import json
from datetime import date
from pathlib import Path

from labs.week_05.lab03_fixed_chunking import (
    load_documents,
    flatten_document,
)

BASE_DIR = (
    Path(__file__).resolve().parent
    / "data"
    / "document_engineering"
)


def build_document_registry(documents):
    registry = []

    for doc in documents:
        metadata = doc.metadata

        registry.append({
            "source_id": doc.source_id,
            "revision_id": doc.revision_id,
            "source_path": str(doc.source_path),
            "content_sha256": doc.content_sha256,
            "declared_document_id": (
                metadata.declared_document_id
            ),
            "version": metadata.version,
            "effective_date": (
                str(metadata.effective_date)
                if metadata.effective_date
                else None
            ),
        })

    return registry

RULE_ANNOTATIONS = [
    {
        "record_id": "R001",
        "rule_key": "duplicate_payment_escalation",
        "document_id": "KB-BILL-001",
        "value": "Billing Operations",
        "evidence": (
            "Successful duplicate | "
            "Refer to Billing Operations"
        ),
        "supersedes": None,
    },
    {
        "record_id": "R002",
        "rule_key": "duplicate_payment_escalation",
        "document_id": "KB-NOTICE-001",
        "value": "Payment Resolution Desk",
        "evidence": (
            "Confirmed duplicate payments must now "
            "be escalated to the Payment Resolution "
            "Desk instead of Billing Operations."
        ),
        "supersedes": "R001",
    },
    {
        "record_id": "R003",
        "rule_key": "duplicate_payment_evidence",
        "document_id": "KB-BILL-001",
        "value": [
            "Customer account identifier",
            "Transaction references",
            "Payment dates",
            "Amounts",
            "Supporting receipts",
        ],
        "evidence": (
            "Collect the customer account identifier, "
            "transaction references, payment dates, "
            "amounts and supporting receipts."
        ),
        "supersedes": None,
    },
]



def normalize(text):
    return " ".join(text.split()).casefold()


def build_rule_registry(documents, annotations):
    documents_by_id = {}

    for doc in documents:
        doc_id = doc.metadata.declared_document_id

        if doc_id is None:
            continue

        if doc_id in documents_by_id:
            raise ValueError(
                f"Ambiguous document ID: {doc_id}"
            )

        documents_by_id[doc_id] = doc

    records = []

    for annotation in annotations:
        doc = documents_by_id[
            annotation["document_id"]
        ]

        text, _ = flatten_document(doc)

        if normalize(annotation["evidence"]) not in normalize(text):
            raise ValueError(
                f"Evidence not found: "
                f"{annotation['record_id']}"
            )

        effective_date = doc.metadata.effective_date

        if effective_date is None:
            raise ValueError(
                "Policy requires an effective date"
            )

        records.append({
            **annotation,
            "effective_date": str(effective_date),
            "source_path": str(doc.source_path),
            "revision_id": doc.revision_id,
        })

    return records

def resolve_rule(records, rule_key, as_of):
    as_of = date.fromisoformat(as_of)

    eligible = [
        record
        for record in records
        if record["rule_key"] == rule_key
        and date.fromisoformat(
            record["effective_date"]
        ) <= as_of
    ]

    superseded_ids = {
        record["supersedes"]
        for record in eligible
        if record["supersedes"] is not None
    }

    active = [
        record
        for record in eligible
        if record["record_id"] not in superseded_ids
    ]

    if not active:
        return {
            "status": "not_found",
            "rule_key": rule_key,
        }

    if len(active) > 1:
        return {
            "status": "unresolved",
            "candidates": active,
        }

    return {
        "status": "resolved",
        **active[0],
    }


def main():
    documents = load_documents()

    document_registry = build_document_registry(
        documents
    )

    rule_registry = build_rule_registry(
        documents,
        RULE_ANNOTATIONS,
    )

    for filename, records in [
        ("document_registry.json", document_registry),
        ("policy_rule_registry.json", rule_registry),
    ]:
        path = BASE_DIR / filename

        path.write_text(
            json.dumps(
                records,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        print(f"Registry: {path}")

    print("\nDocuments:", len(document_registry))
    print("Policy records:", len(rule_registry))

    for as_of in [
        "2026-09-15",
        "2026-11-15",
        "2026-12-15",
    ]:
        print(f"\n=== AS OF {as_of} ===")

        for rule_key in [
            "duplicate_payment_escalation",
            "duplicate_payment_evidence",
        ]:
            result = resolve_rule(
                rule_registry,
                rule_key,
                as_of,
            )

            print("\nRule:", rule_key)
            print("Status:", result["status"])
            print("Value:", result.get("value"))
            print("Source:", result.get("source_path"))


if __name__ == "__main__":
    main()

    