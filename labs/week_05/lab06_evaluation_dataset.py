import json
import hashlib
import re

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

PDF = "billing_procedure_v1.pdf"
NOTICE = "billing_policy_update.txt"
HTML = "internet_faq.html"
MAU = "mau_governance.md"

QUESTIONS = [
    {
        "question_id": "Q01",
        "question": (
            "Where should confirmed duplicate payments "
            "be escalated, and when did the updated "
            "rule become effective?"
        ),
        "question_type": "single_document",
        "reasoning_type": "fact_lookup",
        "answerable": True,
        "reference_answer": (
            "Payment Resolution Desk, "
            "effective 1 December 2026."
        ),
        "evidence": [
            (NOTICE, "Effective date: 2026-12-01"),
            (
                NOTICE,
                "Confirmed duplicate payments must now "
                "be escalated to the Payment Resolution "
                "Desk instead of Billing Operations."
            ),
        ],
    },
    {
        "question_id": "Q02",
        "question": (
            "Which team handled confirmed duplicate "
            "payments on 15 November 2026?"
        ),
        "question_type": "multi_document",
        "reasoning_type": "temporal",
        "answerable": True,
        "reference_answer": "Billing Operations.",
        "evidence": [
            (PDF, "Effective date: 2026-10-01"),
            (
                PDF,
                "Successful duplicate | "
                "Refer to Billing Operations"
            ),
            (NOTICE, "Effective date: 2026-12-01"),
            (
                NOTICE,
                "This notice updates section 3 of "
                "KB-BILL-001 version 1.0."
            ),
        ],
    },
    {
        "question_id": "Q03",
        "question": (
            "As of 15 December 2026, what evidence "
            "is required for duplicate payments and "
            "where should confirmed duplicates "
            "be escalated?"
        ),
        "question_type": "multi_document",
        "reasoning_type": "cross_document",
        "answerable": True,
        "reference_answer": (
            "Collect the customer account identifier, "
            "transaction references, payment dates, "
            "amounts and supporting receipts. Escalate "
            "confirmed duplicates to the Payment "
            "Resolution Desk."
        ),
        "evidence": [
            (
                PDF,
                "Collect the customer account identifier, "
                "transaction references, payment dates, "
                "amounts and supporting receipts."
            ),
            (NOTICE, "Effective date: 2026-12-01"),
            (
                NOTICE,
                "Confirmed duplicate payments must now "
                "be escalated to the Payment Resolution "
                "Desk instead of Billing Operations."
            ),
            (
                NOTICE,
                "All other requirements remain unchanged."
            ),
        ],
    },
    {
        "question_id": "Q04",
        "question": (
            "How do current and previous MAU reconcile?"
        ),
        "question_type": "single_document",
        "reasoning_type": "multi_evidence",
        "answerable": True,
        "reference_answer": (
            "Current MAU equals retained plus gained "
            "users. Previous MAU equals retained plus "
            "lost users."
        ),
        "evidence": [
            (
                MAU,
                "Current MAU consists of retained "
                "and gained users."
            ),
            (
                MAU,
                "Previous MAU consists of retained "
                "and lost users."
            ),
        ],
    },
    {
        "question_id": "Q05",
        "question": (
            "Apa yang harus dilakukan jika internet "
            "rumah tidak dapat digunakan?"
        ),
        "question_type": "single_document",
        "reasoning_type": "multi_evidence",
        "answerable": True,
        "reference_answer": (
            "Periksa lampu indikator router, "
            "nyalakan ulang router dan periksa koneksi."
        ),
        "evidence": [
            (
                HTML,
                "Periksa apakah lampu indikator "
                "router menyala."
            ),
            (
                HTML,
                "Nyalakan ulang router dan "
                "periksa koneksi."
            ),
        ],
    },
    {
        "question_id": "Q06",
        "question": (
            "Which brand is Consumer App B mapped to?"
        ),
        "question_type": "single_document",
        "reasoning_type": "table_lookup",
        "answerable": True,
        "reference_answer": "Brand B.",
        "evidence": [
            (MAU, "Consumer App B | Brand B"),
        ],
    },
    {
        "question_id": "Q07",
        "question": (
            "What must be confirmed before making a "
            "refund commitment to the customer?"
        ),
        "question_type": "single_document",
        "reasoning_type": "fact_lookup",
        "answerable": True,
        "reference_answer": "Refund eligibility.",
        "evidence": [
            (
                PDF,
                "Refund eligibility must be confirmed "
                "before making a commitment to the "
                "customer."
            ),
        ],
    },
    {
        "question_id": "Q08",
        "question": (
            "How many hours does a pending payment "
            "take to settle?"
        ),
        "question_type": "unanswerable",
        "reasoning_type": "missing_detail",
        "answerable": False,
        "reference_answer": None,
        "unanswerable_reason": (
            "The document says to wait for settlement "
            "but does not specify a duration."
        ),
        "evidence": [],
    },
    {
        "question_id": "Q09",
        "question": (
            "What was the total MAU in November 2026?"
        ),
        "question_type": "unanswerable",
        "reasoning_type": "missing_numeric_value",
        "answerable": False,
        "reference_answer": None,
        "unanswerable_reason": (
            "MAU governance provides definitions, "
            "not actual monthly user counts."
        ),
        "evidence": [],
    },
    {
        "question_id": "Q10",
        "question": (
            "Above what refund amount is supervisor "
            "approval mandatory?"
        ),
        "question_type": "unanswerable",
        "reasoning_type": "missing_policy",
        "answerable": False,
        "reference_answer": None,
        "unanswerable_reason": (
            "The original four-document corpus does "
            "not specify this threshold."
        ),
        "evidence": [],
    },
]

def build_corpus_snapshot(documents):
    manifest = [
        {
            "source_path": str(doc.source_path),
            "revision_id": doc.revision_id,
            "content_sha256": doc.content_sha256,
        }
        for doc in documents
    ]

    manifest.sort(
        key=lambda item: item["source_path"]
    )

    fingerprint = hashlib.sha256(
        json.dumps(
            manifest,
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    return {
        "corpus_id": fingerprint,
        "documents": manifest,
    }

def build_dataset(documents, corpus_id):
    document_map = {
        str(doc.source_path): doc
        for doc in documents
    }

    dataset = []

    for question in QUESTIONS:
        annotations = []

        for source_path, evidence in question["evidence"]:

            document = document_map[source_path]

            text, _ = flatten_document(document)

            pattern = r"\s+".join(
                re.escape(word)
                for word in evidence.split()
            )

            match = re.search(pattern, text)

            if match is None:
                raise ValueError(
                    f"{question['question_id']}: "
                    f"Evidence not found in {source_path}"
                )

            annotations.append({
                "source_path": source_path,
                "revision_id": document.revision_id,
                "start_char": match.start(),
                "end_char": match.end(),
                "text": match.group(),
            })

        dataset.append({
            **question,
            "corpus_id": corpus_id,
            "label_status": "pending_human_review",
            "expected_action": (
                "answer"
                if question["answerable"]
                else "abstain"
            ),
            "evidence": annotations,
        })

    return dataset

def main():
    documents = load_documents()

    snapshot = build_corpus_snapshot(documents)

    dataset = build_dataset(
        documents,
        snapshot["corpus_id"],
    )

    snapshot_path = BASE_DIR / "corpus_snapshot.json"

    snapshot_path.write_text(
        json.dumps(snapshot, indent=2),
        encoding="utf-8",
    )

    dataset_path = BASE_DIR / "rag_eval_seed.jsonl"

    with dataset_path.open("w", encoding="utf-8") as f:
        for record in dataset:
            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                ) + "\n"
            )

    print("=== DATASET SUMMARY ===")
    print("Total:", len(dataset))

    for question_type in [
        "single_document",
        "multi_document",
        "unanswerable",
    ]:
        count = sum(
            row["question_type"] == question_type
            for row in dataset
        )

        print(question_type, ":", count)

    print(
        "Reference evidence passages:",
        sum(len(row["evidence"]) for row in dataset),
    )

    print("\nCorpus snapshot:", snapshot_path)
    print("Dataset:", dataset_path)


if __name__ == "__main__":
    main()

        