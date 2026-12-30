import hashlib
import json
import re

from pathlib import Path
from uuid import uuid4

from labs.week_05.lab03_fixed_chunking import (
    load_documents,
    flatten_document,
)

from labs.week_05.lab04_parent_child_retrieval import (
    BENCHMARK,
    load_jsonl,
)

BASE_DIR = (
    Path(__file__).resolve().parent
    / "data"
    / "document_engineering"
)

RAW_DIR = BASE_DIR / "raw"

def find_evidence(text, evidence):
    pattern = r"\s+".join(
        re.escape(word)
        for word in evidence.split()
    )

    return re.search(pattern, text)

def build_citation(
    document,
    child,
    parent,
    evidence,
):
    source_text, _ = flatten_document(document)

    # Validate the document revision.
    if child["revision_id"] != document.revision_id:
        raise ValueError("Child revision mismatch")

    if parent["revision_id"] != document.revision_id:
        raise ValueError("Parent revision mismatch")

    if child["parent_id"] != parent["parent_id"]:
        raise ValueError("Parent-child link mismatch")

    # Validate the chunk offsets.
    start = child["start_char"]
    end = child["end_char"]

    if not 0 <= start < end <= len(source_text):
        raise ValueError("Invalid chunk offsets")

    recovered_text = source_text[start:end]

    if recovered_text.strip() != child["text"].strip():
        raise ValueError("Chunk content mismatch")

    # Validate that the parent contains the child.
    if find_evidence(
        parent["text"],
        recovered_text,
    ) is None:
        raise ValueError("Child text not found in parent")

    # Locate the supporting evidence.
    match = find_evidence(
        recovered_text,
        evidence,
    )

    if match is None:
        raise ValueError("Supporting evidence not found")

    evidence_start = start + match.start()
    evidence_end = start + match.end()

    # Verify that the original file is unchanged.
    source_path = RAW_DIR / str(document.source_path)

    actual_hash = hashlib.sha256(
        source_path.read_bytes()
    ).hexdigest()

    if actual_hash != document.content_sha256:
        raise ValueError("Source file has changed")

    return {
        "citation_id": str(uuid4()),
        "source_id": document.source_id,
        "source_path": str(document.source_path),
        "revision_id": document.revision_id,
        "content_sha256": document.content_sha256,
        "chunk_id": child["chunk_id"],
        "parent_id": parent["parent_id"],
        "pages": child.get("pages", []),
        "block_ids": child.get("block_ids", []),
        "evidence_start_char": evidence_start,
        "evidence_end_char": evidence_end,
        "evidence": source_text[
            evidence_start:evidence_end
        ],
        "provenance_valid": True,
    }

def main():
    documents = {
        doc.revision_id: doc
        for doc in load_documents()
    }

    parents = {
        p["parent_id"]: p
        for p in load_jsonl(
            BASE_DIR / "parents_structure_100.jsonl"
        )
    }

    children = [
        c for c in load_jsonl(
            BASE_DIR / "children_structure_35.jsonl"
        )
        if c["indexable"]
    ]

    trace_id = str(uuid4())

    citations = []

    # Existing multi-document benchmark question.
    expected_evidence = BENCHMARK[2]["evidence"]

    for source_path, evidence in expected_evidence:

        candidates = [
            child
            for child in children
            if child["source_path"] == source_path
            and find_evidence(
                child["text"],
                evidence,
            )
        ]

        if not candidates:
            raise ValueError(
                f"No evidence chunk: {source_path}"
            )

        child = candidates[0]

        document = documents[
            child["revision_id"]
        ]

        parent = parents[
            child["parent_id"]
        ]

        citation = build_citation(
            document,
            child,
            parent,
            evidence,
        )

        citations.append(citation)

        print("\n=== CITATION ===")
        print("Source:", citation["source_path"])
        print("Pages:", citation["pages"])
        print("Evidence:", citation["evidence"])
        print(
            "Provenance valid:",
            citation["provenance_valid"],
        )

    report = {
        "trace_id": trace_id,
        "selection_method": "annotated_evidence_lookup",
        "question": (
            "What evidence is required for duplicate "
            "payments and where should confirmed "
            "duplicates be escalated?"
        ),
        "citations": citations,
    }

    output = BASE_DIR / "provenance_report.json"

    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n=== PROVENANCE SUMMARY ===")
    print("Trace ID:", trace_id)
    print("Citations:", len(citations))
    print("Report:", output)


if __name__ == "__main__":
    main()

        