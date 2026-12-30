import hashlib
import json

from pathlib import Path
from collections import Counter

from labs.week_05.lab02_unified_documents import (
    ingest_and_unify,
)

from labs.week_05.lab02_document_schema import (
    Document,
)

BASE_DIR = (
    Path(__file__).resolve().parent
    / "data"
    / "real_corpus"
)

RAW_DIR = BASE_DIR / "raw"


def main():
    manifest = json.loads(
        (BASE_DIR / "source_manifest.json").read_text(
            encoding="utf-8"
        )
    )

    documents = []
    errors = []
    statuses = Counter()

    for filename, record in sorted(manifest.items()):

        path = RAW_DIR / filename

        try:
            actual_hash = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()

            if actual_hash != record["content_sha256"]:
                raise ValueError("Source hash mismatch")

            result = ingest_and_unify(
                path,
                RAW_DIR,
            )

            document = Document.model_validate(result)

            if document.content_sha256 != actual_hash:
                raise ValueError(
                    "Ingested content hash mismatch"
                )

            documents.append(document)
            statuses[document.status] += 1

            print(
                f"{filename:40s}",
                f"Status={document.status}",
                f"Blocks={len(document.blocks)}",
            )

            for warning in document.warnings:
                print("  WARNING:", warning)

        except Exception as exc:
            errors.append({
                "source_path": filename,
                "error": str(exc),
            })

            statuses["exception"] += 1

            print(f"ERROR: {filename}: {exc}")

    output = BASE_DIR / "unified_documents.jsonl"

    with output.open("w", encoding="utf-8") as f:
        for document in documents:
            f.write(
                document.model_dump_json() + "\n"
            )

    report = {
        "requested": len(manifest),
        "documents_written": len(documents),
        "statuses": dict(statuses),
        "errors": errors,
    }

    report_path = BASE_DIR / "ingestion_report.json"

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n=== INGESTION SUMMARY ===")
    print(json.dumps(report, indent=2))
    print("Output:", output)


if __name__ == "__main__":
    main()