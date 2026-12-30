import json

from pathlib import Path
from statistics import mean

from labs.week_05.lab02_document_schema import (
    Document,
)

from labs.week_05.lab03_fixed_chunking import (
    fixed_chunk,
    flatten_document,
)

from labs.week_05.lab03_boundary_chunking import (
    build_chunks,
)

from labs.week_05.lab04_structure_chunking import (
    structure_ranges,
    enrich_chunks,
)

BASE_DIR = (
    Path(__file__).resolve().parent
    / "data"
    / "real_corpus"
)

CHUNK_SIZE = 200
OVERLAP = 40


def load_real_documents():
    path = BASE_DIR / "unified_documents.jsonl"

    with path.open(encoding="utf-8") as f:
        return [
            Document.model_validate_json(line)
            for line in f
            if line.strip()
        ]


def structural_chunk(document):
    ranges = structure_ranges(
        document,
        max_words=CHUNK_SIZE,
    )

    chunks = build_chunks(
        document=document,
        max_words=CHUNK_SIZE,
        strategy="structure",
        ranges=ranges,
    )

    enriched = enrich_chunks(chunks)

    return (
        enriched
        if enriched is not None
        else chunks
    )


def measure_chunks(document, chunks):
    source_text, _ = flatten_document(document)

    intervals = []
    sizes = []

    for chunk in chunks:
        start = chunk["start_char"]
        end = chunk["end_char"]

        if not 0 <= start < end <= len(source_text):
            raise ValueError("Invalid chunk offsets")

        recovered = source_text[start:end]

        if recovered.strip() != chunk["text"].strip():
            raise ValueError("Chunk content mismatch")

        intervals.append((start, end))

        sizes.append(len(chunk["text"].split()))

    # Merge overlapping regions.
    merged = []

    for start, end in sorted(intervals):

        if not merged or start > merged[-1][1]:
            merged.append([start, end])

        else:
            merged[-1][1] = max(
                merged[-1][1],
                end,
            )

    covered_chars = sum(
        sum(
            not ch.isspace()
            for ch in source_text[start:end]
        )
        for start, end in merged
    )

    total_chars = sum(
        not ch.isspace()
        for ch in source_text
    )

    return {
        "chunks": len(chunks),
        "average_words": mean(sizes) if sizes else 0,
        "max_words": max(sizes) if sizes else 0,
        "source_words": len(source_text.split()),
        "chunk_words": sum(sizes),
        "covered_chars": covered_chars,
        "total_chars": total_chars,
        "source_coverage": (
            covered_chars / total_chars
            if total_chars else None
        ),
    }


def main():
    documents = load_real_documents()

    strategies = {
        "fixed": lambda doc: fixed_chunk(
            doc,
            chunk_size=CHUNK_SIZE,
            overlap=OVERLAP,
        ),
        "structure": structural_chunk,
    }

    report = {}

    for strategy, function in strategies.items():

        all_chunks = []
        results = []
        errors = []

        print(f"\n=== {strategy.upper()} ===")

        for document in documents:

            if document.status not in {"ok", "partial"}:
                continue

            try:
                chunks = function(document)

                metrics = measure_chunks(
                    document,
                    chunks,
                )

                results.append({
                    "source_path": document.source_path,
                    **metrics,
                })

                all_chunks.extend(chunks)

                print(
                    document.source_path,
                    f"Chunks={metrics['chunks']}",
                    f"Coverage={metrics['source_coverage']:.2%}",
                )

            except Exception as exc:
                errors.append({
                    "source_path": document.source_path,
                    "error": str(exc),
                })

                print(
                    f"ERROR: {document.source_path}: {exc}"
                )

        output = (
            BASE_DIR
            / f"chunks_{strategy}_200.jsonl"
        )

        with output.open("w", encoding="utf-8") as f:
            for chunk in all_chunks:
                f.write(json.dumps(
                    chunk,
                    ensure_ascii=False,
                ) + "\n")

        total_chars = sum(
            r["total_chars"] for r in results
        )

        covered_chars = sum(
            r["covered_chars"] for r in results
        )

        source_words = sum(
            r["source_words"] for r in results
        )

        chunk_words = sum(
            r["chunk_words"] for r in results
        )

        summary = {
            "documents_processed": len(results),
            "total_chunks": len(all_chunks),
            "average_chunk_words": (
                chunk_words / len(all_chunks)
                if all_chunks else None
            ),
            "source_coverage": (
                covered_chars / total_chars
                if total_chars else None
            ),
            "word_multiplier": (
                chunk_words / source_words
                if source_words else None
            ),
            "errors": len(errors),
        }

        report[strategy] = {
            "summary": summary,
            "results": results,
            "errors": errors,
        }

        print("\nSUMMARY:")
        print(json.dumps(summary, indent=2))

    output = BASE_DIR / "chunk_comparison_report.json"

    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nReport:", output)


if __name__ == "__main__":
    main()