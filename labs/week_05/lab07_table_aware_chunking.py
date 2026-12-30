import json
import re

from itertools import groupby

from labs.week_05.lab03_fixed_chunking import (
    flatten_document,
)

from labs.week_05.lab03_boundary_chunking import (
    build_chunks,
)

from labs.week_05.lab04_structure_chunking import (
    indexed_blocks,
    split_prose,
    enrich_chunks,
)

from labs.week_05.lab07_chunk_comparison import (
    BASE_DIR,
    load_real_documents,
    measure_chunks,
)

MAX_WORDS = 200


def tokenize(text):
    return re.findall(r"\S+", text)


def render_row(row):
    return " | ".join(
        cell.text or ""
        for cell in row
    )


def split_table(block, start, end, max_words):

    rows = [
        render_row(row)
        for row in block.rows
    ]

    # Verify that the reconstructed rows match
    # the original extracted table text.
    reconstructed = " ".join(rows)

    if tokenize(reconstructed) != tokenize(block.text):
        raise ValueError(
            f"Table row representation mismatch: "
            f"{block.block_id}"
        )

    # Only use explicitly identified header rows.
    header_rows = []

    for row in block.rows:
        if any(
            cell.is_header is True
            for cell in row
        ):
            header_rows.append(render_row(row))
        else:
            break

    header_text = "\n".join(header_rows)

    ranges = []
    metadata = {}

    cursor = start

    group_start = None
    group_end = None
    row_indices = []

    def save_range(left, right, indices, fragment=False):

        ranges.append((left, right))

        metadata[(left, right)] = {
            "table_block_id": block.block_id,
            "row_indices": list(indices),
            "row_fragment": fragment,
            "header_text": header_text,
            "header_verified_in_structure": (
                bool(header_rows)
            ),
            "first_row_candidate": rows[0],
        }

    for i, row in enumerate(rows):

        row_size = len(tokenize(row))

        if row_size == 0:
            continue

        row_start = cursor
        row_end = cursor + row_size

        # Handle a single oversized row.
        if row_size > max_words:

            if group_start is not None:
                save_range(
                    group_start,
                    group_end,
                    row_indices,
                )

                group_start = None
                row_indices = []

            # Fall back to fragments within this row.
            for left in range(
                row_start,
                row_end,
                max_words,
            ):
                right = min(
                    left + max_words,
                    row_end,
                )

                save_range(
                    left,
                    right,
                    [i],
                    fragment=True,
                )

        else:

            if group_start is None:
                group_start = row_start
                group_end = row_end
                row_indices = [i]

            elif row_end - group_start <= max_words:
                group_end = row_end
                row_indices.append(i)

            else:
                save_range(
                    group_start,
                    group_end,
                    row_indices,
                )

                group_start = row_start
                group_end = row_end
                row_indices = [i]

        cursor = row_end

    if group_start is not None:
        save_range(
            group_start,
            group_end,
            row_indices,
        )

    if cursor != end:
        raise ValueError("Incomplete table coverage")

    return ranges, metadata


def table_aware_ranges(document, max_words):

    text, _ = flatten_document(document)

    words = list(re.finditer(r"\S+", text))

    ranges = []
    table_metadata = {}

    groups = groupby(
        indexed_blocks(document),
        key=lambda item: (
            item[2].region,
            tuple(item[2].section_path),
        ),
    )

    for _, group in groups:

        prose_start = None
        prose_end = None

        for start, end, block in group:

            if block.type != "table":

                if prose_start is None:
                    prose_start = start

                prose_end = end
                continue

            if prose_start is not None:

                ranges.extend(
                    split_prose(
                        text,
                        words,
                        prose_start,
                        prose_end,
                        max_words,
                    )
                )

                prose_start = None

            if end - start <= max_words:
                ranges.append((start, end))

            else:
                table_ranges, metadata = split_table(
                    block,
                    start,
                    end,
                    max_words,
                )

                ranges.extend(table_ranges)
                table_metadata.update(metadata)

        if prose_start is not None:

            ranges.extend(
                split_prose(
                    text,
                    words,
                    prose_start,
                    prose_end,
                    max_words,
                )
            )

    # Verify complete and contiguous coverage.
    cursor = 0

    for start, end in ranges:

        if start != cursor:
            raise ValueError(
                "Noncontiguous chunk ranges"
            )

        if not 0 < end - start <= max_words:
            raise ValueError(
                "Invalid chunk length"
            )

        cursor = end

    if cursor != len(words):
        raise ValueError(
            "Incomplete source coverage"
        )

    return ranges, table_metadata


def chunk_document(document):

    ranges, table_metadata = table_aware_ranges(
        document,
        MAX_WORDS,
    )

    chunks = build_chunks(
        document=document,
        max_words=MAX_WORDS,
        strategy="table_aware",
        ranges=ranges,
    )

    chunks = enrich_chunks(chunks)

    if len(chunks) != len(ranges):
        raise ValueError(
            "Chunk-to-range alignment mismatch"
        )

    for chunk, word_range in zip(chunks, ranges):

        chunk["context_text"] = chunk["text"]

        metadata = table_metadata.get(word_range)

        if metadata is None:
            continue

        chunk["table_metadata"] = metadata

        header = metadata["header_text"]

        if header and (
            " ".join(header.split())
            not in " ".join(chunk["text"].split())
        ):

            prefix = f"Table headers:\n{header}\n\n"

            chunk["context_text"] = (
                prefix + chunk["text"]
            )

            chunk["embedding_text"] = (
                prefix + chunk["embedding_text"]
            )

    return chunks


def main():

    documents = load_real_documents()

    all_chunks = []
    errors = []

    processed = 0
    table_chunks = 0
    row_fragments = 0
    unverified_headers = 0

    for document in documents:

        if document.status not in {"ok", "partial"}:
            continue

        try:

            chunks = chunk_document(document)

            metrics = measure_chunks(
                document,
                chunks,
            )

            for chunk in chunks:

                metadata = chunk.get("table_metadata")

                if metadata is not None:
                    table_chunks += 1

                    row_fragments += int(
                        metadata["row_fragment"]
                    )

                    unverified_headers += int(
                        not metadata["header_verified_in_structure"]
                    )

            processed += 1
            all_chunks.extend(chunks)

            print(
                document.source_path,
                f"Chunks={len(chunks)}",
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
        / "chunks_table_aware_200.jsonl"
    )

    with output.open("w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(
                json.dumps(
                    chunk,
                    ensure_ascii=False,
                ) + "\n"
            )

    print("\n=== TABLE-AWARE SUMMARY ===")
    print("Documents processed:", processed)
    print("Total chunks:", len(all_chunks))
    print("Oversized-table chunks:", table_chunks)
    print("Oversized-row fragments:", row_fragments)
    print("Chunks with unverified headers:",
          unverified_headers)
    print("Errors:", len(errors))
    print("Output:", output)

    report_path = (
        BASE_DIR / "table_aware_report.json"
    )

    report_path.write_text(
        json.dumps({
            "documents_processed": processed,
            "chunks": len(all_chunks),
            "table_chunks": table_chunks,
            "row_fragments": row_fragments,
            "unverified_header_chunks": unverified_headers,
            "errors": errors,
        }, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

    