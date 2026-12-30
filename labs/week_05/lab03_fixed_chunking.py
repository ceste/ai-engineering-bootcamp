
import hashlib
import json
import re

from labs.week_05.lab02_document_schema import Document

from labs.week_05.lab02_unified_documents import (
    OUTPUT_PATH,
)

from labs.week_05.lab01_ingest_documents import BASE_DIR


def flatten_document(document):
    parts = []
    spans = []
    cursor = 0

    for block in document.blocks:

        if parts:
            cursor += 2

        start = cursor
        cursor += len(block.text)

        spans.append({
            "start": start,
            "end": cursor,
            "block_id": block.block_id,
            "page": block.page,
            "section_path": block.section_path,
        })

        parts.append(block.text)

    return "\n\n".join(parts), spans


def fixed_chunk(document, chunk_size, overlap=0):

    if not 0 <= overlap < chunk_size:
        raise ValueError("Invalid size or overlap")

    text, spans = flatten_document(document)

    words = list(re.finditer(r"\S+", text))

    chunks = []

    stride = chunk_size - overlap

    start = 0

    while start < len(words):

        end = min(
            start + chunk_size,
            len(words)
        )

        char_start = words[start].start()
        char_end = words[end - 1].end()

        chunk_text = text[char_start:char_end]

        # Identify source blocks intersecting this chunk.
        matching_blocks = [
            span for span in spans
            if span["start"] < char_end
            and span["end"] > char_start
        ]

        pages = sorted({
            span["page"]
            for span in matching_blocks
            if span["page"] is not None
        })

        section_paths = list(dict.fromkeys(
            tuple(span["section_path"])
            for span in matching_blocks
        ))

        identity = (
            f"{document.revision_id}:"
            f"{chunk_size}:{overlap}:"
            f"{start}:{end}:{chunk_text}"
        )

        chunk_id = hashlib.sha256(
            identity.encode("utf-8")
        ).hexdigest()

        chunks.append({
            "chunk_id": chunk_id,
            "source_id": document.source_id,
            "revision_id": document.revision_id,
            "source_path": document.source_path,

            "declared_document_id": (
                document.metadata.declared_document_id
            ),

            "strategy": "fixed",
            "chunk_size": chunk_size,
            "overlap": overlap,

            "start_word": start,
            "end_word": end,
            "start_char": char_start,
            "end_char": char_end,

            "word_count": end - start,

            "pages": pages,

            "block_ids": [
                span["block_id"]
                for span in matching_blocks
            ],

            "section_paths": [
                list(path)
                for path in section_paths
            ],

            "text": chunk_text,
        })

        if end == len(words):
            break

        start += stride

    return chunks


def load_documents():
    with OUTPUT_PATH.open(encoding="utf-8") as f:
        documents = [
            Document.model_validate_json(line)
            for line in f
        ]

    for document in documents:
        if document.status != "ok":
            raise ValueError(
                f"Invalid status: {document.source_path}"
            )

    return documents


def main():
    documents = load_documents()

    for chunk_size, overlap in [
        (35, 0),
        (35, 10),
    ]:

        chunks = []

        for document in documents:
            chunks.extend(
                fixed_chunk(
                    document,
                    chunk_size,
                    overlap
                )
            )

        output = BASE_DIR / (
            f"chunks_fixed_{chunk_size}_{overlap}.jsonl"
        )

        with output.open("w", encoding="utf-8") as f:
            for chunk in chunks:
                f.write(
                    json.dumps(
                        chunk,
                        ensure_ascii=False
                    ) + "\n"
                )

        original_words = sum(
            len(re.findall(
                r"\S+",
                flatten_document(document)[0]
            ))
            for document in documents
        )

        indexed_words = sum(
            c["word_count"] for c in chunks
        )

        print("\n=== CHUNKING SUMMARY ===")
        print(f"Chunk size: {chunk_size}")
        print(f"Overlap: {overlap}")
        print(f"Documents: {len(documents)}")
        print(f"Chunks: {len(chunks)}")
        print(f"Original words: {original_words}")
        print(f"Indexed words: {indexed_words}")

        print(
            f"Expansion ratio: "
            f"{indexed_words / original_words:.3f}x"
        )

        print(f"Output: {output}")


if __name__ == "__main__":
    main()
