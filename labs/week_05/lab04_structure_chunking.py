import json
import re
from itertools import groupby

from labs.week_05.lab03_fixed_chunking import (
    load_documents,
    flatten_document,
)

from labs.week_05.lab03_boundary_chunking import (
    get_chunk_ranges,
    build_chunks,
)

from labs.week_05.lab03_chunking_quality import (
    evaluate,
)

from labs.week_05.lab01_ingest_documents import BASE_DIR

def indexed_blocks(document):
    cursor = 0

    for block in document.blocks:
        size = len(re.findall(r"\S+", block.text))

        start = cursor
        end = cursor + size

        yield start, end, block

        cursor = end

def split_prose(text, words, start, end, max_words):

    local_text = text[
        words[start].start():
        words[end - 1].end()
    ]

    local_ranges = get_chunk_ranges(
        local_text,
        max_words,
        strategy="sentence"
    )

    return [
        (start + left, start + right)
        for left, right in local_ranges
    ]

def structure_ranges(document, max_words):

    if max_words <= 0:
        raise ValueError("Invalid maximum chunk size")

    text, _ = flatten_document(document)

    words = list(re.finditer(r"\S+", text))

    ranges = []

    groups = groupby(
        indexed_blocks(document),
        key=lambda item: (
            item[2].region,
            tuple(item[2].section_path)
        )
    )

    for _, group in groups:

        prose_start = None
        prose_end = None

        for start, end, block in group:

            if block.type == "table":

                if prose_start is not None:
                    ranges.extend(
                        split_prose(
                            text, words,
                            prose_start, prose_end,
                            max_words
                        )
                    )

                    prose_start = None

                if end - start > max_words:
                    raise ValueError(
                        "Oversized table requires "
                        "specialized table splitting"
                    )

                ranges.append((start, end))

            else:

                if prose_start is None:
                    prose_start = start

                prose_end = end

        if prose_start is not None:
            ranges.extend(
                split_prose(
                    text, words,
                    prose_start, prose_end,
                    max_words
                )
            )

    # Verify that every word is covered exactly once.
    cursor = 0

    for start, end in ranges:
        if start != cursor:
            raise ValueError("Noncontiguous chunks")

        if not 0 < end - start <= max_words:
            raise ValueError("Invalid chunk length")

        cursor = end

    if cursor != len(words):
        raise ValueError("Incomplete document coverage")

    return ranges

def enrich_chunks(chunks):

    for chunk in chunks:

        section = " > ".join(
            chunk["section_paths"][0]
        ) if chunk["section_paths"] else ""

        chunk["embedding_text"] = (
            f"{section}\n{chunk['text']}"
            if section
            else chunk["text"]
        )

    return chunks

def main():

    documents = load_documents()

    all_chunks = []
    source_texts = {}

    for document in documents:

        source_texts[document.source_path] = (
            flatten_document(document)[0]
        )

        ranges = structure_ranges(
            document,
            max_words=35
        )

        chunks = build_chunks(
            document,
            max_words=35,
            strategy="structure",
            ranges=ranges
        )

        chunks = enrich_chunks(chunks)

        all_chunks.extend(chunks)

        print(
            document.source_path,
            "Chunks:", len(chunks)
        )

    output = BASE_DIR / "chunks_structure_35.jsonl"

    with output.open("w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(
                json.dumps(chunk, ensure_ascii=False)
                + "\n"
            )

    print(f"\nTotal chunks: {len(all_chunks)}")
    print(f"Output: {output}")

    evaluate(all_chunks, source_texts)


if __name__ == "__main__":
    main()