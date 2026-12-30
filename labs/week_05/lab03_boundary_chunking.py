
import hashlib
import json
import re

from labs.week_05.lab03_fixed_chunking import (
    load_documents,
    flatten_document,
)

from labs.week_05.lab03_chunking_quality import (
    evaluate,
)

from labs.week_05.lab01_ingest_documents import BASE_DIR


def find_boundaries(text, words):

    paragraph = set()
    line = set()
    sentence = set()

    abbreviations = {
        "mr.", "mrs.", "dr.", "e.g.", "i.e.",
        "etc.", "no.", "pt.", "s.d."
    }

    for i in range(1, len(words)):

        previous = words[i - 1]
        current = words[i]

        gap = text[
            previous.end():current.start()
        ]

        if "\n\n" in gap:
            paragraph.add(i)

        if "\n" in gap:
            line.add(i)

        previous_word = previous.group()

        ends_sentence = re.search(
            r"""[.!?]["')\]]*$""",
            previous_word
        )

        numbered_heading = re.fullmatch(
            r"\d+\.",
            previous_word
        )

        if (
            ends_sentence
            and not numbered_heading
            and previous_word.casefold()
            not in abbreviations
        ):
            sentence.add(i)

    return {
        "paragraph": paragraph,
        "line": line,
        "sentence": sentence,
    }


def recursive_split(start, end, levels, max_words):

    # Stop recursion if the segment already fits.
    if end - start <= max_words:
        return [(start, end)]

    # No natural boundaries remaining.
    if not levels:
        return [
            (i, min(i + max_words, end))
            for i in range(start, end, max_words)
        ]

    boundaries = sorted(
        b for b in levels[0]
        if start < b < end
    )

    points = [start] + boundaries + [end]

    result = []

    for left, right in zip(
        points, points[1:]
    ):
        result.extend(
            recursive_split(
                left,
                right,
                levels[1:],
                max_words
            )
        )

    return result


def pack_segments(segments, max_words):

    if not segments:
        return []

    packed = []

    start, end = segments[0]

    for next_start, next_end in segments[1:]:

        if next_start != end:
            raise ValueError("Noncontiguous segments")

        if next_end - start <= max_words:
            end = next_end

        else:
            packed.append((start, end))
            start, end = next_start, next_end

    packed.append((start, end))

    return packed


def get_chunk_ranges(text, max_words, strategy):

    if max_words <= 0:
        raise ValueError("Invalid chunk size")

    words = list(re.finditer(r"\S+", text))

    if not words:
        return []

    boundaries = find_boundaries(text, words)

    if strategy == "recursive":
        levels = [
            boundaries["paragraph"],
            boundaries["line"],
            boundaries["sentence"],
        ]

    elif strategy == "sentence":
        levels = [
            boundaries["sentence"],
        ]

    else:
        raise ValueError("Unknown strategy")

    segments = recursive_split(
        0,
        len(words),
        levels,
        max_words
    )

    return pack_segments(
        segments,
        max_words
    )


# def build_chunks(document, max_words, strategy):
def build_chunks(
    document,
    max_words,
    strategy,
    ranges=None,
    config=None
):
    text, source_spans = flatten_document(document)

    words = list(re.finditer(r"\S+", text))

    # ranges = get_chunk_ranges(
    #     text,
    #     max_words,
    #     strategy
    # )

    if ranges is None:
        ranges = get_chunk_ranges(
            text,
            max_words,
            strategy
        )

    chunks = []

    for start, end in ranges:

        char_start = words[start].start()
        char_end = words[end - 1].end()

        chunk_text = text[char_start:char_end]

        matching = [
            span for span in source_spans
            if span["start"] < char_end
            and span["end"] > char_start
        ]

        identity = (
            f"{document.revision_id}:"
            f"{strategy}:{max_words}:"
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

            "strategy": strategy,
            "chunk_size": max_words,
            "overlap": 0,

            "start_word": start,
            "end_word": end,
            "start_char": char_start,
            "end_char": char_end,
            "word_count": end - start,

            "pages": sorted({
                span["page"]
                for span in matching
                if span["page"] is not None
            }),

            "block_ids": [
                span["block_id"]
                for span in matching
            ],

            "section_paths": [
                list(path)
                for path in dict.fromkeys(
                    tuple(span["section_path"])
                    for span in matching
                )
            ],

            "text": chunk_text,
        })

    return chunks


def main():
    documents = load_documents()

    source_texts = {
        doc.source_path: flatten_document(doc)[0]
        for doc in documents
    }

    original_words = sum(
        len(re.findall(r"\S+", text))
        for text in source_texts.values()
    )

    for strategy in ["recursive", "sentence"]:

        chunks = []

        for document in documents:
            chunks.extend(
                build_chunks(
                    document,
                    max_words=35,
                    strategy=strategy
                )
            )

        output = BASE_DIR / (
            f"chunks_{strategy}_35.jsonl"
        )

        with output.open("w", encoding="utf-8") as f:
            for chunk in chunks:
                f.write(
                    json.dumps(
                        chunk, ensure_ascii=False
                    ) + "\n"
                )

        indexed_words = sum(
            c["word_count"] for c in chunks
        )

        print(f"\n=== {strategy.upper()} ===")
        print(f"Chunks: {len(chunks)}")
        print(f"Original words: {original_words}")
        print(f"Indexed words: {indexed_words}")

        print(
            f"Expansion ratio: "
            f"{indexed_words / original_words:.3f}x"
        )

        print(f"Output: {output}")

        evaluate(chunks, source_texts)


if __name__ == "__main__":
    main()
