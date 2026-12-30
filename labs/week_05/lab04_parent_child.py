import hashlib
import json
import re

from itertools import groupby

from labs.week_05.lab03_fixed_chunking import (
    load_documents,
    flatten_document,
)

from labs.week_05.lab01_ingest_documents import BASE_DIR


INPUT_PATH = BASE_DIR / "chunks_structure_35.jsonl"

PARENT_PATH = BASE_DIR / "parents_structure_100.jsonl"

CHILD_PATH = BASE_DIR / "children_structure_35.jsonl"

MAX_PARENT_WORDS = 100

def create_parent(document, children, source_text):

    first = children[0]
    last = children[-1]

    start = first["start_char"]
    end = last["end_char"]

    identity = (
        f"{document.revision_id}:"
        f"parent-v1:{start}:{end}"
    )

    parent_id = hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()

    return {
        "parent_id": parent_id,
        "source_id": document.source_id,
        "revision_id": document.revision_id,
        "source_path": document.source_path,

        "section_paths": first["section_paths"],

        "start_word": first["start_word"],
        "end_word": last["end_word"],

        "word_count": (
            last["end_word"]
            - first["start_word"]
        ),

        "pages": sorted({
            p for child in children
            for p in child["pages"]
        }),

        "child_ids": [
            child["chunk_id"]
            for child in children
        ],

        "text": source_text[start:end],
    }

def group_into_parents(document, chunks):

    source_text, _ = flatten_document(document)

    chunks = sorted(
        chunks,
        key=lambda c: c["start_word"]
    )

    block_map = {
        block.block_id: block
        for block in document.blocks
    }

    # Validate source coverage and chunk provenance.
    cursor = 0

    for chunk in chunks:

        if chunk["start_word"] != cursor:
            raise ValueError("Noncontiguous source chunks")

        original = source_text[
            chunk["start_char"]:
            chunk["end_char"]
        ]

        if original != chunk["text"]:
            raise ValueError("Chunk text mismatch")

        cursor = chunk["end_word"]

    if cursor != len(re.findall(r"\S+", source_text)):
        raise ValueError("Incomplete source coverage")

    def section_key(chunk):

        paths = tuple(
            tuple(path)
            for path in chunk["section_paths"]
        )

        regions = tuple(sorted({
            block_map[block_id].region
            for block_id in chunk["block_ids"]
        }))

        return paths, regions

    parent_groups = []

    for _, group in groupby(
        chunks,
        key=section_key
    ):

        pending = []

        for child in group:

            if child["word_count"] > MAX_PARENT_WORDS:
                raise ValueError("Oversized child")

            if pending:

                combined_size = (
                    child["end_word"]
                    - pending[0]["start_word"]
                )

                if combined_size > MAX_PARENT_WORDS:
                    parent_groups.append(pending)
                    pending = []

            pending.append(child)

        if pending:
            parent_groups.append(pending)

    return parent_groups

def attach_parent(document, children, parent):

    block_map = {
        block.block_id: block
        for block in document.blocks
    }

    result = []

    for child in children:

        child = dict(child)

        referenced_blocks = [
            block_map[block_id]
            for block_id in child["block_ids"]
        ]

        heading_only = all(
            block.type == "heading"
            for block in referenced_blocks
        )

        child["parent_id"] = parent["parent_id"]
        child["indexable"] = not heading_only

        result.append(child)

    return result

def write_jsonl(path, records):

    with path.open("w", encoding="utf-8") as f:

        for record in records:
            f.write(
                json.dumps(record, ensure_ascii=False)
                + "\n"
            )


def main():

    documents = load_documents()

    with INPUT_PATH.open(encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]

    parents = []
    children = []

    for document in documents:

        document_chunks = [
            chunk for chunk in chunks
            if chunk["revision_id"] == document.revision_id
        ]

        source_text, _ = flatten_document(document)

        groups = group_into_parents(
            document,
            document_chunks
        )

        for group in groups:

            parent = create_parent(
                document,
                group,
                source_text
            )

            parents.append(parent)

            children.extend(
                attach_parent(
                    document,
                    group,
                    parent
                )
            )

        print(
            document.source_path,
            "Parents:", len(groups),
            "Children:", len(document_chunks)
        )

    if len(children) != len(chunks):
        raise ValueError("Missing child records")

    write_jsonl(PARENT_PATH, parents)
    write_jsonl(CHILD_PATH, children)

    print("\n=== PARENT-CHILD SUMMARY ===")
    print("Parents:", len(parents))
    print("Children:", len(children))

    print(
        "Searchable children:",
        sum(c["indexable"] for c in children)
    )

    print("Parent dataset:", PARENT_PATH)
    print("Child dataset:", CHILD_PATH)


if __name__ == "__main__":
    main()

    