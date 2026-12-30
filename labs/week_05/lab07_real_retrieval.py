import hashlib
import json

import numpy as np

from labs.week_05.lab03_fixed_chunking import (
    flatten_document,
)

from labs.week_05.lab04_parent_child_retrieval import (
    embed,
)

from labs.week_05.lab07_chunk_comparison import (
    BASE_DIR,
    load_real_documents,
)

MAX_PARENT_WORDS = 600
BATCH_SIZE = 32
TOP_K = 3


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                ) + "\n"
            )


def normalize(text):
    return " ".join(
        text.replace("`", "").split()
    ).casefold()


def group_key(child):
    table = child.get("table_metadata", {})

    return (
        json.dumps(child["section_paths"]),
        table.get("table_block_id"),
    )


def create_parents(documents, children):

    parents = []
    updated_children = []

    for document in documents:

        source_text, _ = flatten_document(document)

        local_children = sorted(
            [
                dict(child)
                for child in children
                if child["revision_id"]
                == document.revision_id
            ],
            key=lambda child: child["start_char"],
        )

        block_types = {
            block.block_id: block.type
            for block in document.blocks
        }

        group = []

        def save_parent(group):

            start = group[0]["start_char"]
            end = group[-1]["end_char"]

            parent_text = source_text[start:end]

            parent_id = hashlib.sha256(
                (
                    f"{document.revision_id}:"
                    f"{start}:{end}"
                ).encode()
            ).hexdigest()

            context_text = parent_text

            header = group[0].get(
                "table_metadata", {}
            ).get("header_text", "")

            if header and normalize(header) not in normalize(
                parent_text
            ):
                context_text = (
                    f"Table headers:\n{header}\n\n"
                    + parent_text
                )

            parent = {
                "parent_id": parent_id,
                "revision_id": document.revision_id,
                "source_path": document.source_path,
                "start_char": start,
                "end_char": end,
                "text": parent_text,
                "context_text": context_text,
                "child_ids": [
                    c["chunk_id"]
                    for c in group
                ],
            }

            parents.append(parent)

            for child in group:

                types = [
                    block_types.get(block_id)
                    for block_id in child.get(
                        "block_ids", []
                    )
                ]

                heading_only = (
                    bool(types)
                    and all(
                        t == "heading"
                        for t in types
                    )
                )

                child["parent_id"] = parent_id
                child["indexable"] = not heading_only

                updated_children.append(child)

        for child in local_children:

            if not group:
                group = [child]
                continue

            prospective_text = source_text[
                group[0]["start_char"]:
                child["end_char"]
            ]

            same_group = (
                group_key(group[-1])
                == group_key(child)
            )

            fits = (
                len(prospective_text.split())
                <= MAX_PARENT_WORDS
            )

            if same_group and fits:
                group.append(child)

            else:
                save_parent(group)
                group = [child]

        if group:
            save_parent(group)

    return parents, updated_children


def embed_in_batches(texts, prefix):

    batches = []

    for start in range(
        0, len(texts), BATCH_SIZE
    ):
        batch = texts[
            start:start + BATCH_SIZE
        ]

        vectors = embed(batch, prefix)

        batches.append(vectors)

        print(
            f"Embedded "
            f"{min(start + BATCH_SIZE, len(texts))}"
            f"/{len(texts)}"
        )

    return np.vstack(batches)


BENCHMARK = [
    {
        "id": "Q01",
        "question": (
            "How does RFC 8259 describe JSON "
            "as a data interchange format?"
        ),
        "evidence": [
            (
                "rfc8259_json.txt",
                "language-independent data interchange format",
            ),
        ],
    },
    {
        "id": "Q02",
        "question": (
            "Which earlier specification "
            "does RFC 9457 replace?"
        ),
        "evidence": [
            (
                "rfc9457_problem_details.txt",
                "This document obsoletes RFC 7807",
            ),
        ],
    },
    {
        "id": "Q03",
        "question": (
            "What are the four functions of "
            "the NIST AI RMF Core?"
        ),
        "evidence": [
            (
                "nist_rmf_core.html",
                "govern, map, measure, and manage",
            ),
        ],
    },
    {
        "id": "Q04",
        "question": (
            "In Ragas, what does faithfulness "
            "compare a response against, and what "
            "does factual correctness compare it against?"
        ),
        "evidence": [
            (
                "ragas_faithfulness.md",
                "response is with the retrieved context",
            ),
            (
                "ragas_factual_correctness.md",
                "generated response with the reference",
            ),
        ],
    },
    {
        "id": "Q05",
        "question": (
            "In Ragas Context Recall, the reference "
            "is used as a proxy for what?"
        ),
        "evidence": [
            (
                "ragas_context_recall.md",
                "as a proxy to reference_contexts",
            ),
        ],
    },
]


def evaluate_context(contexts, evidence):

    found = []
    missing = []

    for source_path, quote in evidence:

        matched = any(
            item["source_path"] == source_path
            and normalize(quote) in normalize(
                item["text"]
            )
            for item in contexts
        )

        if matched:
            found.append(quote)
        else:
            missing.append(quote)

    return {
        "evidence_recall": (
            len(found) / len(evidence)
        ),
        "context_words": sum(
            len(
                item.get(
                    "context_text", item["text"]
                ).split()
            )
            for item in contexts
        ),
        "missing": missing,
    }


def main():

    documents = load_real_documents()

    children = load_jsonl(
        BASE_DIR / "chunks_table_aware_200.jsonl"
    )

    parents, children = create_parents(
        documents,
        children,
    )

    parent_map = {
        p["parent_id"]: p
        for p in parents
    }

    write_jsonl(
        BASE_DIR / "parents_real_600.jsonl",
        parents,
    )

    write_jsonl(
        BASE_DIR / "children_real_200.jsonl",
        children,
    )

    searchable = [
        c for c in children
        if c["indexable"]
    ]

    print("\n=== COLLECTION SUMMARY ===")
    print("Parents:", len(parents))
    print("Children:", len(children))
    print("Searchable children:", len(searchable))

    source_texts = {
        doc.source_path: normalize(
            flatten_document(doc)[0]
        )
        for doc in documents
    }

    valid_questions = []

    for question in BENCHMARK:

        valid = all(
            normalize(quote)
            in source_texts.get(source_path, "")
            for source_path, quote
            in question["evidence"]
        )

        if valid:
            valid_questions.append(question)

        else:
            print(
                "MISSING BENCHMARK ANCHOR:",
                question["id"],
            )

    if not valid_questions:
        raise ValueError(
            "No validated benchmark questions"
        )

    document_vectors = embed_in_batches(
        [
            child["embedding_text"]
            for child in searchable
        ],
        "search_document",
    )

    query_vectors = embed(
        [
            question["question"]
            for question in valid_questions
        ],
        "search_query",
    )

    report = []

    for question, vector in zip(
        valid_questions,
        query_vectors,
    ):

        scores = document_vectors @ vector

        indices = np.argsort(scores)[::-1][:TOP_K]

        selected = [
            searchable[int(i)]
            for i in indices
        ]

        expanded = list({
            child["parent_id"]: parent_map[
                child["parent_id"]
            ]
            for child in selected
        }.values())

        child_metrics = evaluate_context(
            selected,
            question["evidence"],
        )

        parent_metrics = evaluate_context(
            expanded,
            question["evidence"],
        )

        print(f'\n=== {question["id"]} ===')
        print(question["question"])

        for i in indices:
            print(
                searchable[int(i)]["source_path"],
                round(float(scores[i]), 4),
            )

        print("Child only:", child_metrics)
        print("Parent expansion:", parent_metrics)

        report.append({
            "question": question,
            "child_metrics": child_metrics,
            "parent_metrics": parent_metrics,
            "retrieved_chunk_ids": [
                child["chunk_id"]
                for child in selected
            ],
        })

    output = (
        BASE_DIR / "real_retrieval_report.json"
    )

    summary = {
        "requested_questions": len(BENCHMARK),
        "evaluated_questions": len(report),
        "child_evidence_recall": float(np.mean([
            row["child_metrics"]["evidence_recall"]
            for row in report
        ])),
        "parent_evidence_recall": float(np.mean([
            row["parent_metrics"]["evidence_recall"]
            for row in report
        ])),
    }

    output.write_text(
        json.dumps({
            "summary": summary,
            "results": report,
        }, indent=2),
        encoding="utf-8",
    )

    print("\n=== BENCHMARK SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("Report:", output)


if __name__ == "__main__":
    main()

    