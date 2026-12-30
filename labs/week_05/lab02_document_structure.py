import hashlib
import json
from collections import defaultdict

from bs4 import BeautifulSoup
from markdown_it import MarkdownIt

from labs.week_05.lab01_ingest_documents import (
    BASE_DIR,
    RAW_DIR,
    normalize_text,
    ingest_file,
)

from labs.week_05.lab01_ingestion_quality import (
    CHALLENGE_DIR,
    CASES,
    evaluate_evidence,
)


OUTPUT_PATH = BASE_DIR / "structured_web_documents.jsonl"


def normalize_inline(text):
    return " ".join(normalize_text(text).split())


def extract_table(node):
    rows = []

    for row in node.find_all("tr"):

        # Exclude rows belonging to nested tables.
        if row.find_parent("table") is not node:
            continue

        cells = []

        for cell in row.find_all(
            ["th", "td"],
            recursive=False
        ):

            cells.append({
                "text": normalize_inline(
                    cell.get_text(" ", strip=True)
                ),
                "is_header": cell.name == "th",
                "rowspan": int(cell.get("rowspan", 1)),
                "colspan": int(cell.get("colspan", 1)),
            })

        rows.append(cells)

    text = "\n".join(
        " | ".join(cell["text"] for cell in row)
        for row in rows
    )

    return rows, text


def extract_structure(html):
    soup = BeautifulSoup(html, "html.parser")

    # Remove navigation and executable elements.
    # Deliberately preserve footer content.
    for tag in soup(["script", "style", "nav"]):
        tag.decompose()

    root = soup.body or soup

    # Maintain a separate heading hierarchy
    # for each document region.
    heading_stacks = defaultdict(list)

    blocks = []

    tags = [
        "h1", "h2", "h3", "h4", "h5", "h6",
        "p", "li", "table", "pre"
    ]

    for node in root.find_all(tags):

        # Prevent extracting table cells or list
        # paragraphs twice.
        if node.find_parent(["table", "li", "pre"]):
            continue

        region = next(
            (
                name for name in
                ["footer", "header", "aside", "main"]
                if node.find_parent(name)
            ),
            "body"
        )

        stack = heading_stacks[region]

        text = normalize_inline(
            node.get_text(" ", strip=True)
        )

        block = {
            "region": region,
            "page": None,
            "text": text,
        }

        if node.name in [
            "h1", "h2", "h3", "h4", "h5", "h6"
        ]:
            level = int(node.name[1])

            while stack and stack[-1][0] >= level:
                stack.pop()

            stack.append((level, text))

            block["type"] = "heading"
            block["heading_level"] = level

        elif node.name == "table":
            rows, table_text = extract_table(node)

            block["type"] = "table"
            block["rows"] = rows
            block["text"] = table_text

        elif node.name == "li":
            block["type"] = "list_item"

        elif node.name == "pre":
            block["type"] = "code"

            # Preserve internal code indentation.
            block["text"] = node.get_text().rstrip("\n")

        else:
            block["type"] = "paragraph"

        block["section_path"] = [
            heading for _, heading in stack
        ]

        if block["text"]:
            blocks.append(block)

    html_title = (
        soup.title.get_text(strip=True)
        if soup.title else None
    )

    title = next(
        (
            b["text"] for b in blocks
            if b["type"] == "heading"
            and b["heading_level"] == 1
        ),
        html_title
    )

    metadata = {
        "title": title,
        "html_title": html_title,
        "language": (
            soup.html.get("lang")
            if soup.html else None
        ),
    }

    return blocks, metadata


def build_structured_document(path, root):
    raw = path.read_bytes()

    relative_path = path.relative_to(root).as_posix()

    source_id = hashlib.sha256(
        relative_path.encode("utf-8")
    ).hexdigest()

    content_hash = hashlib.sha256(raw).hexdigest()

    if path.suffix.lower() == ".md":
        parser = MarkdownIt("commonmark").enable("table")
        html = parser.render(raw.decode("utf-8"))

    elif path.suffix.lower() == ".html":
        html = raw

    else:
        raise ValueError("Unsupported structured format")

    blocks, metadata = extract_structure(html)

    for i, block in enumerate(blocks, start=1):

        identifier = f"{source_id}:{content_hash}:{i}"

        block["block_id"] = hashlib.sha256(
            identifier.encode("utf-8")
        ).hexdigest()

        block["block_index"] = i

    return {
        "source_id": source_id,
        "source_path": relative_path,
        "content_sha256": content_hash,
        "format": path.suffix.lstrip(".").lower(),
        "metadata": metadata,
        "blocks": blocks,
    }


def main():
    documents = []

    for path in sorted(RAW_DIR.iterdir()):
        if path.suffix.lower() not in {".md", ".html"}:
            continue

        document = build_structured_document(
            path, RAW_DIR
        )

        documents.append(document)

        print(f"\n=== {path.name} ===")
        print("Metadata:", document["metadata"])

        for block in document["blocks"]:
            print(
                f"\nBlock {block['block_index']} "
                f"[{block['type']}]"
            )

            print("Section:", block["section_path"])
            print("Region:", block["region"])
            print("Text:", block["text"])

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for document in documents:
            f.write(
                json.dumps(
                    document, ensure_ascii=False
                ) + "\n"
            )

    # Repeat the previous footer-loss experiment.
    path = CHALLENGE_DIR / "policy_in_footer.html"

    baseline = ingest_file(path, CHALLENGE_DIR)

    improved = build_structured_document(
        path, CHALLENGE_DIR
    )

    expected = next(
        c["evidence"] for c in CASES
        if c["filename"] == path.name
    )

    old_found, _ = evaluate_evidence(
        baseline, expected
    )

    new_found, _ = evaluate_evidence(
        improved, expected
    )

    print("\n=== FOOTER EVIDENCE COMPARISON ===")
    print(f"Baseline: {old_found}/{len(expected)}")
    print(f"Improved: {new_found}/{len(expected)}")

    print(f"\nOutput: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
