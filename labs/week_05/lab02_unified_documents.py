
import hashlib
import json
import re
from datetime import date

from labs.week_05.lab01_ingest_documents import (
    BASE_DIR,
    RAW_DIR,
    ingest_file,
)

from labs.week_05.lab02_document_structure import (
    build_structured_document,
)

from labs.week_05.lab02_pdf_extraction import (
    extract_pdf,
)

from labs.week_05.lab02_document_schema import (
    Document,
)


SCHEMA_VERSION = "1.0.0"

OUTPUT_PATH = BASE_DIR / "unified_documents.jsonl"


def make_hash(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def normalize_cells(rows):
    if rows is None:
        return None

    result = []

    for row in rows:
        cells = []

        for cell in row:

            if isinstance(cell, dict):
                cells.append({
                    "text": cell.get("text"),
                    "is_header": cell.get("is_header"),
                    "rowspan": cell.get("rowspan"),
                    "colspan": cell.get("colspan"),
                })

            else:
                # PDF table extraction does not reliably
                # identify header roles or cell spans.
                cells.append({
                    "text": cell,
                    "is_header": None,
                    "rowspan": None,
                    "colspan": None,
                })

        result.append(cells)

    return result


def canonicalize_blocks(record, title):
    result = []

    current_section = [title] if title else []

    identity = (
        record["source_id"]
        + ":"
        + record["content_sha256"]
        + ":unified-v1"
    )

    for i, source in enumerate(
        record["blocks"], start=1
    ):

        text = source["text"].strip()

        if not text:
            continue

        block_type = source.get("type", "paragraph")
        heading_level = source.get("heading_level")

        section_path = source.get(
            "section_path", []
        )

        # Simple heading recognition for our
        # single-column PDF test documents.
        if record["format"] == "pdf":

            if i == 1 and text == title:
                block_type = "heading"
                heading_level = 1

            elif (
                block_type == "text_line"
                and re.match(r"^\d+\.\s+", text)
            ):
                block_type = "heading"
                heading_level = 2

                current_section = (
                    [title, text] if title else [text]
                )

            section_path = current_section.copy()

        elif record["format"] == "txt":
            section_path = current_section.copy()

        result.append({
            "block_id": make_hash(f"{identity}:{i}"),
            "block_index": len(result) + 1,
            "type": block_type,
            "text": text,
            "page": source.get("page"),
            "section_path": section_path,
            "region": source.get("region", "body"),
            "method": source.get("method", "native"),
            "bbox": source.get("bbox"),
            "heading_level": heading_level,
            "rows": normalize_cells(
                source.get("rows")
            ),
        })

    return result


def extract_metadata(record, blocks, title, title_source):
    metadata = {
        "title": title,
        "title_source": title_source,
        "declared_document_id": None,
        "version": None,
        "effective_date": None,
        "language": record.get(
            "metadata", {}
        ).get("language"),
        "subject": None,
        "evidence": {},
    }

    patterns = {
        "declared_document_id":
            r"^Document ID:\s*([A-Za-z0-9_-]+)",

        "version":
            r"\bVersion:\s*(\d+(?:\.\d+)*)",

        "effective_date":
            r"^Effective date:\s*(\d{4}-\d{2}-\d{2})",

        "subject":
            r"^Subject:\s*(.+)$",
    }

    # Restrict metadata extraction to the
    # beginning of the document.
    inspected_lines = 0

    for block in blocks:

        if block["page"] and block["page"] > 1:
            break

        if (
            block["type"] == "heading"
            and block["heading_level"] != 1
        ):
            break

        for line in block["text"].splitlines():

            line = line.strip()

            if not line:
                continue

            inspected_lines += 1

            if inspected_lines > 12:
                return metadata

            for field, pattern in patterns.items():

                if metadata[field] is not None:
                    continue

                # Do not mistake quoted document
                # references for a declared version.
                if field == "version" and not re.match(
                    r"^(Document ID|Version):",
                    line,
                    flags=re.IGNORECASE
                ):
                    continue

                match = re.search(
                    pattern,
                    line,
                    flags=re.IGNORECASE
                )

                if not match:
                    continue

                value = match.group(1).strip()

                if field == "effective_date":
                    try:
                        date.fromisoformat(value)
                    except ValueError:
                        continue

                metadata[field] = value

                metadata["evidence"][field] = {
                    "block_id": block["block_id"],
                    "page": block["page"],
                    "quote": line,
                }

    return metadata


def ingest_and_unify(path, root):
    extension = path.suffix.lower()

    if extension == ".pdf":
        record = extract_pdf(path, root)

    elif extension in {".html", ".md"}:
        record = build_structured_document(
            path, root
        )

    elif extension == ".txt":
        record = ingest_file(path, root)

    else:
        raise ValueError("Unsupported format")

    title = record.get("metadata", {}).get("title")

    title_source = "structured_title" if title else None

    if not title:
        title = next(
            (
                line.strip()
                for block in record["blocks"]
                for line in block["text"].splitlines()
                if line.strip()
            ),
            None
        )

        if title:
            title_source = "first_nonempty_line"

    blocks = canonicalize_blocks(record, title)

    metadata = extract_metadata(
        record, blocks, title, title_source
    )

    document = {
        "schema_version": SCHEMA_VERSION,
        "source_id": record["source_id"],

        "revision_id": make_hash(
            record["source_id"]
            + ":"
            + record["content_sha256"]
        ),

        "source_path": record["source_path"],
        "content_sha256": record["content_sha256"],
        "format": record["format"],

        "status": record.get(
            "status", "ok" if blocks else "empty"
        ),

        "metadata": metadata,
        "blocks": blocks,
        "warnings": record.get("warnings", []),
    }

    # Strict schema validation.
    return Document.model_validate(document)


def main():
    documents = []

    for path in sorted(RAW_DIR.iterdir()):

        if path.suffix.lower() not in {
            ".pdf", ".html", ".md", ".txt"
        }:
            continue

        document = ingest_and_unify(path, RAW_DIR)

        documents.append(document)

        print(f"\n=== {document.source_path} ===")
        print("Status:", document.status)
        print("Blocks:", len(document.blocks))

        print(json.dumps(
            document.metadata.model_dump(),
            indent=2,
            ensure_ascii=False
        ))

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for document in documents:
            f.write(document.model_dump_json() + "\n")

    print(f"\nValidated documents: {len(documents)}")
    print(f"Output: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
