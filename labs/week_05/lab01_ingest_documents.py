import hashlib
import io
import json
import unicodedata
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader


BASE_DIR = (
    Path(__file__).parent
    / "data/document_engineering"
)

RAW_DIR = BASE_DIR / "raw"
OUTPUT_PATH = BASE_DIR / "documents.jsonl"

SUPPORTED_FORMATS = {".pdf", ".html", ".md", ".txt"}


def normalize_text(text):
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    return text.strip()


def extract_pdf(raw):
    reader = PdfReader(io.BytesIO(raw))

    return [
        {
            "page": i,
            "text": normalize_text(
                page.extract_text() or ""
            )
        }
        for i, page in enumerate(
            reader.pages, start=1
        )
    ]


def extract_html(raw):
    soup = BeautifulSoup(raw, "html.parser")

    # Remove non-content elements.
    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()

    main = soup.find("main") or soup.body or soup

    return [{
        "page": None,
        "text": normalize_text(
            main.get_text(separator="\n", strip=True)
        )
    }]


def extract_text(raw):
    return [{
        "page": None,
        "text": normalize_text(
            raw.decode("utf-8")
        )
    }]


def extract_blocks(extension, raw):
    if extension == ".pdf":
        return extract_pdf(raw)

    if extension == ".html":
        return extract_html(raw)

    if extension in {".md", ".txt"}:
        return extract_text(raw)

    raise ValueError(
        f"Unsupported format: {extension}"
    )


def ingest_file(path, root):
    relative_path = path.relative_to(root).as_posix()

    record = {
        "source_id": hashlib.sha256(
            relative_path.encode("utf-8")
        ).hexdigest(),

        "source_path": relative_path,
        "format": path.suffix.lower().lstrip("."),
        "content_sha256": None,
        "byte_size": None,
        "status": "ok",
        "blocks": [],
        "warnings": [],
    }

    try:
        raw = path.read_bytes()

        record["byte_size"] = len(raw)

        record["content_sha256"] = hashlib.sha256(
            raw
        ).hexdigest()

        blocks = extract_blocks(
            path.suffix.lower(), raw
        )

        record["blocks"] = blocks

        for i, block in enumerate(blocks, start=1):
            if not block["text"]:
                record["warnings"].append(
                    f"No text extracted from block {i}"
                )

        if not any(b["text"] for b in blocks):
            record["status"] = "empty"

        elif record["warnings"]:
            record["status"] = "partial"

    except Exception as exc:
        record["status"] = "error"
        record["warnings"].append(
            f"{type(exc).__name__}: {exc}"
        )

    return record


def main():
    paths = sorted(
        p for p in RAW_DIR.rglob("*")
        if p.is_file()
        and p.suffix.lower() in SUPPORTED_FORMATS
    )

    if not paths:
        raise ValueError("No source documents found")

    documents = []

    for path in paths:
        document = ingest_file(path, RAW_DIR)
        documents.append(document)

        char_count = sum(
            len(b["text"]) for b in document["blocks"]
        )

        print(
            f"{document['source_path']:35s} "
            f"Status={document['status']:8s} "
            f"Blocks={len(document['blocks'])} "
            f"Characters={char_count}"
        )

        for warning in document["warnings"]:
            print(f"  WARNING: {warning}")

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for document in documents:
            f.write(
                json.dumps(
                    document,
                    ensure_ascii=False
                ) + "\n"
            )

    print(f"\nDocuments processed: {len(documents)}")
    print(f"Output: {OUTPUT_PATH}")

    failed = [
        d for d in documents
        if d["status"] != "ok"
    ]

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
