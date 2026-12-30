import hashlib
import io
import json

import pdfplumber
import pytesseract

from labs.week_05.lab01_ingest_documents import (
    BASE_DIR,
    RAW_DIR,
    normalize_text,
    ingest_file,
)

from labs.week_05.lab02_document_structure import (
    normalize_inline,
)

from labs.week_05.lab01_ingestion_quality import (
    CHALLENGE_DIR,
    CASES,
    evaluate_evidence,
)


OUTPUT_PATH = BASE_DIR / "structured_pdf_documents.jsonl"


def extract_native_page(page):
    blocks = []

    tables = page.find_tables()

    page_without_tables = page

    for table in tables:
        rows = table.extract()

        if not rows or not any(
            cell for row in rows for cell in row
        ):
            continue

        cleaned_rows = [
            [
                normalize_inline(cell)
                if cell is not None else None
                for cell in row
            ]
            for row in rows
        ]

        table_text = "\n".join(
            " | ".join(cell or "" for cell in row)
            for row in cleaned_rows
        )

        blocks.append({
            "type": "table",
            "page": page.page_number,
            "method": "native",
            "bbox": list(table.bbox),
            "section_path": [],
            "rows": cleaned_rows,
            "text": table_text,
        })

        # Avoid extracting table content twice.
        page_without_tables = (
            page_without_tables.outside_bbox(
                table.bbox
            )
        )

    for line in page_without_tables.extract_text_lines(
        return_chars=False
    ):
        text = normalize_inline(line["text"])

        if not text:
            continue

        blocks.append({
            "type": "text_line",
            "page": page.page_number,
            "method": "native",
            "section_path": [],
            "bbox": [
                line["x0"],
                line["top"],
                line["x1"],
                line["bottom"],
            ],
            "text": text,
        })

    # Approximate reading order for single-column pages.
    blocks.sort(
        key=lambda b: (b["bbox"][1], b["bbox"][0])
    )

    return blocks


def extract_ocr_page(page, language):
    image = page.to_image(
        resolution=300
    ).original

    text = pytesseract.image_to_string(
        image,
        lang=language,
        config="--psm 6",
        timeout=60
    )

    text = normalize_text(text)

    if not text:
        return []

    return [{
        "type": "paragraph",
        "page": page.page_number,
        "method": "ocr",
        "section_path": [],
        "bbox": None,
        "text": text,
    }]


def extract_pdf(path, root, enable_ocr=True, language="eng"):
    raw = path.read_bytes()

    relative_path = path.relative_to(root).as_posix()

    source_id = hashlib.sha256(
        relative_path.encode("utf-8")
    ).hexdigest()

    content_hash = hashlib.sha256(raw).hexdigest()

    document = {
        "source_id": source_id,
        "source_path": relative_path,
        "content_sha256": content_hash,
        "format": "pdf",
        "status": "ok",
        "pages": [],
        "blocks": [],
        "warnings": [],
    }

    try:
        with pdfplumber.open(io.BytesIO(raw)) as pdf:

            for page in pdf.pages:

                native_text = normalize_text(
                    page.extract_text() or ""
                )

                if native_text:
                    method = "native"

                    blocks = extract_native_page(page)

                elif enable_ocr:
                    method = "ocr"

                    blocks = extract_ocr_page(
                        page, language
                    )

                else:
                    method = "none"
                    blocks = []

                status = "ok" if blocks else "empty"

                document["pages"].append({
                    "page": page.page_number,
                    "method": method,
                    "status": status,
                    "blocks": len(blocks),
                })

                document["blocks"].extend(blocks)

                if not blocks:
                    document["warnings"].append(
                        f"No text from page "
                        f"{page.page_number}"
                    )

        if not document["blocks"]:
            document["status"] = "empty"

        elif document["warnings"]:
            document["status"] = "partial"

    except Exception as exc:
        document["status"] = (
            "partial" if document["blocks"] else "error"
        )

        document["warnings"].append(
            f"{type(exc).__name__}: {exc}"
        )

    for i, block in enumerate(
        document["blocks"], start=1
    ):
        identity = f"{source_id}:{content_hash}:{i}"

        block["block_index"] = i

        block["block_id"] = hashlib.sha256(
            identity.encode("utf-8")
        ).hexdigest()

    return document


def main():

    # Extract native PDF documents.
    documents = []

    for path in sorted(RAW_DIR.glob("*.pdf")):
        document = extract_pdf(path, RAW_DIR)

        documents.append(document)

        print(f"\n=== {path.name} ===")

        for page in document["pages"]:
            print("PAGE:", page)

        for block in document["blocks"]:
            print(
                f"\nPage {block['page']} "
                f"[{block['type']}]"
            )

            print(block["text"])

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for document in documents:
            f.write(
                json.dumps(
                    document, ensure_ascii=False
                ) + "\n"
            )

    # Evaluate OCR on our previous challenge documents.
    total = 0
    baseline_found = 0
    improved_found = 0

    for filename in [
        "scanned_only.pdf",
        "mixed_document.pdf"
    ]:
        path = CHALLENGE_DIR / filename

        expected = next(
            case["evidence"] for case in CASES
            if case["filename"] == filename
        )

        baseline = ingest_file(path, CHALLENGE_DIR)

        improved = extract_pdf(
            path, CHALLENGE_DIR,
            enable_ocr=True,
            language="eng"
        )

        old_found, _ = evaluate_evidence(
            baseline, expected
        )

        new_found, missing = evaluate_evidence(
            improved, expected
        )

        total += len(expected)
        baseline_found += old_found
        improved_found += new_found

        print(f"\n=== {filename} ===")
        print("Baseline status:", baseline["status"])
        print("Improved status:", improved["status"])
        print("Pages:", improved["pages"])

        for block in improved["blocks"]:
            print(
                f"[{block['method']}] "
                f"{block['text']}"
            )

        print(f"Baseline: {old_found}/{len(expected)}")
        print(f"Improved: {new_found}/{len(expected)}")

        for warning in improved["warnings"]:
            print("WARNING:", warning)

        for item in missing:
            print("MISSING EVIDENCE:", item)

    print("\n=== OCR QUALITY SUMMARY ===")

    print(f"Baseline coverage: {baseline_found / total:.2%}")
    print(f"Improved coverage: {improved_found / total:.2%}")


if __name__ == "__main__":
    main()
