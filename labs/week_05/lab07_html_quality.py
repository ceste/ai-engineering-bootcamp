import json
from pathlib import Path

from bs4 import BeautifulSoup

from labs.week_05.lab02_document_schema import (
    Document,
)

from labs.week_05.lab03_fixed_chunking import (
    flatten_document,
)

BASE_DIR = (
    Path(__file__).resolve().parent
    / "data"
    / "real_corpus"
)

RAW_DIR = BASE_DIR / "raw"


def normalize(text):
    return " ".join(text.split()).casefold()


def describe_ancestors(tag):
    ancestors = []

    for parent in list(tag.parents)[:5]:

        description = parent.name or ""

        if parent.get("id"):
            description += "#" + parent["id"]

        if parent.get("class"):
            description += "." + ".".join(
                parent["class"]
            )

        ancestors.append(description)

    return " -> ".join(ancestors)


def inspect_html(document):
    filename = str(document.source_path)

    path = RAW_DIR / filename

    soup = BeautifulSoup(
        path.read_bytes(),
        "html.parser",
    )

    for tag in soup(
        ["script", "style", "noscript"]
    ):
        tag.decompose()

    content = (
        soup.find("main")
        or soup.find("article")
        or soup.body
        or soup
    )

    raw_text = content.get_text(
        separator="\n",
        strip=True,
    )

    extracted_text, _ = flatten_document(document)

    normalized_extracted = normalize(
        extracted_text
    )

    headings = content.find_all(
        ["h1", "h2", "h3", "h4"]
    )

    unique_headings = {}

    for tag in headings:
        text = tag.get_text(
            separator=" ",
            strip=True,
        )

        if text:
            unique_headings.setdefault(
                normalize(text),
                tag,
            )

    present = []
    missing = []

    for normalized_heading, tag in unique_headings.items():

        heading = tag.get_text(
            separator=" ",
            strip=True,
        )

        if normalized_heading in normalized_extracted:
            present.append(heading)

        else:
            missing.append({
                "heading": heading,
                "html_structure": describe_ancestors(
                    tag
                ),
            })

    raw_words = len(raw_text.split())
    extracted_words = len(extracted_text.split())

    return {
        "source_path": filename,
        "raw_words": raw_words,
        "extracted_words": extracted_words,
        "word_retention_ratio": (
            extracted_words / raw_words
            if raw_words else None
        ),
        "raw_unique_headings": len(unique_headings),
        "headings_present": len(present),
        "headings_missing": len(missing),
        "heading_text_coverage": (
            len(present) / len(unique_headings)
            if unique_headings else None
        ),
        "missing_headings": missing,
    }


def main():
    path = BASE_DIR / "unified_documents.jsonl"

    with path.open(encoding="utf-8") as f:
        documents = [
            Document.model_validate_json(line)
            for line in f
            if line.strip()
        ]

    report = []

    for document in documents:

        if document.format != "html":
            continue

        result = inspect_html(document)

        report.append(result)

        print(f'\n=== {result["source_path"]} ===')

        for key, value in result.items():

            if key != "missing_headings":
                print(f"{key}: {value}")

        print("\nSAMPLE MISSING HEADINGS:")

        for item in result["missing_headings"][:5]:
            print("Heading:", item["heading"])
            print(
                "Structure:",
                item["html_structure"],
            )

    output = BASE_DIR / "html_quality_report.json"

    output.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\nReport:", output)


if __name__ == "__main__":
    main()

    