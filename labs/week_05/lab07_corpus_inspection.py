from pathlib import Path
from collections import Counter

from pypdf import PdfReader
from bs4 import BeautifulSoup

BASE_DIR = (
    Path(__file__).resolve().parent
    / "data"
    / "real_corpus"
)

RAW_DIR = BASE_DIR / "raw"


def inspect_document(path):
    suffix = path.suffix.lower()

    result = {
        "filename": path.name,
        "format": suffix,
        "bytes": path.stat().st_size,
    }

    if suffix == ".pdf":
        reader = PdfReader(path)

        page_texts = [
            page.extract_text() or ""
            for page in reader.pages
        ]

        result["pages"] = len(page_texts)

        result["empty_pages"] = sum(
            not text.strip()
            for text in page_texts
        )

        text = "\n\n".join(page_texts)

    elif suffix == ".html":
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

        result["headings"] = len(
            content.find_all(
                ["h1", "h2", "h3", "h4"]
            )
        )

        result["tables"] = len(
            content.find_all("table")
        )

        result["images"] = len(
            content.find_all("img")
        )

        text = content.get_text(
            separator="\n",
            strip=True,
        )

    else:
        text = path.read_text(
            encoding="utf-8-sig"
        )

        result["lines"] = len(
            text.splitlines()
        )

    result["characters"] = len(text)
    result["words"] = len(text.split())

    return result

def main():
    formats = Counter()
    total_words = 0

    for path in sorted(RAW_DIR.iterdir()):
        if not path.is_file():
            continue

        try:
            result = inspect_document(path)

            formats[result["format"]] += 1
            total_words += result["words"]

            print(f'\n=== {result["filename"]} ===')

            for key, value in result.items():
                if key != "filename":
                    print(f"{key}: {value}")

        except Exception as exc:
            print(f"ERROR: {path.name}: {exc}")

    print("\n=== CORPUS SUMMARY ===")
    print("Documents:", sum(formats.values()))
    print("Formats:", dict(formats))
    print("Total words:", f"{total_words:,}")


if __name__ == "__main__":
    main()

    