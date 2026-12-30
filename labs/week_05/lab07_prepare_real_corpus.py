import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import requests

from bs4 import BeautifulSoup

BASE_DIR = (
    Path(__file__).resolve().parent
    / "data"
    / "real_corpus"
)

RAW_DIR = BASE_DIR / "raw"

RAGAS = (
    "https://raw.githubusercontent.com/"
    "vibrantlabsai/ragas/main/docs/concepts/"
    "metrics/available_metrics/"
)

OLLAMA = (
    "https://raw.githubusercontent.com/"
    "ollama/ollama/main/"
)

NIST = "https://airc.nist.gov/airmf-resources/"

SOURCES = [
    # PDF documents
    (
        "nist_ai_rmf_1.pdf",
        "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf",
    ),
    (
        "nist_genai_profile.pdf",
        "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf",
    ),
    (
        "komdigi_ai_ethics_2023.pdf",
        "https://jdih.komdigi.go.id/produk_hukum/unduh/id/883/t/"
        "surat%2Bedaran%2Bmenteri%2Bkomunikasi%2Bdan%2Binformatika"
        "%2Bnomor%2B9%2Btahun%2B2023",
    ),

    # NIST HTML documents
    (
        "nist_executive_summary.html",
        NIST + "airmf/0-ai-rmf-1-0/",
    ),
    (
        "nist_rmf_core.html",
        NIST + "airmf/5-sec-core/",
    ),
    (
        "nist_trustworthiness.html",
        NIST + "airmf/3-sec-characteristics/",
    ),
    (
        "nist_playbook.html",
        NIST + "playbook/",
    ),
    (
        "nist_measure.html",
        NIST + "playbook/measure/",
    ),
    (
        "nist_manage.html",
        NIST + "playbook/manage/",
    ),

    # Indonesian HTML documents
    (
        "komdigi_ai_ethics.html",
        "https://jdih.komdigi.go.id/produk_hukum/view/id/883/t/"
        "surat%2Bedaran%2Bmenteri%2Bkomunikasi%2Bdan%2Binformatika"
        "%2Bnomor%2B9%2Btahun%2B2023",
    ),
    (
        "komdigi_agentic_ai.html",
        "https://portal.komdigi.go.id/kanal-publik/berita-kini/"
        "agentic-ai-bisa-bertindak-sendiri-wamen-nezar-ingatkan-"
        "kendali-manusia",
    ),

    # Ragas Markdown documentation
    ("ragas_faithfulness.md",
     RAGAS + "faithfulness.md"),

    ("ragas_context_recall.md",
     RAGAS + "context_recall.md"),

    ("ragas_context_precision.md",
     RAGAS + "context_precision.md"),

    ("ragas_answer_relevance.md",
     RAGAS + "answer_relevance.md"),

    ("ragas_factual_correctness.md",
     RAGAS + "factual_correctness.md"),

    ("ragas_nvidia_metrics.md",
     RAGAS + "nvidia_metrics.md"),

    ("ragas_summarization.md",
     RAGAS + "summarization_score.md"),

    # Ollama Markdown documentation
    ("ollama_readme.md",
     OLLAMA + "README.md"),

    ("ollama_api.md",
     OLLAMA + "docs/api.md"),

    # Plain text standards
    (
        "rfc8259_json.txt",
        "https://www.rfc-editor.org/rfc/rfc8259.txt",
    ),
    (
        "rfc3339_timestamps.txt",
        "https://www.rfc-editor.org/rfc/rfc3339.txt",
    ),
    (
        "rfc9457_problem_details.txt",
        "https://www.rfc-editor.org/rfc/rfc9457.txt",
    ),
]

def validate_file(filename, content):
    if not content:
        raise ValueError("Empty response")

    suffix = Path(filename).suffix.lower()

    if suffix == ".pdf":
        if not content.startswith(b"%PDF-"):
            raise ValueError("Invalid PDF signature")

    elif suffix == ".html":
        soup = BeautifulSoup(content, "html.parser")

        if soup.find("html") is None:
            raise ValueError("Invalid HTML document")

    elif suffix in {".md", ".txt"}:
        text = content.decode("utf-8-sig")

        beginning = text.lstrip().lower()[:100]

        if beginning.startswith(
            ("<!doctype html", "<html")
        ):
            raise ValueError(
                "Received HTML instead of text"
            )

def download_document(filename, url):
    response = requests.get(
        url,
        headers={
            "User-Agent": (
                "AIEngineeringBootcamp/1.0 "
                "(educational document ingestion)"
            ),
        },
        timeout=90,
    )

    response.raise_for_status()

    content = response.content

    validate_file(filename, content)

    path = RAW_DIR / filename

    path.write_bytes(content)

    return {
        "source_path": filename,
        "source_url": url,
        "resolved_url": response.url,
        "content_type": response.headers.get(
            "Content-Type"
        ),
        "etag": response.headers.get("ETag"),
        "last_modified": response.headers.get(
            "Last-Modified"
        ),
        "downloaded_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "byte_size": len(content),
        "content_sha256": hashlib.sha256(
            content
        ).hexdigest(),
    }

def main():
    RAW_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest_path = BASE_DIR / "source_manifest.json"

    if manifest_path.exists():
        manifest = json.loads(
            manifest_path.read_text(
                encoding="utf-8"
            )
        )
    else:
        manifest = {}

    errors = []

    for filename, url in SOURCES:

        try:
            path = RAW_DIR / filename

            if path.exists():
                existing = manifest.get(filename)

                actual_hash = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()

                if (
                    existing is None
                    or actual_hash
                    != existing["content_sha256"]
                    or existing["source_url"] != url
                ):
                    raise ValueError(
                        "Existing file does not match "
                        "the recorded source manifest"
                    )

                print(f"REUSE: {filename}")
                continue

            record = download_document(
                filename,
                url,
            )

            manifest[filename] = record

            manifest_path.write_text(
                json.dumps(manifest, indent=2),
                encoding="utf-8",
            )

            print(
                f'DOWNLOADED: {filename} '
                f'({record["byte_size"]:,} bytes)'
            )

        except Exception as exc:
            errors.append({
                "source_path": filename,
                "error": str(exc),
            })

            print(f"ERROR: {filename}: {exc}")

    print("\n=== ACQUISITION SUMMARY ===")
    print("Requested:", len(SOURCES))
    print("Available:", len(manifest))
    print("Errors:", len(errors))
    print("Manifest:", manifest_path)

    error_path = BASE_DIR / "acquisition_errors.json"

    error_path.write_text(
        json.dumps(errors, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

                    