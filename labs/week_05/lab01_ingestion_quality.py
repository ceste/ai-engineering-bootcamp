from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader

from labs.week_05.lab01_ingest_documents import (
    BASE_DIR,
    ingest_file,
)


CHALLENGE_DIR = BASE_DIR / "challenge"

CASES = [
    {
        "filename": "clean_notice.txt",
        "expected_status": "ok",
        "evidence": [
            "Always verify transaction references."
        ]
    },
    {
        "filename": "scanned_only.pdf",
        "expected_status": "empty",
        "evidence": [
            "Escalate duplicate payments to the billing team."
        ]
    },
    {
        "filename": "mixed_document.pdf",
        "expected_status": "partial",
        "evidence": [
            "Collect transaction references.",
            "Supervisor approval is required."
        ]
    },
    {
        "filename": "corrupted.pdf",
        "expected_status": "error",
        "evidence": []
    },
    {
        "filename": "empty.txt",
        "expected_status": "empty",
        "evidence": []
    },
    {
        "filename": "policy_in_footer.html",
        "expected_status": "ok",
        "evidence": [
            "Duplicate payment requests are reviewed.",
            "Refunds above IDR 500,000 require supervisor approval."
        ]
    },
]


def add_scanned_page(pdf, text):
    image = Image.new(
        "RGB", (1200, 250), "white"
    )

    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=28)

    draw.text(
        (20, 60),
        text,
        fill="black",
        font=font
    )

    pdf.drawImage(
        ImageReader(image),
        20, 550,
        width=550,
        height=115
    )


def create_challenge_corpus(root):
    root.mkdir(parents=True, exist_ok=True)

    (root / "clean_notice.txt").write_text(
        "Always verify transaction references.",
        encoding="utf-8"
    )

    # PDF containing only a raster image.
    pdf = canvas.Canvas(
        str(root / "scanned_only.pdf")
    )

    add_scanned_page(
        pdf,
        "Escalate duplicate payments to the billing team."
    )

    pdf.save()

    # PDF containing both native text and a scanned page.
    pdf = canvas.Canvas(
        str(root / "mixed_document.pdf")
    )

    pdf.drawString(
        50, 750,
        "Collect transaction references."
    )

    pdf.showPage()

    add_scanned_page(
        pdf,
        "Supervisor approval is required."
    )

    pdf.save()

    # Corrupted PDF.
    (root / "corrupted.pdf").write_bytes(
        b"This is not a valid PDF."
    )

    # Empty document.
    (root / "empty.txt").write_text(
        "", encoding="utf-8"
    )

    # Important evidence incorrectly treated as boilerplate.
    (root / "policy_in_footer.html").write_text(
        """
        <html>
            <body>
                <main>
                    <h1>Payment Resolution Policy</h1>
                    <p>Duplicate payment requests are reviewed.</p>
                </main>
                <footer>
                    <p>Refunds above IDR 500,000 require
                    supervisor approval.</p>
                </footer>
            </body>
        </html>
        """,
        encoding="utf-8"
    )


def normalize_for_comparison(text):
    return " ".join(text.casefold().split())


def evaluate_evidence(document, expected_evidence):
    extracted_text = "\n".join(
        b["text"] for b in document["blocks"]
    )

    normalized_text = normalize_for_comparison(
        extracted_text
    )

    missing = [
        item
        for item in expected_evidence
        if normalize_for_comparison(item)
        not in normalized_text
    ]

    found = len(expected_evidence) - len(missing)

    return found, missing


def main():
    create_challenge_corpus(CHALLENGE_DIR)

    correct_status = 0
    total_evidence = 0
    found_evidence = 0

    for case in CASES:
        path = CHALLENGE_DIR / case["filename"]

        document = ingest_file(
            path, CHALLENGE_DIR
        )

        status_match = (
            document["status"]
            == case["expected_status"]
        )

        correct_status += int(status_match)

        found, missing = evaluate_evidence(
            document,
            case["evidence"]
        )

        expected = len(case["evidence"])

        total_evidence += expected
        found_evidence += found

        print(f"\n=== {case['filename']} ===")
        print(f"Expected status: {case['expected_status']}")
        print(f"Actual status:   {document['status']}")
        print(f"Status match:    {status_match}")

        if expected:
            print(f"Evidence found:  {found}/{expected}")

        for warning in document["warnings"]:
            print(f"WARNING: {warning}")

        for item in missing:
            print(f"MISSING EVIDENCE: {item}")

    print("\n=== QUALITY SUMMARY ===")

    print(
        f"Status accuracy: "
        f"{correct_status / len(CASES):.2%}"
    )

    print(
        f"Evidence coverage: "
        f"{found_evidence / total_evidence:.2%}"
    )


if __name__ == "__main__":
    main()
