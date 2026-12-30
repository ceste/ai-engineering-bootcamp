from labs.week_05.lab01_create_corpus import (
    create_pdf,
)

from labs.week_05.lab01_ingestion_quality import (
    create_challenge_corpus,
)

from labs.week_05.lab02_pdf_extraction import (
    extract_pdf,
)


def test_native_pdf_table(tmp_path):
    create_pdf(tmp_path)

    document = extract_pdf(
        tmp_path / "billing_procedure_v1.pdf",
        tmp_path
    )

    table = next(
        b for b in document["blocks"]
        if b["type"] == "table"
    )

    assert table["page"] == 2

    assert table["rows"][0] == [
        "Payment status",
        "Required action"
    ]

    assert table["rows"][2] == [
        "Successful duplicate",
        "Refer to Billing Operations"
    ]


def test_table_not_duplicated(tmp_path):
    create_pdf(tmp_path)

    document = extract_pdf(
        tmp_path / "billing_procedure_v1.pdf",
        tmp_path
    )

    text_blocks = [
        b["text"]
        for b in document["blocks"]
        if b["type"] == "text_line"
    ]

    assert all(
        "Successful duplicate" not in text
        for text in text_blocks
    )


def test_scanned_pdf_ocr(tmp_path):
    create_challenge_corpus(tmp_path)

    document = extract_pdf(
        tmp_path / "scanned_only.pdf",
        tmp_path,
        enable_ocr=True
    )

    assert document["status"] == "ok"
    assert document["pages"][0]["method"] == "ocr"

    text = document["blocks"][0]["text"].lower()

    assert "duplicate payments" in text


def test_mixed_pdf_extraction(tmp_path):
    create_challenge_corpus(tmp_path)

    document = extract_pdf(
        tmp_path / "mixed_document.pdf",
        tmp_path,
        enable_ocr=True
    )

    assert document["status"] == "ok"

    assert [
        p["method"] for p in document["pages"]
    ] == ["native", "ocr"]


def test_ocr_disabled(tmp_path):
    create_challenge_corpus(tmp_path)

    document = extract_pdf(
        tmp_path / "scanned_only.pdf",
        tmp_path,
        enable_ocr=False
    )

    assert document["status"] == "empty"


def test_corrupted_pdf(tmp_path):
    create_challenge_corpus(tmp_path)

    document = extract_pdf(
        tmp_path / "corrupted.pdf",
        tmp_path
    )

    assert document["status"] == "error"
