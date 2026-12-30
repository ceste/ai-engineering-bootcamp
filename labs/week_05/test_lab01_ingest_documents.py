import pytest

from labs.week_05.lab01_create_corpus import (
    create_pdf,
    create_html,
    create_markdown,
)

from labs.week_05.lab01_ingest_documents import (
    ingest_file,
    normalize_text,
)

from labs.week_05.lab01_ingestion_quality import (
    CASES,
    create_challenge_corpus,
    evaluate_evidence,
)


def test_pdf_page_provenance(tmp_path):
    create_pdf(tmp_path)

    document = ingest_file(
        tmp_path / "billing_procedure_v1.pdf",
        tmp_path
    )

    assert document["status"] == "ok"
    assert len(document["blocks"]) == 2
    assert document["blocks"][0]["page"] == 1
    assert document["blocks"][1]["page"] == 2

    assert "Billing Operations" in (
        document["blocks"][1]["text"]
    )


def test_html_boilerplate_removal(tmp_path):
    create_html(tmp_path)

    document = ingest_file(
        tmp_path / "internet_faq.html",
        tmp_path
    )

    text = document["blocks"][0]["text"]

    assert "Nomor pelanggan" in text
    assert "Privacy Policy" not in text
    assert "Promotions" not in text


def test_markdown_structure_preserved(tmp_path):
    create_markdown(tmp_path)

    document = ingest_file(
        tmp_path / "mau_governance.md",
        tmp_path
    )

    text = document["blocks"][0]["text"]

    assert "## Reconciliation" in text
    assert "| Application | Brand |" in text


def test_content_update(tmp_path):
    path = tmp_path / "policy.txt"

    path.write_text("Version 1", encoding="utf-8")
    first = ingest_file(path, tmp_path)

    path.write_text("Version 2", encoding="utf-8")
    second = ingest_file(path, tmp_path)

    assert first["source_id"] == second["source_id"]

    assert (
        first["content_sha256"]
        != second["content_sha256"]
    )


def test_duplicate_content(tmp_path):
    first_path = tmp_path / "document_a.txt"
    second_path = tmp_path / "document_b.txt"

    for path in [first_path, second_path]:
        path.write_text(
            "Identical policy content",
            encoding="utf-8"
        )

    first = ingest_file(first_path, tmp_path)
    second = ingest_file(second_path, tmp_path)

    assert first["source_id"] != second["source_id"]

    assert (
        first["content_sha256"]
        == second["content_sha256"]
    )


def test_text_normalization():
    text = "First line\r\n\r\nSecond line"

    assert normalize_text(text) == (
        "First line\n\nSecond line"
    )


@pytest.mark.parametrize(
    "case",
    CASES,
    ids=[c["filename"] for c in CASES]
)
def test_challenge_status(tmp_path, case):
    create_challenge_corpus(tmp_path)

    document = ingest_file(
        tmp_path / case["filename"],
        tmp_path
    )

    assert document["status"] == (
        case["expected_status"]
    )


def test_silent_evidence_loss(tmp_path):
    create_challenge_corpus(tmp_path)

    document = ingest_file(
        tmp_path / "policy_in_footer.html",
        tmp_path
    )

    expected = [
        "Refunds above IDR 500,000 require supervisor approval."
    ]

    found, missing = evaluate_evidence(
        document, expected
    )

    assert document["status"] == "ok"
    assert found == 0
    assert len(missing) == 1
