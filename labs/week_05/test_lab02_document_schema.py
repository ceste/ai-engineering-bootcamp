
import pytest

from pydantic import ValidationError

from labs.week_05.lab01_create_corpus import create_pdf

from labs.week_05.lab02_document_schema import Document

from labs.week_05.lab02_unified_documents import (
    ingest_and_unify,
)

from labs.week_05.lab02_metadata_quality import (
    check_provenance,
)


@pytest.fixture
def pdf_record(tmp_path):
    create_pdf(tmp_path)

    document = ingest_and_unify(
        tmp_path / "billing_procedure_v1.pdf",
        tmp_path
    )

    return document.model_dump()


def test_valid_document(pdf_record):
    document = Document.model_validate(pdf_record)

    assert document.status == "ok"


def test_missing_pdf_page(pdf_record):
    pdf_record["blocks"][0]["page"] = None

    with pytest.raises(ValidationError):
        Document.model_validate(pdf_record)


def test_missing_table_rows(pdf_record):
    table = next(
        b for b in pdf_record["blocks"]
        if b["type"] == "table"
    )

    table["rows"] = None

    with pytest.raises(ValidationError):
        Document.model_validate(pdf_record)


def test_duplicate_block_ids(pdf_record):
    pdf_record["blocks"][1]["block_id"] = (
        pdf_record["blocks"][0]["block_id"]
    )

    with pytest.raises(ValidationError):
        Document.model_validate(pdf_record)


def test_invalid_metadata_reference(pdf_record):
    pdf_record["metadata"]["evidence"]["version"][
        "block_id"
    ] = "nonexistent-block"

    with pytest.raises(ValidationError):
        Document.model_validate(pdf_record)


def test_unexpected_field(pdf_record):
    pdf_record["unexpected_field"] = "invalid"

    with pytest.raises(ValidationError):
        Document.model_validate(pdf_record)


def test_incorrect_metadata_quote(pdf_record):
    pdf_record["metadata"]["evidence"]["version"][
        "quote"
    ] = "Version: 99.0"

    document = Document.model_validate(pdf_record)

    assert not check_provenance(document, "version")
