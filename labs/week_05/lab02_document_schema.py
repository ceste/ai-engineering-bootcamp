
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid"
    )


class TableCell(StrictModel):
    text: str | None
    is_header: bool | None
    rowspan: int | None
    colspan: int | None


class Block(StrictModel):
    block_id: str
    block_index: int

    type: Literal[
        "heading",
        "paragraph",
        "list_item",
        "table",
        "code",
        "text_line"
    ]

    text: str
    page: int | None
    section_path: list[str]
    region: str
    method: Literal["native", "ocr"]
    bbox: list[float] | None
    heading_level: int | None
    rows: list[list[TableCell]] | None

    @model_validator(mode="after")
    def check_structure(self):

        if not self.text.strip():
            raise ValueError("Empty block")

        if self.page is not None and self.page < 1:
            raise ValueError("Invalid page number")

        if self.type == "table" and not self.rows:
            raise ValueError("Table must contain rows")

        if self.type != "table" and self.rows is not None:
            raise ValueError("Non-table block contains rows")

        return self


class MetadataEvidence(StrictModel):
    block_id: str
    page: int | None
    quote: str


class DocumentMetadata(StrictModel):
    title: str | None
    title_source: str | None
    declared_document_id: str | None
    version: str | None
    effective_date: str | None
    language: str | None
    subject: str | None
    evidence: dict[str, MetadataEvidence]


class Document(StrictModel):
    schema_version: str
    source_id: str
    revision_id: str
    source_path: str
    content_sha256: str

    format: Literal["pdf", "html", "md", "txt"]

    status: Literal["ok", "partial", "empty", "error"]

    metadata: DocumentMetadata
    blocks: list[Block]
    warnings: list[str]

    @model_validator(mode="after")
    def check_provenance(self):

        ids = [b.block_id for b in self.blocks]

        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate block IDs")

        for block in self.blocks:
            if self.format == "pdf" and block.page is None:
                raise ValueError("PDF block missing page")

        for evidence in self.metadata.evidence.values():
            if evidence.block_id not in ids:
                raise ValueError("Invalid metadata provenance")

        return self
