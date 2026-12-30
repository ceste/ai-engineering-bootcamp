from labs.week_05.lab01_create_corpus import (
    create_markdown,
    create_html,
)

from labs.week_05.lab01_ingestion_quality import (
    create_challenge_corpus,
)

from labs.week_05.lab02_document_structure import (
    extract_structure,
    build_structured_document,
)


def test_heading_hierarchy():
    html = """
    <h1>Policy</h1>
    <h2>Billing</h2>
    <h3>Refund</h3>
    <p>Approval is required.</p>
    <h2>Technical support</h2>
    <p>Restart the router.</p>
    """

    blocks, _ = extract_structure(html)

    paragraphs = [
        b for b in blocks
        if b["type"] == "paragraph"
    ]

    assert paragraphs[0]["section_path"] == [
        "Policy", "Billing", "Refund"
    ]

    assert paragraphs[1]["section_path"] == [
        "Policy", "Technical support"
    ]


def test_markdown_table(tmp_path):
    create_markdown(tmp_path)

    document = build_structured_document(
        tmp_path / "mau_governance.md",
        tmp_path
    )

    table = next(
        b for b in document["blocks"]
        if b["type"] == "table"
    )

    assert len(table["rows"]) == 3

    assert table["rows"][0][0]["is_header"]

    assert table["rows"][1][0]["text"] == (
        "Consumer App A"
    )

    assert table["rows"][1][1]["text"] == "Brand A"


def test_footer_preserved(tmp_path):
    create_challenge_corpus(tmp_path)

    document = build_structured_document(
        tmp_path / "policy_in_footer.html",
        tmp_path
    )

    footer = [
        b for b in document["blocks"]
        if b["region"] == "footer"
    ]

    assert any(
        "supervisor approval" in b["text"]
        for b in footer
    )


def test_navigation_removed(tmp_path):
    create_html(tmp_path)

    document = build_structured_document(
        tmp_path / "internet_faq.html",
        tmp_path
    )

    assert all(
        "Promotions" not in b["text"]
        for b in document["blocks"]
    )


def test_code_indentation_preserved():
    html = (
        "<pre><code>"
        "if True:\n"
        "    print('OK')"
        "</code></pre>"
    )

    blocks, _ = extract_structure(html)

    assert blocks[0]["type"] == "code"
    assert "    print('OK')" in blocks[0]["text"]


def test_block_id_stability(tmp_path):
    create_markdown(tmp_path)

    path = tmp_path / "mau_governance.md"

    first = build_structured_document(path, tmp_path)
    second = build_structured_document(path, tmp_path)

    assert [
        b["block_id"] for b in first["blocks"]
    ] == [
        b["block_id"] for b in second["blocks"]
    ]
