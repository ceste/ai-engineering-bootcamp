
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
)


RAW_DIR = (
    Path(__file__).parent
    / "data/document_engineering/raw"
)


def create_pdf(root):
    styles = getSampleStyleSheet()

    doc = SimpleDocTemplate(
        str(root / "billing_procedure_v1.pdf")
    )

    elements = [
        Paragraph(
            "Duplicate Payment Resolution",
            styles["Title"]
        ),
        Paragraph(
            "Document ID: KB-BILL-001 | Version: 1.0",
            styles["Normal"]
        ),
        Paragraph(
            "Effective date: 2026-10-01",
            styles["Normal"]
        ),
        Spacer(1, 15),
        Paragraph(
            "1. Purpose",
            styles["Heading2"]
        ),
        Paragraph(
            "This procedure defines how customer "
            "support teams investigate duplicate payments.",
            styles["Normal"]
        ),
        Paragraph(
            "2. Required evidence",
            styles["Heading2"]
        ),
        Paragraph(
            "Collect the customer account identifier, "
            "transaction references, payment dates, "
            "amounts and supporting receipts.",
            styles["Normal"]
        ),
        PageBreak(),
        Paragraph(
            "3. Resolution procedure",
            styles["Heading2"]
        ),
    ]

    table = Table([
        ["Payment status", "Required action"],
        ["Pending", "Wait for settlement"],
        ["Successful duplicate", "Refer to Billing Operations"],
        ["Failed", "Verify the payment reversal"],
    ])

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))

    elements.extend([
        table,
        Spacer(1, 15),
        Paragraph(
            "Refund eligibility must be confirmed "
            "before making a commitment to the customer.",
            styles["Normal"]
        ),
    ])

    doc.build(elements)


def create_html(root):
    content = """
<!DOCTYPE html>
<html lang="id">
<head>
    <title>Home Internet FAQ</title>
</head>
<body>
    <nav>Home | Products | Promotions</nav>

    <main>
        <h1>Panduan Gangguan Internet Rumah</h1>

        <h2>Internet tidak dapat digunakan</h2>
        <p>Periksa apakah lampu indikator router menyala.</p>
        <p>Nyalakan ulang router dan periksa koneksi.</p>

        <h2>Gangguan berlanjut</h2>
        <p>Hubungi layanan bantuan teknis jika masalah
        tidak dapat diselesaikan.</p>

        <h2>Informasi yang diperlukan</h2>
        <ul>
            <li>Nomor pelanggan</li>
            <li>Lokasi layanan</li>
            <li>Waktu mulai gangguan</li>
        </ul>
    </main>

    <footer>Copyright 2026 | Privacy Policy</footer>
</body>
</html>
"""

    (root / "internet_faq.html").write_text(
        content, encoding="utf-8"
    )


def create_markdown(root):
    content = """
# Monthly Active Users Governance

Document ID: KB-KPI-001
Version: 1.0

## Definition

MAU is the number of distinct users who perform
a qualifying application activity during a calendar month.

## Population

- Logged-in users
- Guest users

## Reconciliation

Current MAU consists of retained and gained users.

Previous MAU consists of retained and lost users.

## Brand mapping

| Application | Brand |
|-------------|-------|
| Consumer App A | Brand A |
| Consumer App B | Brand B |

## Data quality

Unknown user classifications must not be silently excluded.
"""

    (root / "mau_governance.md").write_text(
        content.strip(), encoding="utf-8"
    )


def create_text(root):
    content = """
OPERATIONAL POLICY UPDATE

Document ID: KB-NOTICE-001
Effective date: 2026-12-01

Subject: Duplicate payment escalation

This notice updates section 3 of KB-BILL-001 version 1.0.

Confirmed duplicate payments must now be escalated
to the Payment Resolution Desk instead of Billing Operations.

All other requirements remain unchanged.
"""

    (root / "billing_policy_update.txt").write_text(
        content.strip(), encoding="utf-8"
    )


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    create_pdf(RAW_DIR)
    create_html(RAW_DIR)
    create_markdown(RAW_DIR)
    create_text(RAW_DIR)

    for path in sorted(RAW_DIR.iterdir()):
        print(f"{path.name:35s} {path.stat().st_size:6d} bytes")


if __name__ == "__main__":
    main()
