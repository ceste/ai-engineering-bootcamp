import json
import re

from pathlib import Path

from pydantic import BaseModel, ConfigDict

from labs.week_05.lab03_fixed_chunking import (
    load_documents,
    flatten_document,
)

from labs.week_05.lab06_evaluation_dataset import (
    build_corpus_snapshot,
)

from labs.week_05.lab06_synthetic_dataset import (
    call_llm,
    normalize_question,
)

BASE_DIR = (
    Path(__file__).resolve().parent
    / "data"
    / "document_engineering"
)

PDF = "billing_procedure_v1.pdf"
HTML = "internet_faq.html"
MAU = "mau_governance.md"

TARGETS = [
    {
        "target_id": "T01",
        "topic": "Failed duplicate payment transaction",
        "language": "English",
        "scenario_group": "billing",
        "evidence": [
            (PDF, "Failed | Verify the payment reversal"),
        ],
    },
    {
        "target_id": "T02",
        "topic": "Pending duplicate payment transaction",
        "language": "English",
        "scenario_group": "billing",
        "evidence": [
            (PDF, "Pending | Wait for settlement"),
        ],
    },
    {
        "target_id": "T03",
        "topic": "Gangguan internet yang berlanjut",
        "language": "Indonesian",
        "scenario_group": "internet",
        "evidence": [
            (
                HTML,
                "Hubungi layanan bantuan teknis jika "
                "masalah tidak dapat diselesaikan."
            ),
        ],
    },
    {
        "target_id": "T04",
        "topic": "Informasi yang diperlukan untuk "
                 "melaporkan gangguan internet",
        "language": "Indonesian",
        "scenario_group": "internet",
        "evidence": [
            (HTML, "Nomor pelanggan"),
            (HTML, "Lokasi layanan"),
            (HTML, "Waktu mulai gangguan"),
        ],
    },
    {
        "target_id": "T05",
        "topic": "User populations included in MAU",
        "language": "English",
        "scenario_group": "mau",
        "evidence": [
            (MAU, "Logged-in users"),
            (MAU, "Guest users"),
        ],
    },
    {
        "target_id": "T06",
        "topic": "MAU data quality",
        "language": "English",
        "scenario_group": "mau",
        "evidence": [
            (
                MAU,
                "Unknown user classifications must "
                "not be silently excluded."
            ),
        ],
    },
]

def annotate_evidence(target, documents):
    annotations = []

    for source_path, quote in target["evidence"]:
        doc = documents[source_path]

        text, _ = flatten_document(doc)

        pattern = r"\s+".join(
            re.escape(word)
            for word in quote.split()
        )

        matches = list(re.finditer(pattern, text))

        if len(matches) != 1:
            raise ValueError(
                f'{target["target_id"]}: '
                f"Expected one evidence match, "
                f"found {len(matches)}"
            )

        match = matches[0]

        annotations.append({
            "source_path": source_path,
            "revision_id": doc.revision_id,
            "start_char": match.start(),
            "end_char": match.end(),
            "text": match.group(),
        })

    return annotations

class GeneratedQA(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str
    reference_answer: str


GENERATION_PROMPT = """
Create one evaluation question and its reference answer
using the supplied evidence.

Requirements:
- Use the requested language.
- The question must be understandable without seeing
  the source document.
- Every supplied evidence item must be necessary to
  produce the complete answer.
- The answer must be supported by the evidence.
- Do not introduce unsupported conditions, numbers,
  dates or other facts.
- Do not reveal the answer in the question.
- Use the topic to clarify the subject.

Return JSON:
{
    "question": "...",
    "reference_answer": "..."
}
"""


def generate_qa(target, evidence):
    return call_llm(
        GeneratedQA,
        GENERATION_PROMPT,
        {
            "topic": target["topic"],
            "language": target["language"],
            "evidence": evidence,
        },
    )

class QAReview(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    answer_supported: bool
    evidence_complete: bool
    all_evidence_needed: bool
    question_clear: bool
    answer_leaked: bool
    reason: str


REVIEW_PROMPT = """
Review the generated question and reference answer
against the supplied source evidence.

Determine:

answer_supported:
Every factual statement in the answer is supported.

evidence_complete:
The supplied evidence is sufficient to answer
the entire question.

all_evidence_needed:
Each supplied evidence item contributes necessary
information to the answer.

question_clear:
The question has clear meaning and conditions,
matches the supplied topic and can be understood
without access to the document.

answer_leaked:
The question reveals the requested answer.

Do not use outside knowledge.

Return JSON containing these five boolean fields
and a reason string.
"""


def review_qa(target, evidence, qa):
    return call_llm(
        QAReview,
        REVIEW_PROMPT,
        {
            "topic": target["topic"],
            "evidence": evidence,
            "question": qa.question,
            "answer": qa.reference_answer,
        },
    )

def target_is_covered(target_evidence, dataset):
    existing = [
        evidence
        for record in dataset
        for evidence in record["evidence"]
    ]

    for target in target_evidence:

        covered = any(
            evidence["revision_id"]
            == target["revision_id"]
            and evidence["start_char"]
            <= target["start_char"]
            and evidence["end_char"]
            >= target["end_char"]

            for evidence in existing
        )

        if not covered:
            return False

    return True

        