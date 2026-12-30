import json
import re

from datetime import date
from itertools import combinations

import requests

from pydantic import BaseModel, ConfigDict

from labs.week_05.lab05_duplicate_detection import (
    prepare_duplicates,
    build_corpus,
    DEMO_DIR,
)

MODEL = "qwen3:8b"


class ClaimExtraction(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    destination: str | None
    evidence: str | None

def extract_claim(text):
    prompt = """
Extract the escalation destination for confirmed
duplicate payments.

Rules:
- Return the team responsible under this document.
- Do not return a team mentioned only as a previous
  or replaced destination.
- Copy the team's exact name without leading articles.
- Copy the supporting quotation from the source.
- If the destination is not stated, return null
  for both fields.

Return only JSON with these fields:
{
    "destination": "team name or null",
    "evidence": "source quotation or null"
}
"""

    response = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": prompt,
                },
                {
                    "role": "user",
                    "content": text,
                },
            ],
            "format": "json",
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0,
            },
        },
        timeout=120,
    )

    response.raise_for_status()

    content = response.json()["message"]["content"]

    return ClaimExtraction.model_validate_json(
        content
    )

def normalize(text):
    return " ".join(text.split()).casefold()


def extract_effective_date(text):
    match = re.search(
        r"Effective date:\s*(\d{4}-\d{2}-\d{2})",
        text,
        flags=re.IGNORECASE,
    )

    if match is None:
        return None

    return date.fromisoformat(
        match.group(1)
    ).isoformat()


def validate_claim(claim, source_text):
    if not claim.destination or not claim.evidence:
        return False

    evidence = normalize(claim.evidence)
    source = normalize(source_text)
    destination = normalize(claim.destination)

    return (
        evidence in source
        and destination in evidence
    )

EXPECTED = {
    "D01": "Payment Resolution Desk",
    "D02": "Billing Operations",
    "D07": "Payment Resolution Desk",
    "D08": "Billing Operations",
}

# Manually reviewed replacement relationships.
APPROVED_SUPERSEDES = {
    "D01": "D02",
    "D07": "D02",
}

def compare_claims(a, b):
    if a["rule_key"] != b["rule_key"]:
        return "different_facts"

    if normalize(a["destination"]) == normalize(
        b["destination"]
    ):
        return "agreement"

    if not a["effective_date"] or not b["effective_date"]:
        return "unresolved"

    a_date = date.fromisoformat(a["effective_date"])
    b_date = date.fromisoformat(b["effective_date"])

    # Explicitly approved replacement
    if (
        APPROVED_SUPERSEDES.get(a["doc_id"])
        == b["doc_id"]
        and a_date > b_date
    ):
        return "policy_update"

    if (
        APPROVED_SUPERSEDES.get(b["doc_id"])
        == a["doc_id"]
        and b_date > a_date
    ):
        return "policy_update"

    # Same effective date, different values
    if a_date == b_date:
        return "conflict"

    # Different dates but no known replacement
    return "unresolved"

def main():
    prepare_duplicates()

    corpus = [
        doc for doc in build_corpus()
        if doc["doc_id"] in EXPECTED
    ]

    claims = []
    correct = 0

    print("=== CLAIM EXTRACTION ===")

    for doc in corpus:
        doc_id = doc["doc_id"]
        text = doc["text"]

        try:
            extracted = extract_claim(text)

            evidence_valid = validate_claim(
                extracted,
                text,
            )

            effective_date = extract_effective_date(
                text
            )

            accurate = (
                evidence_valid
                and normalize(extracted.destination)
                == normalize(EXPECTED[doc_id])
            )

            correct += int(accurate)

            print(f"\nDocument: {doc_id}")
            print("Expected:", EXPECTED[doc_id])
            print("Extracted:", extracted.destination)
            print("Evidence:", extracted.evidence)
            print("Evidence valid:", evidence_valid)
            print("Correct:", accurate)

            if evidence_valid:
                claims.append({
                    "doc_id": doc_id,
                    "rule_key": (
                        "confirmed_duplicate_payment"
                        "_escalation"
                    ),
                    "destination": (
                        extracted.destination
                    ),
                    "evidence": extracted.evidence,
                    "effective_date": effective_date,
                    "source_path": doc["source_path"],
                })

        except Exception as exc:
            print(f"{doc_id}: ERROR — {exc}")

    print("\n=== EXTRACTION SUMMARY ===")
    print(
        "Extraction accuracy:",
        f"{correct / len(EXPECTED):.2%}",
    )

    print("\n=== CLAIM COMPARISON ===")

    comparisons = []

    for a, b in combinations(claims, 2):
        relationship = compare_claims(a, b)

        comparisons.append({
            "a": a["doc_id"],
            "b": b["doc_id"],
            "relationship": relationship,
        })

        print(
            a["doc_id"],
            b["doc_id"],
            relationship,
        )

    print(
        "Pair comparison coverage:",
        f"{len(comparisons) / 6:.2%}",
    )

    output = DEMO_DIR / "conflict_report.json"

    output.write_text(
        json.dumps({
            "model": MODEL,
            "extraction_accuracy": (
                correct / len(EXPECTED)
            ),
            "claims": claims,
            "comparisons": comparisons,
        }, indent=2),
        encoding="utf-8",
    )

    print("\nReport:", output)


if __name__ == "__main__":
    main()

                