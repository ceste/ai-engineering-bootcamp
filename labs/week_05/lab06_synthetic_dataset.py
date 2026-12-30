import json
from pathlib import Path
from typing import Literal

import requests

from pydantic import BaseModel, ConfigDict

BASE_DIR = (
    Path(__file__).resolve().parent
    / "data"
    / "document_engineering"
)

MODEL = "qwen3:8b"


class Variant(BaseModel):
    model_config = ConfigDict(extra="forbid")

    style: Literal["paraphrase", "scenario"]
    question: str


class GeneratedVariants(BaseModel):
    model_config = ConfigDict(extra="forbid")

    variants: list[Variant]


class VariantReview(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    style: Literal["paraphrase", "scenario"]
    same_intent: bool
    answer_leaked: bool
    reason: str


class ReviewResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviews: list[VariantReview]

def call_llm(schema, system_prompt, payload):
    response = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        payload,
                        ensure_ascii=False,
                    ),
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

    return schema.model_validate_json(content)

GENERATOR_PROMPT = """
Generate exactly two variations of the original question.

Styles:
1. paraphrase: express the same question differently.
2. scenario: express the question using a realistic
   user situation.

Requirements:
- Preserve the original meaning and language.
- Preserve dates, units, populations and conditions.
- Preserve every required part of a multi-part question.
- Do not reveal the reference answer in the question.
- Do not introduce new factual requirements.
- Do not turn an unanswerable question into an
  answerable question.

Return a JSON object with this format:
{
    "variants": [
        {
            "style": "paraphrase",
            "question": "..."
        },
        {
            "style": "scenario",
            "question": "..."
        }
    ]
}
"""


def generate_variants(seed):
    result = call_llm(
        GeneratedVariants,
        GENERATOR_PROMPT,
        {
            "question": seed["question"],
            "reference_answer": seed["reference_answer"],
            "answerable": seed["answerable"],
            "reason": seed.get("unanswerable_reason"),
        },
    )

    styles = {v.style for v in result.variants}

    if len(result.variants) != 2 or styles != {
        "paraphrase", "scenario"
    }:
        raise ValueError("Invalid variant collection")

    return result.variants

REVIEWER_PROMPT = """
Review each candidate against the original question
and its reference answer.

Determine:
- same_intent: whether the candidate requires the
  same information with the same scope, dates,
  conditions and number of requested facts.
- answer_leaked: whether the candidate reveals the
  requested answer or changes the task into a
  leading confirmation question.

For unanswerable questions, preserve the information
request that made the original question unanswerable.

Do not approve a question merely because its wording
is similar.

Return JSON:
{
    "reviews": [
        {
            "style": "paraphrase",
            "same_intent": true,
            "answer_leaked": false,
            "reason": "..."
        },
        {
            "style": "scenario",
            "same_intent": true,
            "answer_leaked": false,
            "reason": "..."
        }
    ]
}
"""


def review_variants(seed, variants):
    result = call_llm(
        ReviewResult,
        REVIEWER_PROMPT,
        {
            "original_question": seed["question"],
            "reference_answer": seed["reference_answer"],
            "answerable": seed["answerable"],
            "reason": seed.get("unanswerable_reason"),
            "candidates": [
                v.model_dump() for v in variants
            ],
        },
    )

    return {
        review.style: review
        for review in result.reviews
    }

SCENARIO_GROUPS = {
    "Q01": "billing",
    "Q02": "billing",
    "Q03": "billing",
    "Q04": "mau",
    "Q05": "internet",
    "Q06": "mau",
    "Q07": "billing",
    "Q08": "billing",
    "Q09": "mau",
    "Q10": "billing",
}


def normalize_question(text):
    return " ".join(text.split()).casefold()

def main():
    seed_path = BASE_DIR / "rag_eval_seed.jsonl"

    with seed_path.open(encoding="utf-8") as f:
        seeds = [
            json.loads(line)
            for line in f
        ]

    candidates = []
    generation_errors = []

    seen_questions = {
        normalize_question(seed["question"])
        for seed in seeds
    }

    for seed in seeds:
        seed_id = seed["question_id"]

        print(f"\n=== {seed_id} ===")
        print("Original:", seed["question"])

        try:
            variants = generate_variants(seed)

        except Exception as exc:
            generation_errors.append({
                "seed_id": seed_id,
                "error": str(exc),
            })
            print("Generation error:", exc)
            continue

        try:
            reviews = review_variants(
                seed,
                variants,
            )

        except Exception as exc:
            print("Review error:", exc)
            reviews = {}

        for variant in variants:
            question_key = normalize_question(
                variant.question
            )

            duplicate = question_key in seen_questions

            seen_questions.add(question_key)

            review = reviews.get(variant.style)

            passed = bool(
                review is not None
                and review.same_intent
                and not review.answer_leaked
                and not duplicate
                and variant.question.strip()
            )

            record = {
                **seed,
                "question_id": (
                    f"{seed_id}-{variant.style}"
                ),
                "seed_question_id": seed_id,
                "scenario_group": (
                    SCENARIO_GROUPS[seed_id]
                ),
                "question": variant.question,
                "variant_style": variant.style,
                "label_status": "pending_human_review",
                "screening_status": (
                    "pass" if passed else "flagged"
                ),
                "duplicate_question": duplicate,
                "review": (
                    review.model_dump()
                    if review else None
                ),
            }

            candidates.append(record)

            print("\nStyle:", variant.style)
            print("Question:", variant.question)
            print(
                "Screening:",
                record["screening_status"],
            )

            if review:
                print("Reason:", review.reason)

    output = (
        BASE_DIR
        / "rag_eval_synthetic_candidates.jsonl"
    )

    with output.open("w", encoding="utf-8") as f:
        for record in candidates:
            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                ) + "\n"
            )

    passed_count = sum(
        r["screening_status"] == "pass"
        for r in candidates
    )

    summary = {
        "seed_questions": len(seeds),
        "expected_candidates": len(seeds) * 2,
        "generated_candidates": len(candidates),
        "screening_passed": passed_count,
        "screening_flagged": (
            len(candidates) - passed_count
        ),
        "generation_errors": generation_errors,
    }

    report_path = (
        BASE_DIR / "rag_eval_screening_report.json"
    )

    report_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n=== SYNTHETIC DATASET SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("Candidates:", output)
    print("Report:", report_path)


if __name__ == "__main__":
    main()

            