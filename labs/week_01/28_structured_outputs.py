"""Compare prompt-only, JSON mode and schema-constrained generation."""

import json

from time import perf_counter
from typing import Literal

import requests

from pydantic import BaseModel, ConfigDict, ValidationError


URL = "http://localhost:11434/api/chat"

MODEL = "qwen3:4b-instruct"

MAX_TOKENS = 256


class TicketClassification(BaseModel):
    """Define the required LLM output structure."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
    )

    category: Literal[
        "billing",
        "technical",
        "account",
        "other",
    ]

    priority: Literal[
        "low",
        "medium",
        "high",
    ]

    requires_human_escalation: bool


# SYSTEM_PROMPT = """
# You are a telecommunications customer support specialist.

# Analyze the customer's complaint.

# Determine:
# - The complaint category.
# - How urgent the complaint is.
# - Whether a human support agent is needed.

# Available categories are billing, technical, account and other.

# Available urgency levels are low, medium and high.

# Return your assessment as JSON.
# """.strip()


SYSTEM_PROMPT = """
# ROLE

You are a telecommunications customer support classifier.

# TASK

Analyze the customer complaint and determine:

- Complaint category.
- Priority level.
- Whether human intervention is required.

# CATEGORY DEFINITIONS

billing:
Payments, unexpected charges, duplicate charges,
incorrect deductions and refunds.

technical:
Internet connectivity, network availability,
service activation and application performance.

account:
Login failures, forgotten passwords, authentication,
account suspension and unauthorized account access.

other:
General inquiries, store locations, service center
locations and operating hours.

# CATEGORY DECISION RULES

1. Identify the primary unresolved customer problem.

2. Login and authentication issues belong to account.

3. Unauthorized access belongs to account.

4. Successful payment without service belongs to technical.

5. Explicit refund requests belong to billing.

# PRIORITY DEFINITIONS

high:
Security incidents, unauthorized account access,
financial disputes and suspected fraud.

medium:
Service degradation, login difficulties and
recoverable technical problems.

low:
General information requests and store inquiries.

# HUMAN ESCALATION RULES

Human intervention is required for:

- Unauthorized account access.
- Suspected fraud.
- Duplicate charges.
- Financial disputes requiring investigation.

Human intervention is not required for:

- General information requests.
- Routine password recovery.
- Routine connectivity troubleshooting.

# OUTPUT REQUIREMENTS

Return only the JSON object.

Use exactly these fields:

- category
- priority
- requires_human_escalation

Do not include explanations or Markdown.
""".strip()

TICKETS = [
    {
        "id": "T01",
        "text": "I was charged twice for my subscription.",
        "expected": "billing",
    },
    {
        "id": "T02",
        "text": "My internet connection is extremely slow.",
        "expected": "technical",
    },
    {
        "id": "T03",
        "text": "I forgot my password and cannot log in.",
        "expected": "account",
    },
    {
        "id": "T04",
        "text": "Where is your nearest service center?",
        "expected": "other",
    },
    {
        "id": "T05",
        "text": (
            "Someone accessed my account without "
            "my permission. Please help immediately."
        ),
        "expected": "account",
    },
]


def build_payload(
    ticket: str,
    mode: str,
) -> dict:
    """Create an Ollama request for the selected mode."""

    payload = {
        "model": MODEL,

        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": ticket,
            },
        ],

        "stream": False,

        "options": {
            "temperature": 0.0,
            "num_ctx": 4096,
            "num_predict": MAX_TOKENS,
        },
    }

    if mode == "json":

        payload["format"] = "json"

    elif mode == "schema":

        payload["format"] = (
            TicketClassification.model_json_schema()
        )

    elif mode != "prompt":

        raise ValueError(
            f"Unsupported generation mode: {mode}"
        )

    return payload


def run_experiment(mode: str) -> dict:
    """Evaluate one structured generation strategy."""

    json_valid_count = 0
    schema_valid_count = 0
    correct_count = 0
    truncated_count = 0
    request_failures = 0

    latencies = []

    print("\n" + "=" * 70)

    print(f"GENERATION MODE: {mode.upper()}")

    print("=" * 70)

    for ticket in TICKETS:

        payload = build_payload(
            ticket=ticket["text"],
            mode=mode,
        )

        print(f"\nTicket ID: {ticket['id']}")

        print(f"Ticket: {ticket['text']}")

        start = perf_counter()

        try:

            response = requests.post(
                URL,
                json=payload,
                timeout=(5, 120),
            )

            response.raise_for_status()

            result = response.json()

            content = result["message"]["content"]

        except (
            requests.RequestException,
            KeyError,
            TypeError,
        ) as error:

            request_failures += 1

            print("Request failed:", error)

            continue

        latency = perf_counter() - start

        latencies.append(latency)

        print("\nRaw model output:")

        print(content)

        print("\nMetadata:")

        print("Done reason:", result.get("done_reason"))

        print("Input tokens:", result.get("prompt_eval_count"))

        print("Output tokens:", result.get("eval_count"))

        print(f"Latency: {latency:.3f}s")

        if result.get("done_reason") == "length":

            truncated_count += 1

            print("Rejected: Truncated generation.")

            continue

        # Level 1: JSON syntax validation

        try:

            json.loads(content)

            json_valid_count += 1

            print("\nJSON valid: True")

        except (json.JSONDecodeError, TypeError) as error:

            print("\nJSON valid: False")

            print("Parsing error:", error)

            continue

        # Level 2: Pydantic schema validation

        try:

            prediction = (
                TicketClassification.model_validate_json(
                    content
                )
            )

            schema_valid_count += 1

            print("Schema valid: True")

        except ValidationError as error:

            print("Schema valid: False")

            for issue in error.errors():

                print(
                    f"  Field: {issue['loc']}"
                )

                print(
                    f"  Reason: {issue['msg']}"
                )

            continue

        # Level 3: Semantic category evaluation

        correct = (
            prediction.category == ticket["expected"]
        )

        if correct:

            correct_count += 1

        print("\nValidated prediction:")

        print(
            prediction.model_dump_json(indent=4)
        )

        print("Expected category:", ticket["expected"])

        print("Category correct:", correct)

        print("-" * 70)

    total = len(TICKETS)

    return {
        "mode": mode,
        "total": total,
        "request_failures": request_failures,
        "json_validity": json_valid_count / total,
        "schema_validity": schema_valid_count / total,
        "category_accuracy": correct_count / total,
        "truncation_rate": truncated_count / total,
        "mean_latency": (
            sum(latencies) / len(latencies)
            if latencies
            else None
        ),
    }


def display_summary(results: list[dict]) -> None:
    """Display comparison across generation modes."""

    print("\n" + "=" * 85)

    print("FINAL COMPARISON")

    print("=" * 85)

    print(
        f"{'Mode':<12}"
        f"{'JSON':>12}"
        f"{'Schema':>12}"
        f"{'Accuracy':>12}"
        f"{'Truncated':>12}"
        f"{'Failures':>12}"
        f"{'Latency':>12}"
    )

    print("-" * 85)

    for result in results:

        latency = result["mean_latency"]

        latency_text = (
            f"{latency:.3f}s"
            if latency is not None
            else "N/A"
        )

        print(
            f"{result['mode']:<12}"
            f"{result['json_validity']:>11.1%} "
            f"{result['schema_validity']:>11.1%} "
            f"{result['category_accuracy']:>11.1%} "
            f"{result['truncation_rate']:>11.1%} "
            f"{result['request_failures']:>12}"
            f"{latency_text:>12}"
        )


def main() -> None:
    """Compare all three generation modes."""

    print("Model:", MODEL)

    print("\n=== PYDANTIC-GENERATED JSON SCHEMA ===")

    schema = TicketClassification.model_json_schema()

    print(
        json.dumps(
            schema,
            indent=4,
        )
    )

    print("\nWarming up model...")

    warmup_payload = {
        "model": MODEL,

        "messages": [
            {
                "role": "user",
                "content": "Say hello.",
            }
        ],

        "stream": False,

        "options": {
            "temperature": 0.0,
            "num_ctx": 4096,
            "num_predict": 32,
        },
    }

    response = requests.post(
        URL,
        json=warmup_payload,
        timeout=(5, 120),
    )

    response.raise_for_status()

    results = []

    for mode in ["prompt", "json", "schema"]:

        result = run_experiment(mode)

        results.append(result)

    display_summary(results)


if __name__ == "__main__":
    main()