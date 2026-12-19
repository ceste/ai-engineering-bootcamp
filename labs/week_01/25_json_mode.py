"""Compare prompt-based JSON generation with Ollama JSON mode."""

import json

from time import perf_counter

import requests


URL = "http://localhost:11434/api/chat"

MODEL = "qwen3:4b-instruct"

MAX_TOKENS = 128

# MAX_TOKENS = 10


CATEGORIES = {
    "billing",
    "technical",
    "account",
    "other",
}


PRIORITIES = {
    "low",
    "medium",
    "high",
}


SYSTEM_PROMPT = """
You are a telecommunications customer support classifier.

Analyze the customer ticket.

Return a JSON object containing exactly three fields.

1. category
   Allowed values: billing, technical, account, other.

2. priority
   Allowed values: low, medium, high.

3. requires_human_escalation
   A JSON boolean indicating whether human intervention
   is required.

Category definitions:

- billing: Payments, charges and refunds.
- technical: Connectivity and service availability.
- account: Login and authentication issues.
- other: General inquiries.

Return only the JSON object.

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
    json_mode: bool,
) -> dict:
    """Build an Ollama chat request."""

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

    if json_mode:
        payload["format"] = "json"

    return payload


def validate_schema(data: object) -> bool:
    """Manually validate the expected output structure."""

    if not isinstance(data, dict):
        return False

    required_fields = {
        "category",
        "priority",
        "requires_human_escalation",
    }

    if set(data) != required_fields:
        return False

    if not isinstance(data["category"], str):
        return False

    if data["category"] not in CATEGORIES:
        return False

    if not isinstance(data["priority"], str):
        return False

    if data["priority"] not in PRIORITIES:
        return False

    if not isinstance(
        data["requires_human_escalation"],
        bool,
    ):
        return False

    return True


def run_experiment(
    name: str,
    json_mode: bool,
) -> None:
    """Evaluate one JSON generation strategy."""

    json_valid_count = 0
    schema_valid_count = 0
    correct_count = 0
    truncated_count = 0
    failure_count = 0

    latencies = []

    print("\n" + "=" * 70)
    print(f"Experiment: {name}")
    print(f"JSON mode: {json_mode}")
    print(f"Maximum tokens: {MAX_TOKENS}")
    print("=" * 70)

    for ticket in TICKETS:

        payload = build_payload(
            ticket=ticket["text"],
            json_mode=json_mode,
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

            failure_count += 1

            print(f"Request failed: {error}")

            continue

        latency = perf_counter() - start

        latencies.append(latency)

        done_reason = result.get("done_reason")

        generated_tokens = result.get("eval_count")

        print("\n--- Raw model output ---")

        print(repr(content))

        print("\n--- Response metadata ---")

        print("HTTP response type:", type(result))
        print("Model content type:", type(content))
        print("Done reason:", done_reason)
        print("Generated tokens:", generated_tokens)
        print(f"Latency: {latency:.3f}s")

        if done_reason == "length":

            truncated_count += 1

            print("Warning: Generation was truncated.")

        try:

            parsed = json.loads(content)

        except (json.JSONDecodeError, TypeError) as error:

            print("\nJSON valid: False")
            print("Parsing error:", error)
            print("-" * 70)

            continue

        json_valid_count += 1

        print("\n--- Parsed model output ---")

        print(
            json.dumps(
                parsed,
                indent=4,
                ensure_ascii=False,
            )
        )

        print("\nParsed type:", type(parsed))
        print("JSON valid: True")

        schema_valid = validate_schema(parsed)

        print("Schema valid:", schema_valid)

        if schema_valid:

            schema_valid_count += 1

            prediction = parsed["category"]

            correct = (
                prediction == ticket["expected"]
            )

            if correct:
                correct_count += 1

            print("Expected category:", ticket["expected"])
            print("Predicted category:", prediction)
            print("Category correct:", correct)

        print("-" * 70)

    total = len(TICKETS)

    print("\n=== SUMMARY ===")

    print(f"Total tickets: {total}")
    print(f"Request failures: {failure_count}")

    print(
        f"JSON validity rate: "
        f"{json_valid_count / total:.2%}"
    )

    print(
        f"Schema validity rate: "
        f"{schema_valid_count / total:.2%}"
    )

    print(
        f"Category accuracy: "
        f"{correct_count / total:.2%}"
    )

    print(
        f"Truncation rate: "
        f"{truncated_count / total:.2%}"
    )

    if latencies:

        print(
            f"Average latency: "
            f"{sum(latencies) / len(latencies):.3f}s"
        )


def main() -> None:
    """Run both JSON generation experiments."""

    print("Model:", MODEL)

    print("Warming up model...")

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

    run_experiment(
        name="A - Prompt-based JSON",
        json_mode=False,
    )

    run_experiment(
        name="B - Ollama JSON mode",
        json_mode=True,
    )


if __name__ == "__main__":
    main()