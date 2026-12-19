"""Explore JSON serialization, parsing and validation failures."""

import json

from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIRECTORY = (
    REPOSITORY_ROOT / "outputs" / "json_lab"
)


def demonstrate_serialization() -> None:
    """Convert a Python dictionary into JSON text."""

    print("\n=== 1. SERIALIZATION ===")

    ticket = {
        "ticket_id": "T001",
        "category": "billing",
        "priority": "high",
        "requires_human_escalation": True,
        "assigned_agent": None,
        "tags": [
            "payment",
            "duplicate_charge",
        ],
    }

    print("\nOriginal Python object:")
    print(ticket)

    print("\nPython type:")
    print(type(ticket))

    json_text = json.dumps(
        ticket,
        indent=4,
        ensure_ascii=False,
    )

    print("\nSerialized JSON:")
    print(json_text)

    print("\nSerialized type:")
    print(type(json_text))


def demonstrate_deserialization() -> None:
    """Convert JSON text into a Python dictionary."""

    print("\n=== 2. DESERIALIZATION ===")

    raw_response = """
    {
        "category": "technical",
        "priority": "medium",
        "requires_human_escalation": false,
        "assigned_agent": null
    }
    """

    print("\nRaw response:")
    print(raw_response)

    print("Raw response type:")
    print(type(raw_response))

    parsed = json.loads(raw_response)

    print("\nParsed response:")
    print(parsed)

    print("\nParsed response type:")
    print(type(parsed))

    print("\nIndividual field types:")

    for key, value in parsed.items():

        print(
            f"{key:<30}"
            f"{str(value):<15}"
            f"{type(value).__name__}"
        )


def demonstrate_nested_json() -> None:
    """Access nested JSON fields and arrays."""

    print("\n=== 3. NESTED JSON ===")

    raw_response = """
    {
        "ticket_id": "T002",
        "customer": {
            "customer_id": "C001",
            "segment": "premium"
        },
        "classification": {
            "category": "billing",
            "priority": "high"
        },
        "tags": [
            "payment",
            "refund",
            "duplicate_charge"
        ]
    }
    """

    parsed = json.loads(raw_response)

    print(
        "Customer segment:",
        parsed["customer"]["segment"],
    )

    print(
        "Category:",
        parsed["classification"]["category"],
    )

    print(
        "Priority:",
        parsed["classification"]["priority"],
    )

    print(
        "First tag:",
        parsed["tags"][0],
    )

    print("\nAll tags:")

    for tag in parsed["tags"]:
        print(f"- {tag}")


def demonstrate_parsing_failures() -> None:
    """Demonstrate common malformed JSON responses."""

    print("\n=== 4. PARSING FAILURES ===")

    examples = {
        "Valid JSON": (
            '{"category": "billing"}'
        ),

        "Single quotes": (
            "{'category': 'billing'}"
        ),

        "Trailing comma": (
            '{"category": "billing",}'
        ),

        "Python boolean": (
            '{"escalate": True}'
        ),

        "Missing closing brace": (
            '{"category": "billing"'
        ),

        "Extra explanation": (
            'Here is the result: {"category": "billing"}'
        ),

        "Markdown code block": (
            '```json\n{"category": "billing"}\n```'
        ),

        "Empty response": "",
    }

    for name, response in examples.items():

        print(f"\nCase: {name}")
        print(f"Raw response: {response!r}")

        try:

            parsed = json.loads(response)

            print("Parsing successful.")
            print("Result:", parsed)

        except json.JSONDecodeError as error:

            print("Parsing failed.")
            print("Reason:", error.msg)
            print("Line:", error.lineno)
            print("Column:", error.colno)


def demonstrate_validation_levels() -> None:
    """Distinguish JSON syntax from classification correctness."""

    print("\n=== 5. VALIDATION LEVELS ===")

    ticket = "I was charged twice for my subscription."

    expected = "billing"

    allowed_categories = {
        "billing",
        "technical",
        "account",
        "other",
    }

    responses = [
        '{"category": "billing"}',
        '{"category": "technical"}',
        '{"category": "payment"}',
        '{"category": 123}',
        '{"priority": "high"}',
        '{"category": "billing",}',
        '{"category": null}',
        '{"category": "BILLING"}',
        '{"category": "billing", "priority": "high"}',
        '["billing"]',
    ]

    print("\nTicket:", ticket)
    print("Expected category:", expected)

    for response in responses:

        print(f"\nResponse: {response}")

        try:

            parsed = json.loads(response)

        except json.JSONDecodeError:

            print("JSON valid: False")
            print("Schema valid: N/A")
            print("Prediction correct: N/A")

            continue

        print("JSON valid: True")

        schema_valid = (
            isinstance(parsed, dict)
            and isinstance(parsed.get("category"), str)
            and parsed["category"] in allowed_categories
        )

        print("Schema valid:", schema_valid)

        if schema_valid:

            correct = parsed["category"] == expected

            print("Prediction correct:", correct)

        else:

            print("Prediction correct: N/A")


def demonstrate_file_operations() -> None:
    """Save and reload a JSON document."""

    print("\n=== 6. JSON FILE OPERATIONS ===")

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = OUTPUT_DIRECTORY / "sample_ticket.json"

    ticket = {
        "ticket_id": "T003",
        "category": "account",
        "priority": "medium",
        "requires_human_escalation": False,
    }

    if not path.exists():

        with path.open("x", encoding="utf-8") as file:

            json.dump(
                ticket,
                file,
                indent=4,
                ensure_ascii=False,
            )

    with path.open("r", encoding="utf-8") as file:

        reloaded_ticket = json.load(file)

    print("File location:", path)
    print("Reloaded ticket:", reloaded_ticket)

    print(
        "Matches original:",
        ticket == reloaded_ticket,
    )


def main() -> None:
    """Run all JSON demonstrations."""

    demonstrate_serialization()

    demonstrate_deserialization()

    demonstrate_nested_json()

    demonstrate_parsing_failures()

    demonstrate_validation_levels()

    demonstrate_file_operations()


if __name__ == "__main__":
    main()