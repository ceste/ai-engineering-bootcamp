"""Experiment with zero-shot support ticket classification."""

from ticket_triage.ollama_client import OllamaClient


MODEL = "qwen3:4b-instruct"

CATEGORIES = {
    "billing",
    "technical",
    "account",
    "other",
}


SYSTEM_PROMPT = """
You are a customer support ticket classifier.

Classify the customer ticket into exactly one category:

- billing
- technical
- account
- other

Return only the lowercase category name.
Do not provide explanations.
""".strip()


TICKETS = [
    {
        "id": "T01",
        "text": "I was charged twice for my subscription.",
    },
    {
        "id": "T02",
        "text": "My internet connection is extremely slow.",
    },
    {
        "id": "T03",
        "text": "I forgot my password and cannot log in.",
    },
    {
        "id": "T04",
        "text": "Where is your nearest customer service center?",
    },
    {
        "id": "T05",
        "text": "I would like to request a refund.",
    },
    {
        "id": "T06",
        "text": "My mobile application keeps crashing.",
    },
    {
        "id": "T07",
        "text": (
            "I paid for my internet package yesterday. "
            "The money was deducted, but I still cannot "
            "access the internet."
        ),
    },
    {
        "id": "T08",
        "text": (
            "I cannot log in after purchasing "
            "a new internet package."
        ),
    },
    {
        "id": "T09",
        "text": "It is still not working. Please fix it.",
    },
    {
        "id": "T10",
        "text": (
            "My account has been suspended even though "
            "I already paid my outstanding bill."
        ),
    },
]


def build_messages(ticket: str) -> list[dict[str, str]]:
    """Build a zero-shot classification request."""

    return [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": ticket,
        },
    ]


def main() -> None:
    """Run zero-shot classification experiments."""

    client = OllamaClient(
        base_url="http://localhost:11434",
        model=MODEL,
        timeout=60,
        max_retries=2,
    )

    valid_count = 0
    latencies = []

    print("=== ZERO-SHOT CLASSIFICATION ===")
    print(f"Model: {MODEL}")
    print(f"Tickets: {len(TICKETS)}")
    print()

    for ticket in TICKETS:

        messages = build_messages(ticket["text"])

        reply = client.chat(
            messages,
            temperature=0.0,
            max_tokens=32,
        )

        raw_prediction = reply.text

        prediction = raw_prediction.strip().lower()

        is_valid = prediction in CATEGORIES

        if is_valid:
            valid_count += 1

        latencies.append(reply.elapsed_s)

        print(f"Ticket ID: {ticket['id']}")
        print(f"Ticket: {ticket['text']}")
        print(f"Raw prediction: {raw_prediction!r}")
        print(f"Normalized prediction: {prediction}")
        print(f"Valid category: {is_valid}")
        print(f"Generated tokens: {reply.generated_tokens}")
        print(f"Latency: {reply.elapsed_s:.3f}s")
        print("-" * 65)

    total = len(TICKETS)

    print("\n=== SUMMARY ===")
    print(f"Total tickets: {total}")
    print(f"Valid predictions: {valid_count}")
    print(f"Invalid predictions: {total - valid_count}")
    print(f"Valid output rate: {valid_count / total:.2%}")
    print(f"Average latency: {sum(latencies) / total:.3f}s")


if __name__ == "__main__":
    main()