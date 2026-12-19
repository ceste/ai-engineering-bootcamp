"""Evaluate explicit business rules for ticket classification."""

from ticket_triage.ollama_client import OllamaClient


MODEL = "qwen3:4b-instruct"

CATEGORIES = {
    "billing",
    "technical",
    "account",
    "other",
}


SYSTEM_PROMPT = """
# ROLE

You are a customer support ticket classifier
for a telecommunications company.

# TASK

Identify the primary customer problem and classify
the ticket into exactly one category.

# CATEGORY DEFINITIONS

billing:
Problems involving payments, incorrect charges,
unexpected deductions, refunds and financial disputes.

technical:
Problems involving internet connectivity, network
availability, application crashes, service activation
and service performance.

account:
Problems involving authentication, login, passwords,
account access and account suspension.

other:
General inquiries, store locations, operating hours
and requests outside the defined categories.

# DECISION RULES

1. Identify the primary unresolved customer problem.

2. If payment was successful but the purchased
   service is unavailable, select technical.

3. If the primary problem involves login,
   authentication or account suspension,
   select account even when a purchase is mentioned.

4. If the customer explicitly requests a refund
   or disputes a charge, select billing.

5. If the customer reports an unspecified failure
   without enough information, select technical
   for initial investigation.

6. If none of the categories apply, select other.

# OUTPUT REQUIREMENTS

Return exactly one lowercase category name.

Allowed values:
billing
technical
account
other

Do not provide explanations.
Do not include punctuation.
Do not include additional text.
""".strip()


DEVELOPMENT_TICKETS = [
    (
        "T01",
        "I was charged twice for my subscription.",
        "billing",
    ),
    (
        "T02",
        "My internet connection is extremely slow.",
        "technical",
    ),
    (
        "T03",
        "I forgot my password and cannot log in.",
        "account",
    ),
    (
        "T04",
        "Where is your nearest customer service center?",
        "other",
    ),
    (
        "T05",
        "I would like to request a refund.",
        "billing",
    ),
    (
        "T06",
        "My mobile application keeps crashing.",
        "technical",
    ),
    (
        "T07",
        "I paid for my internet package yesterday. "
        "The money was deducted, but I still cannot "
        "access the internet.",
        "technical",
    ),
    (
        "T08",
        "I cannot log in after purchasing "
        "a new internet package.",
        "account",
    ),
    (
        "T09",
        "It is still not working. Please fix it.",
        "technical",
    ),
    (
        "T10",
        "My account has been suspended even though "
        "I already paid my outstanding bill.",
        "account",
    ),
]


NEW_TICKETS = [
    (
        "T11",
        "My data package is active, but I cannot "
        "open any websites.",
        "technical",
    ),
    (
        "T12",
        "I received an OTP but the application "
        "keeps rejecting it during login.",
        "account",
    ),
    (
        "T13",
        "The internet was terrible yesterday. "
        "I want my money back.",
        "billing",
    ),
    (
        "T14",
        "Can I purchase a SIM card at the airport?",
        "other",
    ),
    (
        "T15",
        "My account is locked after several "
        "unsuccessful login attempts.",
        "account",
    ),
]


def build_messages(ticket: str) -> list[dict[str, str]]:
    """Build a classification request."""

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


def evaluate(
    client: OllamaClient,
    tickets: list[tuple[str, str, str]],
    dataset_name: str,
) -> None:
    """Evaluate classification performance."""

    correct_count = 0
    valid_count = 0
    latencies = []

    print("\n" + "=" * 70)
    print(f"Dataset: {dataset_name}")
    print(f"Number of tickets: {len(tickets)}")
    print("=" * 70)

    print(
        f"{'ID':<8}"
        f"{'Expected':<15}"
        f"{'Prediction':<15}"
        f"{'Correct':<12}"
        f"{'Latency':<10}"
    )

    print("-" * 70)

    for ticket_id, text, expected in tickets:

        messages = build_messages(text)

        reply = client.chat(
            messages,
            temperature=0.0,
            max_tokens=32,
        )

        prediction = reply.text.strip().lower()

        is_valid = prediction in CATEGORIES
        is_correct = prediction == expected

        if is_valid:
            valid_count += 1

        if is_correct:
            correct_count += 1

        latencies.append(reply.elapsed_s)

        print(
            f"{ticket_id:<8}"
            f"{expected:<15}"
            f"{prediction:<15}"
            f"{str(is_correct):<12}"
            f"{reply.elapsed_s:.3f}s"
        )

        if not is_correct:
            print(f"  Ticket: {text}")

    total = len(tickets)

    print("\n--- Summary ---")
    print(f"Correct predictions: {correct_count}/{total}")
    print(f"Accuracy: {correct_count / total:.2%}")
    print(f"Valid output rate: {valid_count / total:.2%}")
    print(f"Average latency: {sum(latencies) / total:.3f}s")


def main() -> None:
    """Run instruction-based classification."""

    client = OllamaClient(
        base_url="http://localhost:11434",
        model=MODEL,
        timeout=60,
        max_retries=2,
    )

    print(f"Model: {MODEL}")
    print("Prompt strategy: Explicit business rules")
    print(f"System prompt characters: {len(SYSTEM_PROMPT)}")

    print("\nWarming up model...")

    client.chat(
        [
            {
                "role": "user",
                "content": "Say hello.",
            }
        ],
        temperature=0.0,
        max_tokens=32,
    )

    evaluate(
        client,
        DEVELOPMENT_TICKETS,
        "Original development tickets",
    )

    evaluate(
        client,
        NEW_TICKETS,
        "Additional diagnostic tickets",
    )


if __name__ == "__main__":
    main()