"""Compare zero-shot and few-shot ticket classification."""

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


EXAMPLES = [
    {
        "text": "My credit card was charged incorrectly.",
        "category": "billing",
    },
    {
        "text": "My mobile data connection keeps disconnecting.",
        "category": "technical",
    },
    {
        "text": (
            "I cannot sign in even though "
            "my subscription is active."
        ),
        "category": "account",
    },
    {
        "text": "What time does your store open?",
        "category": "other",
    },
]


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
        "text": "Where is your nearest customer service center?",
        "expected": "other",
    },
    {
        "id": "T05",
        "text": "I would like to request a refund.",
        "expected": "billing",
    },
    {
        "id": "T06",
        "text": "My mobile application keeps crashing.",
        "expected": "technical",
    },
    {
        "id": "T07",
        "text": (
            "I paid for my internet package yesterday. "
            "The money was deducted, but I still cannot "
            "access the internet."
        ),
        "expected": "technical",
    },
    {
        "id": "T08",
        "text": (
            "I cannot log in after purchasing "
            "a new internet package."
        ),
        "expected": "account",
    },
    {
        "id": "T09",
        "text": "It is still not working. Please fix it.",
        "expected": "technical",
    },
    {
        "id": "T10",
        "text": (
            "My account has been suspended even though "
            "I already paid my outstanding bill."
        ),
        "expected": "account",
    },
]


def build_messages(
    ticket: str,
    examples: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Construct a classification prompt with demonstrations."""

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        }
    ]

    for example in examples:

        messages.append(
            {
                "role": "user",
                "content": example["text"],
            }
        )

        messages.append(
            {
                "role": "assistant",
                "content": example["category"],
            }
        )

    messages.append(
        {
            "role": "user",
            "content": ticket,
        }
    )

    return messages


def run_experiment(
    client: OllamaClient,
    name: str,
    examples: list[dict[str, str]],
) -> dict[str, str]:
    """Run a classification experiment."""

    predictions = {}

    correct_count = 0
    valid_count = 0
    latencies = []

    print("\n" + "=" * 70)
    print(f"Experiment: {name}")
    print(f"Number of examples: {len(examples)}")
    print("=" * 70)

    print(
        f"{'ID':<8}"
        f"{'Expected':<15}"
        f"{'Prediction':<15}"
        f"{'Correct':<12}"
        f"{'Latency':<10}"
    )

    print("-" * 70)

    for ticket in TICKETS:

        messages = build_messages(
            ticket["text"],
            examples,
        )

        reply = client.chat(
            messages,
            temperature=0.0,
            max_tokens=32,
        )

        prediction = reply.text.strip().lower()

        predictions[ticket["id"]] = prediction

        is_valid = prediction in CATEGORIES

        is_correct = prediction == ticket["expected"]

        if is_valid:
            valid_count += 1

        if is_correct:
            correct_count += 1

        latencies.append(reply.elapsed_s)

        print(
            f"{ticket['id']:<8}"
            f"{ticket['expected']:<15}"
            f"{prediction:<15}"
            f"{str(is_correct):<12}"
            f"{reply.elapsed_s:.3f}s"
        )

    total = len(TICKETS)

    print("\n--- Summary ---")
    print(f"Accuracy: {correct_count / total:.2%}")
    print(f"Valid output rate: {valid_count / total:.2%}")
    print(f"Average latency: {sum(latencies) / total:.3f}s")

    return predictions


def main() -> None:
    """Compare zero-shot and few-shot predictions."""

    client = OllamaClient(
        base_url="http://localhost:11434",
        model=MODEL,
        timeout=60,
        max_retries=2,
    )

    print("Warming up model...")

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

    zero_shot = run_experiment(
        client=client,
        name="Zero-shot",
        examples=[],
    )

    few_shot = run_experiment(
        client=client,
        name="Few-shot",
        examples=EXAMPLES,
    )

    print("\n=== CHANGED PREDICTIONS ===")

    changed_count = 0

    for ticket in TICKETS:

        ticket_id = ticket["id"]

        if zero_shot[ticket_id] != few_shot[ticket_id]:

            changed_count += 1

            print(
                f"{ticket_id}: "
                f"{zero_shot[ticket_id]} -> "
                f"{few_shot[ticket_id]} "
                f"(expected: {ticket['expected']})"
            )

    if changed_count == 0:
        print("No predictions changed.")

    print(f"\nTotal changed predictions: {changed_count}")


if __name__ == "__main__":
    main()