from collections import Counter
from time import perf_counter

import requests


OLLAMA_URL = "http://localhost:11434/api/chat"

# MODEL = "qwen3:4b"

MODEL = "qwen3:4b-instruct"


REPETITIONS = 10

VALID_LABELS = {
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

Return only the category name in lowercase.
Do not provide explanations.
""".strip()


TICKET = """
I paid for my internet package yesterday.
The money was deducted from my balance,
but I still cannot access the internet.
""".strip()


def classify_ticket(
    ticket: str,
    temperature: float,
    seed: int,
) -> tuple[str, float]:
    """Classify one ticket and measure client-side latency."""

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
        "think": False,
        "options": {
            "temperature": temperature,
            "seed": seed,
            "top_k": 20,
            "top_p": 0.95,
            "num_ctx": 4096,
            "num_predict": 16,
        },
    }

    start = perf_counter()

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=120,
    )

    response.raise_for_status()

    result = response.json()

    latency = perf_counter() - start

    prediction = result["message"]["content"].strip()

    return prediction, latency


def run_experiment(
    name: str,
    temperature: float,
    fixed_seed: bool,
) -> None:
    """Evaluate prediction consistency across repeated requests."""

    predictions = []
    latencies = []

    invalid_count = 0
    failure_count = 0

    print(f"\n{'=' * 60}")
    print(f"Experiment: {name}")
    print(f"Temperature: {temperature}")
    print(f"Fixed seed: {fixed_seed}")
    print("=" * 60)

    for run in range(REPETITIONS):

        seed = 42 if fixed_seed else 1000 + run

        try:
            prediction, latency = classify_ticket(
                ticket=TICKET,
                temperature=temperature,
                seed=seed,
            )

        except requests.RequestException as error:
            failure_count += 1
            print(f"Run {run + 1}: Request failed: {error}")
            continue

        latencies.append(latency)

        if prediction in VALID_LABELS:
            predictions.append(prediction)
        else:
            invalid_count += 1

        print(
            f"Run {run + 1:>2} | "
            f"Seed: {seed:>4} | "
            f"Prediction: {prediction!r} | "
            f"Latency: {latency:.3f}s"
        )

    counts = Counter(predictions)

    completed = len(latencies)

    print("\n--- Results ---")
    print(f"Valid predictions: {len(predictions)}")
    print(f"Invalid outputs: {invalid_count}")
    print(f"Request failures: {failure_count}")
    print(f"Distribution: {dict(counts)}")

    if predictions:

        most_common, frequency = counts.most_common(1)[0]

        consistency = frequency / len(predictions)

        print(f"Most common label: {most_common}")
        print(f"Consistency: {consistency:.2%}")

    else:
        print("Consistency: N/A")

    if completed:

        invalid_rate = invalid_count / completed

        average_latency = sum(latencies) / completed

        print(f"Invalid output rate: {invalid_rate:.2%}")
        print(f"Average latency: {average_latency:.3f}s")


def main() -> None:
    """Run four controlled generation experiments."""

    print("Warming up model...")

    classify_ticket(
        ticket="My account is locked.",
        temperature=0.0,
        seed=42,
    )

    experiments = [
        ("A - Greedy", 0.0, False),
        ("B - Fixed seed", 0.7, True),
        ("C - Variable seed", 0.7, False),
        ("D - High temperature", 1.2, False),
    ]

    for name, temperature, fixed_seed in experiments:

        run_experiment(
            name=name,
            temperature=temperature,
            fixed_seed=fixed_seed,
        )


if __name__ == "__main__":
    main()