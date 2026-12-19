from statistics import mean
from time import perf_counter

import requests


URL = "http://localhost:11434/api/chat"


SYSTEM_PROMPT = """
You are a customer support ticket classifier.

Use these classification rules:

billing:
Incorrect charges, duplicate charges or failed refunds.

technical:
Connectivity or service failures after confirmed activation.

account:
Login, authentication, password or account access issues.

other:
Issues outside the above categories.

Return exactly one lowercase category name.

Allowed categories:
billing, technical, account, other.

Do not include an explanation in the final answer.
""".strip()


TICKETS = [
    {
        "id": "T01",
        "text": "I was charged twice for the same subscription.",
        "expected": "billing",
    },
    {
        "id": "T02",
        "text": (
            "My internet package is active, "
            "but I cannot connect to the internet."
        ),
        "expected": "technical",
    },
    {
        "id": "T03",
        "text": "I cannot log in after resetting my password.",
        "expected": "account",
    },
]


CONFIGURATIONS = [
    ("qwen3:4b-instruct", False),
    ("qwen3:4b", True),
    ("qwen3:8b", False),
    ("qwen3:8b", True),
]


VALID_LABELS = {
    "billing",
    "technical",
    "account",
    "other",
}


def unload_model(model: str) -> None:
    """Release a model from Ollama memory."""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": model,
            "keep_alive": 0,
            "stream": False,
        },
        timeout=60,
    )

    response.raise_for_status()


def load_model(model: str) -> None:
    """Load a model before conducting measurements."""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": model,
            "stream": False,
            "keep_alive": "10m",
            "options": {
                "num_ctx": 4096,
            },
        },
        timeout=180,
    )

    response.raise_for_status()


def classify_ticket(
    model: str,
    thinking: bool,
    ticket: str,
) -> dict:
    """Classify a ticket and collect inference metadata."""

    payload = {
        "model": model,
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
        "think": thinking,
        "options": {
            "temperature": 0.0,
            "seed": 42,
            "num_ctx": 4096,
            "num_predict": 1024,
            "top_k": 20,
            "top_p": 0.95,
        },
    }

    start = perf_counter()

    response = requests.post(
        URL,
        json=payload,
        timeout=240,
    )

    response.raise_for_status()

    data = response.json()

    latency = perf_counter() - start

    message = data["message"]

    prediction = message.get("content", "").strip()

    thinking_text = message.get("thinking") or ""

    return {
        "prediction": prediction,
        "latency": latency,
        "input_tokens": data.get("prompt_eval_count", 0),
        "generated_tokens": data.get("eval_count", 0),
        "thinking_chars": len(thinking_text),
        "done_reason": data.get("done_reason"),
    }


def run_experiment(
    model: str,
    thinking: bool,
) -> None:
    """Evaluate one model configuration."""

    print("\n" + "=" * 60)
    print(f"Model: {model}")
    print(f"Thinking: {thinking}")
    print("=" * 60)

    print("Loading model...")

    load_model(model)

    results = []

    try:

        for ticket in TICKETS:

            result = classify_ticket(
                model=model,
                thinking=thinking,
                ticket=ticket["text"],
            )

            prediction = result["prediction"]

            valid = prediction in VALID_LABELS

            truncated = result["done_reason"] == "length"

            correct = (
                valid
                and not truncated
                and prediction == ticket["expected"]
            )

            result["valid"] = valid
            result["truncated"] = truncated
            result["correct"] = correct

            results.append(result)

            print(f"\nTicket: {ticket['id']}")
            print(f"Expected: {ticket['expected']}")
            print(f"Prediction: {prediction[:100]!r}")
            print(f"Correct: {correct}")
            print(f"Input tokens: {result['input_tokens']}")
            print(f"Generated tokens: {result['generated_tokens']}")
            print(f"Thinking characters: {result['thinking_chars']}")
            print(f"Done reason: {result['done_reason']}")
            print(f"Latency: {result['latency']:.3f}s")

    finally:

        unload_model(model)

    accuracy = mean(
        result["correct"] for result in results
    )

    valid_rate = mean(
        result["valid"] for result in results
    )

    truncation_rate = mean(
        result["truncated"] for result in results
    )

    average_latency = mean(
        result["latency"] for result in results
    )

    average_tokens = mean(
        result["generated_tokens"] for result in results
    )

    print("\n--- Summary ---")

    print(f"Accuracy: {accuracy:.2%}")
    print(f"Valid label rate: {valid_rate:.2%}")
    print(f"Truncation rate: {truncation_rate:.2%}")
    print(f"Average latency: {average_latency:.3f}s")
    print(f"Average generated tokens: {average_tokens:.1f}")


def main() -> None:
    """Compare thinking and non-thinking configurations."""

    for model, thinking in CONFIGURATIONS:

        try:
            run_experiment(model, thinking)

        except requests.RequestException as error:
            print(f"Experiment failed: {error}")


if __name__ == "__main__":
    main()