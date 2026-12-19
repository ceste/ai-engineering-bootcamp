import requests


BASE_URL = "http://localhost:11434"

MODEL = "qwen3:4b-instruct"

SYSTEM_PROMPT = """
You are a customer support ticket classifier.

Classify the ticket into exactly one category:

- billing
- technical
- account
- other

Return only the lowercase category name.
""".strip()


TICKET = "I was charged twice for my subscription."


OPTIONS = {
    "temperature": 0.0,
    "seed": 42,
    "num_ctx": 4096,
    "num_predict": 32,
}


def generate_request() -> dict:
    """Submit a prompt using the generate endpoint."""

    payload = {
        "model": MODEL,
        "system": SYSTEM_PROMPT,
        "prompt": TICKET,
        "stream": False,
        "options": OPTIONS,
    }

    response = requests.post(
        f"{BASE_URL}/api/generate",
        json=payload,
        timeout=120,
    )

    response.raise_for_status()

    return response.json()


def chat_request() -> dict:
    """Submit structured messages using the chat endpoint."""

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": TICKET,
            },
        ],
        "stream": False,
        "options": OPTIONS,
    }

    response = requests.post(
        f"{BASE_URL}/api/chat",
        json=payload,
        timeout=120,
    )

    response.raise_for_status()

    return response.json()


def main() -> None:
    """Compare the two native Ollama generation endpoints."""

    generate_data = generate_request()

    chat_data = chat_request()

    generate_prediction = generate_data["response"].strip()

    chat_prediction = chat_data["message"]["content"].strip()

    print("=== GENERATE ENDPOINT ===")

    print("Available keys:", list(generate_data))
    print("Prediction:", repr(generate_prediction))
    print("Input tokens:", generate_data["prompt_eval_count"])
    print("Generated tokens:", generate_data["eval_count"])
    print("Done reason:", generate_data.get("done_reason"))

    print("\n=== CHAT ENDPOINT ===")

    print("Available keys:", list(chat_data))
    print("Prediction:", repr(chat_prediction))
    print("Input tokens:", chat_data["prompt_eval_count"])
    print("Generated tokens:", chat_data["eval_count"])
    print("Done reason:", chat_data.get("done_reason"))

    print("\n=== COMPARISON ===")

    print(
        "Identical prediction:",
        generate_prediction == chat_prediction,
    )


if __name__ == "__main__":
    main()