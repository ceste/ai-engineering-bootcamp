import json

import requests


BASE_URL = "http://localhost:11434"


def inspect_server() -> None:
    """Retrieve and display Ollama server information."""

    response = requests.get(
        f"{BASE_URL}/api/version",
        timeout=10,
    )

    print("=== SERVER INFORMATION ===")
    print("Status:", response.status_code)
    print("Content type:", response.headers.get("Content-Type"))
    print("Raw response:", response.text)
    print("Response type:", type(response))

    response.raise_for_status()

    data = response.json()

    print("Parsed response:", data)
    print("Parsed type:", type(data))
    print("Server version:", data["version"])


def inspect_models() -> None:
    """Retrieve installed Ollama models."""

    response = requests.get(
        f"{BASE_URL}/api/tags",
        timeout=10,
    )

    response.raise_for_status()

    data = response.json()

    models = data["models"]

    print("\n=== INSTALLED MODELS ===")

    print("Response type:", type(data))
    print("Models type:", type(models))
    print("Number of models:", len(models))

    for model in models:

        size_gb = model["size"] / 1_000_000_000

        print(
            f"{model['name']:<40}"
            f"{size_gb:>6.2f} GB"
        )


def inspect_inference() -> None:
    """Inspect an HTTP inference request and response."""

    payload = {
        "model": "qwen3:4b-instruct",
        "messages": [
            {
                "role": "system",
                "content": (
                    "Classify tickets into billing, "
                    "technical, account or other. "
                    "Return only the category."
                ),
            },
            {
                "role": "user",
                "content": "I was charged twice.",
            },
        ],
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_ctx": 4096,
            "num_predict": 32,
        },
    }

    response = requests.post(
        f"{BASE_URL}/api/chat",
        json=payload,
        timeout=120,
    )

    print("\n=== REQUEST INFORMATION ===")

    print("Method:", response.request.method)
    print("URL:", response.request.url)

    print(
        "Content type:",
        response.request.headers.get("Content-Type"),
    )

    print("\nRequest body:")

    print(
        json.dumps(
            json.loads(response.request.body),
            indent=4,
        )
    )

    print("\n=== RESPONSE INFORMATION ===")

    print("HTTP status:", response.status_code)
    print("HTTP reason:", response.reason)

    response.raise_for_status()

    data = response.json()

    print("\nComplete response:")

    print(
        json.dumps(
            data,
            indent=4,
        )
    )

    print("\n=== EXTRACTED INFORMATION ===")

    print("Model:", data["model"])
    print("Role:", data["message"]["role"])
    print("Prediction:", data["message"]["content"])
    print("Done:", data["done"])
    print("Done reason:", data.get("done_reason"))


def main() -> None:
    """Demonstrate HTTP communication with Ollama."""

    inspect_server()

    inspect_models()

    inspect_inference()


if __name__ == "__main__":
    main()