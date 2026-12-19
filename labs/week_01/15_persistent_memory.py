import json
from pathlib import Path

import requests


URL = "http://localhost:11434/api/chat"

MODEL = "qwen3:4b-instruct"

MEMORY_FILE = Path("outputs/week_01/user_memory.json")


def save_memory(memory: dict[str, str]) -> None:
    """Persist a local demonstration profile."""

    MEMORY_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with MEMORY_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            memory,
            file,
            indent=4,
        )


def load_memory() -> dict[str, str]:
    """Load a previously saved profile."""

    if not MEMORY_FILE.exists():
        return {}

    with MEMORY_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


def ask(
    question: str,
    memory: dict[str, str],
) -> str:
    """Answer a question using stored profile information."""

    profile = json.dumps(memory, indent=4)

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant. "
                "Use the supplied profile as factual data. "
                "If the requested information is unavailable, "
                "say UNKNOWN. Keep answers concise."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Profile data:\n{profile}\n\n"
                f"Question:\n{question}"
            ),
        },
    ]

    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_ctx": 4096,
            "num_predict": 100,
        },
    }

    response = requests.post(
        URL,
        json=payload,
        timeout=120,
    )

    response.raise_for_status()

    return response.json()["message"]["content"]


def main() -> None:
    """Demonstrate persistent structured memory."""

    memory = load_memory()

    print("Loaded memory:", memory)

    if not memory:

        name = input("Enter a demonstration name: ")

        favorite_number = input(
            "Enter a favorite number: "
        )

        memory = {
            "name": name,
            "favorite_number": favorite_number,
        }

        save_memory(memory)

        print("Memory saved successfully.")

    while True:

        question = input("\nYou: ").strip()

        if question == "/exit":
            break

        if not question:
            continue

        answer = ask(question, memory)

        print(f"Assistant: {answer}")


if __name__ == "__main__":
    main()