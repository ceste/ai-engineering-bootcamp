import requests


URL = "http://localhost:11434/api/chat"

MODEL = "qwen3:4b-instruct"

MAX_TURNS = 3

SYSTEM_PROMPT = """
You are a helpful assistant.

Use the conversation history when answering.

If information is unavailable, say that you do not know.
Keep your answers concise.
""".strip()


def generate_answer(
    messages: list[dict[str, str]],
) -> dict:
    """Generate an answer from the supplied conversation history."""

    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_ctx": 4096,
            "num_predict": 256,
        },
    }

    response = requests.post(
        URL,
        json=payload,
        timeout=120,
    )

    response.raise_for_status()

    return response.json()


def trim_history(
    history: list[dict[str, str]],
    max_turns: int,
) -> list[dict[str, str]]:
    """Keep the most recent complete conversation turns."""

    if max_turns < 0:
        raise ValueError("Maximum turns cannot be negative.")

    if max_turns == 0:
        return []

    return history[-2 * max_turns:]


def main() -> None:
    """Run an interactive chatbot with sliding-window memory."""

    system_message = {
        "role": "system",
        "content": SYSTEM_PROMPT,
    }

    history = []

    print("Local Qwen3 Chatbot")
    print("Commands: /exit, /reset, /history")
    print("-" * 50)

    while True:

        user_input = input("\nYou: ").strip()

        if not user_input:
            continue

        if user_input == "/exit":
            print("Conversation ended.")
            break

        if user_input == "/reset":
            history.clear()
            print("Conversation history cleared.")
            continue

        if user_input == "/history":

            print("\n=== Conversation History ===")

            for message in history:
                print(
                    f"{message['role']}: "
                    f"{message['content']}"
                )

            print(f"\nStored messages: {len(history)}")
            continue

        user_message = {
            "role": "user",
            "content": user_input,
        }

        messages = [
            system_message,
            *history,
            user_message,
        ]

        result = generate_answer(messages)

        if result.get("done_reason") == "length":
            print("Response truncated. History unchanged.")
            continue

        answer = result["message"]["content"].strip()

        assistant_message = {
            "role": "assistant",
            "content": answer,
        }

        history.append(user_message)
        history.append(assistant_message)

        history = trim_history(
            history,
            MAX_TURNS,
        )

        print(f"\nAssistant: {answer}")

        print(
            f"\n[Stored messages: {len(history)} | "
            f"Input tokens: {result.get('prompt_eval_count')} | "
            f"Output tokens: {result.get('eval_count')}]"
        )


if __name__ == "__main__":
    main()