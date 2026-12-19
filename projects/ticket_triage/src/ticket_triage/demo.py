"""Live smoke test with a synthetic ticket."""

import os

from .ollama_client import OllamaClient


def main() -> None:
    """Run the same ticket with both output delivery modes."""
    client = OllamaClient(
        base_url=os.getenv("TRIAGE_BASE_URL", "http://localhost:11434"),
        model=os.getenv("TRIAGE_MODEL", "qwen3:4b-instruct"),
        timeout=float(os.getenv("TRIAGE_TIMEOUT", "60")),
        max_retries=int(os.getenv("TRIAGE_MAX_RETRIES", "2")),
    )
    messages = [
        {"role": "system", "content": "Return one lowercase label only: billing, technical, account, other."},
        {"role": "user", "content": "I was charged twice for the same subscription."},
    ]
    print("Model:", client.model)
    for stream in (False, True):
        print(f"Streaming={stream}: ", end="", flush=True)
        reply = client.chat(
            messages,
            emit=(lambda text: print(text, end="", flush=True)) if stream else None,
            max_tokens=int(os.getenv("TRIAGE_MAX_TOKENS", "256")),
            temperature=float(os.getenv("TRIAGE_TEMPERATURE", "0")),
            top_p=float(os.getenv("TRIAGE_TOP_P", "0.95")),
        )
        print("" if stream else reply.text)
        print(f"Attempts={reply.attempts}  Seconds={reply.elapsed_s:.3f}  Tokens={reply.generated_tokens}")
        if reply.text != "billing":
            print("Review prediction. Expected lowercase billing.")


if __name__ == "__main__":
    main()
