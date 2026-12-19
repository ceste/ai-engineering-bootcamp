import json
from time import perf_counter

import requests


URL = "http://localhost:11434/api/chat"

MODEL = "qwen3:4b-instruct"


PROMPT = """
Explain the difference between machine learning
and traditional programming.

Use approximately 100 words and one simple example.
""".strip()


def build_payload(stream: bool) -> dict:
    """Build a common inference request."""

    return {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": PROMPT,
            }
        ],
        "stream": stream,
        "options": {
            "temperature": 0.0,
            "seed": 42,
            "num_ctx": 4096,
            "num_predict": 256,
        },
    }


def non_streaming() -> str:
    """Receive the complete response before displaying it."""

    payload = build_payload(stream=False)

    start = perf_counter()

    response = requests.post(
        URL,
        json=payload,
        timeout=120,
    )

    response.raise_for_status()

    data = response.json()

    answer = data["message"]["content"]

    elapsed = perf_counter() - start

    print(answer)

    print(f"\nTotal latency: {elapsed:.3f}s")
    print(f"Done reason: {data.get('done_reason')}")

    return answer


def streaming() -> str:
    """Display response chunks as they arrive."""

    payload = build_payload(stream=True)

    start = perf_counter()

    first_content_time = None

    answer_parts = []

    final_chunk = None

    chunk_count = 0

    with requests.post(
        URL,
        json=payload,
        stream=True,
        timeout=120,
    ) as response:

        response.raise_for_status()

        for line in response.iter_lines(chunk_size=1):

            if not line:
                continue

            chunk = json.loads(line)

            if "error" in chunk:
                raise RuntimeError(chunk["error"])

            content = chunk.get(
                "message", {}
            ).get("content", "")

            if content:

                if first_content_time is None:
                    first_content_time = perf_counter() - start

                answer_parts.append(content)

                chunk_count += 1

                print(content, end="", flush=True)

            if chunk.get("done"):
                final_chunk = chunk
                break

    elapsed = perf_counter() - start

    if final_chunk is None:
        raise RuntimeError("Incomplete response stream.")

    answer = "".join(answer_parts)

    if first_content_time is None:
        raise RuntimeError("No answer content received.")

    print("\n")

    print(f"First content: {first_content_time:.3f}s")
    print(f"Total latency: {elapsed:.3f}s")
    print(f"Content chunks: {chunk_count}")
    print(f"Generated tokens: {final_chunk.get('eval_count')}")
    print(f"Done reason: {final_chunk.get('done_reason')}")

    return answer


def main() -> None:
    """Compare streaming and non-streaming generation."""

    print("=== NON-STREAMING ===\n")

    answer_a = non_streaming()

    print("\n=== STREAMING ===\n")

    answer_b = streaming()

    print("\n=== COMPARISON ===")

    print("Identical answers:", answer_a == answer_b)

    print("Non-streaming characters:", len(answer_a))

    print("Streaming characters:", len(answer_b))


if __name__ == "__main__":
    main()