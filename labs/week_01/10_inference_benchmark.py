import json
import math
import time

from statistics import mean, median

import requests


CHAT_URL = "http://localhost:11434/api/chat"
GENERATE_URL = "http://localhost:11434/api/generate"

MODELS = [
    "qwen3:4b-instruct",
    "qwen3:8b",
]

REPETITIONS = 20

PROMPT = """
Explain how machine learning classification works
in approximately 80 words.

Use simple English and one practical example.
""".strip()


def percentile(
    values: list[float],
    p: float,
) -> float:
    """Calculate a percentile using the nearest-rank method."""

    if not values:
        raise ValueError("Values cannot be empty.")

    if not 0 < p <= 100:
        raise ValueError("Percentile must be in (0, 100].")

    ordered = sorted(values)

    rank = math.ceil(len(ordered) * p / 100)

    return ordered[rank - 1]


def unload_model(model: str) -> None:
    """Unload the specified model."""

    response = requests.post(
        GENERATE_URL,
        json={
            "model": model,
            "keep_alive": 0,
            "stream": False,
        },
        timeout=60,
    )

    response.raise_for_status()

    time.sleep(2)


def tokens_per_second(
    count: int,
    duration_ns: int,
) -> float:
    """Calculate throughput from nanosecond durations."""

    if duration_ns <= 0:
        return 0.0

    return count / (duration_ns / 1e9)


def benchmark_request(model: str) -> dict:
    """Measure one streaming inference request."""

    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": PROMPT,
            }
        ],
        "stream": True,
        "think": False,
        "options": {
            "temperature": 0.0,
            "seed": 42,
            "num_ctx": 4096,
            "num_predict": 160,
        },
    }

    start = time.perf_counter()

    first_token_time = None
    first_answer_time = None

    final_chunk = None

    answer_parts = []

    with requests.post(
        CHAT_URL,
        json=payload,
        stream=True,
        timeout=180,
    ) as response:

        response.raise_for_status()

        for line in response.iter_lines(chunk_size=1):

            if not line:
                continue

            chunk = json.loads(line)

            if "error" in chunk:
                raise RuntimeError(chunk["error"])

            message = chunk.get("message", {})

            content = message.get("content", "")
            thinking = message.get("thinking", "")

            elapsed = time.perf_counter() - start

            if first_token_time is None and (content or thinking):
                first_token_time = elapsed

            if first_answer_time is None and content:
                first_answer_time = elapsed

            if content:
                answer_parts.append(content)

            if chunk.get("done"):
                final_chunk = chunk
                break

    total_latency = time.perf_counter() - start

    if final_chunk is None:
        raise RuntimeError("Missing final response metadata.")

    if first_token_time is None or first_answer_time is None:
        raise RuntimeError("No visible answer received.")

    generated_tokens = final_chunk.get("eval_count", 0)

    generation_duration = final_chunk.get("eval_duration", 0)

    input_tokens = final_chunk.get("prompt_eval_count", 0)

    prompt_duration = final_chunk.get(
        "prompt_eval_duration", 0
    )

    return {
        "model": model,
        "ttft": first_token_time,
        "first_answer": first_answer_time,
        "latency": total_latency,
        "load_time": final_chunk.get("load_duration", 0) / 1e9,
        "server_time": final_chunk.get("total_duration", 0) / 1e9,
        "input_tokens": input_tokens,
        "generated_tokens": generated_tokens,
        "generation_tps": tokens_per_second(
            generated_tokens,
            generation_duration,
        ),
        "prompt_tps": tokens_per_second(
            input_tokens,
            prompt_duration,
        ),
        "done_reason": final_chunk.get("done_reason"),
        "answer": "".join(answer_parts),
    }


def summarize(results: list[dict]) -> None:
    """Summarize successful warm inference measurements."""

    if not results:
        print("No successful measurements.")
        return

    latencies = [r["latency"] for r in results]

    ttft = [r["ttft"] for r in results]

    first_answer = [r["first_answer"] for r in results]

    generation_tps = [
        r["generation_tps"] for r in results
    ]

    generated_tokens = [
        r["generated_tokens"] for r in results
    ]

    truncated = sum(
        r["done_reason"] == "length"
        for r in results
    )

    print("\n=== Warm Inference Summary ===")

    print(f"Successful requests: {len(results)}")

    print(
        f"Request success rate: "
        f"{len(results) / REPETITIONS:.2%}"
    )

    print(f"Mean TTFT: {mean(ttft):.3f}s")

    print(
        f"Mean first answer: "
        f"{mean(first_answer):.3f}s"
    )

    print(f"Mean latency: {mean(latencies):.3f}s")

    print(f"P50 latency: {median(latencies):.3f}s")

    print(
        f"P95 latency: "
        f"{percentile(latencies, 95):.3f}s"
    )

    print(f"Minimum latency: {min(latencies):.3f}s")

    print(f"Maximum latency: {max(latencies):.3f}s")

    print(
        f"Average generated tokens: "
        f"{mean(generated_tokens):.1f}"
    )

    print(
        f"Average generation speed: "
        f"{mean(generation_tps):.2f} tokens/s"
    )

    print(
        f"Truncation rate: "
        f"{truncated / len(results):.2%}"
    )


def main() -> None:
    """Benchmark cold and warm inference."""

    for model in MODELS:

        print("\n" + "=" * 60)
        print(f"Model: {model}")
        print("=" * 60)

        unload_model(model)

        try:

            print("\nRunning cold inference...")

            cold = benchmark_request(model)

            print(f"Cold TTFT: {cold['ttft']:.3f}s")

            print(
                f"Cold latency: "
                f"{cold['latency']:.3f}s"
            )

            print(
                f"Model load duration: "
                f"{cold['load_time']:.3f}s"
            )

            print(
                f"Prompt throughput: "
                f"{cold['prompt_tps']:.2f} tokens/s"
            )

            print(
                f"Generation throughput: "
                f"{cold['generation_tps']:.2f} tokens/s"
            )

            print("\nRunning warm inference...")

            results = []

            for run in range(REPETITIONS):

                try:
                    result = benchmark_request(model)

                except (
                    requests.RequestException,
                    RuntimeError,
                    json.JSONDecodeError,
                ) as error:

                    print(f"Run {run + 1} failed: {error}")
                    continue

                results.append(result)

                print(
                    f"Run {run + 1:>2} | "
                    f"TTFT={result['ttft']:.3f}s | "
                    f"Total={result['latency']:.3f}s | "
                    f"TPS={result['generation_tps']:.2f} | "
                    f"Tokens={result['generated_tokens']}"
                )

            summarize(results)

        finally:
            unload_model(model)


if __name__ == "__main__":
    main()