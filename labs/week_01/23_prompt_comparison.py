"""Compare prompt versions using a shared evaluation dataset."""

import hashlib
import json
import math
import random
import runpy

from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from uuid import uuid4

import requests

from ticket_triage.config_loader import load_config
from ticket_triage.ollama_client import OllamaClient
from ticket_triage.prompt_loader import PromptLoader


MODEL = "qwen3:4b-instruct"

PROMPT_NAME = "classification"
CONFIG_NAME = "telecommunications"

VERSIONS = [
    "v1.0.0",
    "v1.1.0",
    "v1.2.0",
]

TEMPERATURE = 0.0
MAX_TOKENS = 32
TOP_P = 0.95

REPETITIONS = 3
RANDOM_SEED = 42

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIRECTORY = (
    REPOSITORY_ROOT / "outputs" / "evaluations"
)


def calculate_hash(text: str) -> str:
    """Calculate the SHA-256 digest of a string."""

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def load_tickets() -> list[tuple[str, str, str]]:
    """Load development tickets from the previous lab."""

    script = (
        REPOSITORY_ROOT
        / "labs"
        / "week_01"
        / "19_instruction_design.py"
    )

    namespace = runpy.run_path(str(script))

    tickets = (
        namespace["DEVELOPMENT_TICKETS"]
        + namespace["NEW_TICKETS"]
    )

    ticket_ids = [
        ticket_id
        for ticket_id, _, _ in tickets
    ]

    if not tickets:
        raise ValueError("Evaluation dataset is empty.")

    if len(ticket_ids) != len(set(ticket_ids)):
        raise ValueError("Duplicate ticket IDs detected.")

    return tickets


def calculate_p95(values: list[float]) -> float:
    """Calculate the nearest-rank 95th percentile."""

    ordered = sorted(values)

    position = math.ceil(0.95 * len(ordered))

    return ordered[position - 1]


def prepare_prompts(loader, config) -> dict:
    """Load and render all candidate prompts."""

    prompts = {}

    variables = config.to_prompt_variables()

    for version in VERSIONS:

        template = loader.load(
            PROMPT_NAME,
            version,
        )

        rendered = template.render(**variables)

        prompts[version] = {
            "content": rendered,
            "template_hash": template.template_hash,
            "rendered_hash": calculate_hash(rendered),
            "characters": len(rendered),
        }

    return prompts


def build_schedule(tickets: list) -> list:
    """Build a reproducible randomized execution schedule."""

    schedule = []

    for repetition in range(1, REPETITIONS + 1):

        for version in VERSIONS:

            for ticket_id, text, expected in tickets:

                schedule.append(
                    {
                        "repetition": repetition,
                        "version": version,
                        "ticket_id": ticket_id,
                        "text": text,
                        "expected": expected,
                    }
                )

    rng = random.Random(RANDOM_SEED)

    rng.shuffle(schedule)

    return schedule


def run_inference(
    client: OllamaClient,
    task: dict,
    prompts: dict,
    categories: list[str],
) -> dict:
    """Run one classification and capture its outcome."""

    version = task["version"]

    messages = [
        {
            "role": "system",
            "content": prompts[version]["content"],
        },
        {
            "role": "user",
            "content": task["text"],
        },
    ]

    start = perf_counter()

    try:

        reply = client.chat(
            messages,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            top_p=TOP_P,
        )

    except (requests.RequestException, RuntimeError, ValueError) as error:

        return {
            **task,
            "success": False,
            "raw_prediction": None,
            "prediction": None,
            "valid": False,
            "correct": False,
            "latency_seconds": perf_counter() - start,
            "generated_tokens": None,
            "attempts": None,
            "error": str(error),
        }

    prediction = reply.text.strip().lower()

    return {
        **task,
        "success": True,
        "raw_prediction": reply.text,
        "prediction": prediction,
        "valid": prediction in categories,
        "correct": prediction == task["expected"],
        "latency_seconds": reply.elapsed_s,
        "generated_tokens": reply.generated_tokens,
        "attempts": reply.attempts,
        "error": None,
    }


def calculate_metrics(results: list[dict]) -> dict:
    """Calculate quality and performance metrics."""

    total = len(results)

    successful = [
        result
        for result in results
        if result["success"]
    ]

    latencies = [
        result["latency_seconds"]
        for result in successful
    ]

    correct_count = sum(
        result["correct"]
        for result in results
    )

    valid_count = sum(
        result["valid"]
        for result in results
    )

    ticket_ids = {
        result["ticket_id"]
        for result in results
    }

    consistent_count = 0

    for ticket_id in ticket_ids:

        ticket_results = [
            result
            for result in results
            if result["ticket_id"] == ticket_id
        ]

        predictions = {
            result["prediction"]
            for result in ticket_results
        }

        all_valid = all(
            result["valid"]
            for result in ticket_results
        )

        if (
            len(ticket_results) == REPETITIONS
            and all_valid
            and len(predictions) == 1
        ):
            consistent_count += 1

    return {
        "total_requests": total,
        "successful_requests": len(successful),
        "failed_requests": total - len(successful),
        "accuracy": correct_count / total,
        "valid_output_rate": valid_count / total,
        "success_rate": len(successful) / total,
        "consistency": consistent_count / len(ticket_ids),
        "mean_latency": mean(latencies) if latencies else None,
        "p50_latency": median(latencies) if latencies else None,
        "p95_latency": calculate_p95(latencies) if latencies else None,
    }


def display_comparison(
    summaries: dict,
    prompts: dict,
) -> None:
    """Display the prompt comparison table."""

    print("\n" + "=" * 100)
    print("PROMPT COMPARISON")
    print("=" * 100)

    print(
        f"{'Version':<12}"
        f"{'Chars':>8}"
        f"{'Accuracy':>12}"
        f"{'Valid':>10}"
        f"{'Success':>10}"
        f"{'Consistent':>13}"
        f"{'Mean ms':>11}"
        f"{'P50 ms':>10}"
        f"{'P95 ms':>10}"
    )

    print("-" * 100)

    for version, metrics in summaries.items():

        mean_latency = metrics["mean_latency"]
        p50_latency = metrics["p50_latency"]
        p95_latency = metrics["p95_latency"]

        mean_ms = (
            f"{mean_latency * 1000:.1f}"
            if mean_latency is not None
            else "N/A"
        )

        p50_ms = (
            f"{p50_latency * 1000:.1f}"
            if p50_latency is not None
            else "N/A"
        )

        p95_ms = (
            f"{p95_latency * 1000:.1f}"
            if p95_latency is not None
            else "N/A"
        )

        print(
            f"{version:<12}"
            f"{prompts[version]['characters']:>8}"
            f"{metrics['accuracy']:>11.1%} "
            f"{metrics['valid_output_rate']:>9.1%} "
            f"{metrics['success_rate']:>9.1%} "
            f"{metrics['consistency']:>12.1%} "
            f"{mean_ms:>11}"
            f"{p50_ms:>10}"
            f"{p95_ms:>10}"
        )


def display_ticket_analysis(
    tickets: list,
    results: list[dict],
) -> None:
    """Display predictions for each ticket and version."""

    print("\n=== TICKET-LEVEL COMPARISON ===\n")

    print(
        f"{'ID':<8}"
        f"{'Expected':<15}"
        + "".join(
            f"{version:<20}"
            for version in VERSIONS
        )
    )

    print("-" * 85)

    for ticket_id, _, expected in tickets:

        row = f"{ticket_id:<8}{expected:<15}"

        for version in VERSIONS:

            predictions = {
                result["prediction"]
                if result["success"]
                else "ERROR"
                for result in results
                if result["ticket_id"] == ticket_id
                and result["version"] == version
            }

            display = "/".join(sorted(predictions))

            row += f"{display:<20}"

        print(row)


def save_report(report: dict) -> Path:
    """Persist the complete evaluation report."""

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = (
        OUTPUT_DIRECTORY
        / f"comparison_{report['experiment_id']}.json"
    )

    with path.open("x", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

        file.write("\n")

    return path


def main() -> None:
    """Run the complete prompt comparison experiment."""

    experiment_id = str(uuid4())

    timestamp = datetime.now(
        timezone.utc
    ).isoformat()

    config = load_config(CONFIG_NAME)

    loader = PromptLoader()

    prompts = prepare_prompts(loader, config)

    tickets = load_tickets()

    schedule = build_schedule(tickets)

    client = OllamaClient(
        base_url="http://localhost:11434",
        model=MODEL,
        timeout=60,
        max_retries=2,
    )

    print("=== EXPERIMENT SETUP ===")

    print("Experiment ID:", experiment_id)
    print("Model:", MODEL)
    print("Prompt versions:", VERSIONS)
    print("Unique tickets:", len(tickets))
    print("Repetitions:", REPETITIONS)
    print("Total requests:", len(schedule))

    print("\nWarming up model...")

    client.chat(
        [
            {
                "role": "user",
                "content": "Say hello.",
            }
        ],
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        top_p=TOP_P,
    )

    print("\nRunning evaluation...")

    results = []

    start = perf_counter()

    for index, task in enumerate(schedule, start=1):

        result = run_inference(
            client=client,
            task=task,
            prompts=prompts,
            categories=config.categories,
        )

        results.append(result)

        if index % 15 == 0 or index == len(schedule):

            print(
                f"Completed {index}/{len(schedule)} requests"
            )

    duration = perf_counter() - start

    summaries = {}

    for version in VERSIONS:

        version_results = [
            result
            for result in results
            if result["version"] == version
        ]

        summaries[version] = calculate_metrics(
            version_results
        )

    display_comparison(summaries, prompts)

    display_ticket_analysis(tickets, results)

    report = {
        "experiment_id": experiment_id,
        "timestamp_utc": timestamp,
        "model": MODEL,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_tokens": MAX_TOKENS,
        "repetitions": REPETITIONS,
        "random_seed": RANDOM_SEED,
        "configuration_version": config.config_version,
        "configuration_hash": config.config_hash,
        "dataset_hash": calculate_hash(
            json.dumps(tickets, ensure_ascii=False)
        ),
        "unique_tickets": len(tickets),
        "total_requests": len(schedule),
        "duration_seconds": duration,
        "prompts": prompts,
        "summaries": summaries,
        "results": results,
    }

    path = save_report(report)

    print("\n=== EXPERIMENT COMPLETE ===")

    print(f"Duration: {duration:.3f}s")
    print("Report saved to:", path)


if __name__ == "__main__":
    main()