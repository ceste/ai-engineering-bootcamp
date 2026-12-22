"""Benchmark ticket classification and application decisions."""

import argparse
import time

from pathlib import Path

import pandas as pd

from pilot import load_cases

from ticket_triage.classifier import TicketClassifier
from ticket_triage.ollama_client import OllamaClient


# ============================================================
# Configuration
# ============================================================

OUTPUT_DIR = Path("outputs/evaluations/ticket_triage")

FIELDS = [
    "category",
    "priority",
    "requires_human_escalation",
]


# ============================================================
# Evaluate one ticket
# ============================================================

def evaluate_case(classifier, case):

    ticket, context = case.inputs()

    expected_model = case.text_target().model_dump(
        mode="json"
    )

    expected_app = case.operational_target()

    started = time.perf_counter()

    result = classifier.classify(
        ticket=ticket,
        context=context,
    )

    elapsed = time.perf_counter() - started

    actual = result.model_dump(mode="json")

    original = actual["original_prediction"]

    final = actual["final_prediction"]

    requires_model = case.action == "route"

    has_prediction = original is not None

    record = {
        "ticket_id": case.id,
        "split": case.split,
        "group": case.group,
        "description": case.description,
        "expected_action": case.action,
        "requires_model": requires_model,
        "has_prediction": has_prediction,
        "status": actual["status"],
        "attempts": actual["attempts"],
        "latency": elapsed,
        "override": bool(actual["corrections"]),
        "actual_department": actual["routing_department"],
        "actual_operational_priority": actual[
            "operational_priority"
        ],
        "actual_escalation": actual[
            "requires_human_escalation"
        ],
        "errors": " | ".join(actual["errors"]),
        "corrections": " | ".join(actual["corrections"]),
    }

    # Evaluate each model prediction independently.

    for field in FIELDS:

        expected_value = expected_model[field]

        predicted_value = (
            original[field]
            if has_prediction
            else None
        )

        record[f"expected_{field}"] = expected_value

        record[f"predicted_{field}"] = predicted_value

        record[f"correct_{field}"] = (
            predicted_value == expected_value
            if requires_model and has_prediction
            else None
        )

    # Exact match across all three model fields.

    record["model_exact_match"] = (
        original == expected_model
        if requires_model and has_prediction
        else None
    )

    # Compare the final prediction after policy enforcement.

    record["final_exact_match"] = (
        final == expected_model
        if requires_model
        else None
    )

    # Evaluate the complete application outcome.

    failed_checks = []

    for field, expected_value in expected_app.items():

        if actual[field] != expected_value:

            failed_checks.append(field)

    record["application_success"] = (
        len(failed_checks) == 0
    )

    record["failed_checks"] = ", ".join(failed_checks)

    return record


# ============================================================
# Reporting
# ============================================================

def show_percentage(name, values):

    valid = values.dropna()

    if len(valid) == 0:

        print(f"{name:<35} N/A")
        return

    correct = int(valid.sum())

    total = len(valid)

    print(
        f"{name:<35}"
        f"{correct:>3}/{total:<3}"
        f" {correct / total:>9.2%}"
    )


def summarize(data, title):

    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)

    routed = data[data["requires_model"]]

    deferred = data[~data["requires_model"]]

    predictions = routed[routed["has_prediction"]]

    print(f"Total tickets: {len(data)}")

    print(f"Expected model calls: {len(routed)}")

    print(f"Expected immediate deferrals: {len(deferred)}")

    print(f"Available predictions: {len(predictions)}")

    print("\n--- MODEL PERFORMANCE ---")

    show_percentage(
        "Prediction coverage",
        routed["has_prediction"],
    )

    show_percentage(
        "Category accuracy",
        predictions["correct_category"],
    )

    show_percentage(
        "Priority accuracy",
        predictions["correct_priority"],
    )

    show_percentage(
        "Escalation accuracy",
        predictions["correct_requires_human_escalation"],
    )

    show_percentage(
        "Model exact match",
        predictions["model_exact_match"],
    )

    print("\n--- APPLICATION PERFORMANCE ---")

    show_percentage(
        "Final prediction exact match",
        routed["final_exact_match"],
    )

    show_percentage(
        "Application success",
        data["application_success"],
    )

    show_percentage(
        "Correct immediate deferrals",
        deferred["application_success"],
    )

    show_percentage(
        "Override rate",
        routed["override"],
    )

    print("\n--- LATENCY ---")

    if not routed.empty:

        print(
            f"Mean:   {routed['latency'].mean():.3f}s"
        )

        print(
            f"Median: {routed['latency'].median():.3f}s"
        )

        print(
            f"P95:    {routed['latency'].quantile(0.95):.3f}s"
        )

    print("\n--- STATUS DISTRIBUTION ---")

    print(data["status"].value_counts().to_string())


# ============================================================
# Failure analysis
# ============================================================

def show_failures(data):

    print("\n" + "=" * 65)
    print("APPLICATION FAILURES")
    print("=" * 65)

    failures = data[~data["application_success"]]

    if failures.empty:

        print("No application failures.")
        return

    for _, row in failures.iterrows():

        print(f"\nTicket: {row['ticket_id']}")

        print("Description:", row["description"])

        print("Group:", row["group"])

        print("Status:", row["status"])

        for field in FIELDS:

            expected = row[f"expected_{field}"]

            predicted = row[f"predicted_{field}"]

            print(
                f"{field:<30}"
                f"Expected: {str(expected):<12}"
                f"Predicted: {predicted}"
            )

        print("Failed checks:", row["failed_checks"])

        if row["errors"]:

            print("Errors:", row["errors"])

        if row["corrections"]:

            print("Corrections:", row["corrections"])


# ============================================================
# Benchmark execution
# ============================================================

# def run_benchmark(model):
def run_benchmark(
    model: str,
    prompt_version: str = "v2.0.0",
):
    cases = load_cases()

    client = OllamaClient(
        model=model,
        max_retries=0,
    )

    # classifier = TicketClassifier(client=client)
    classifier = TicketClassifier(
        client=client,
        prompt_version=prompt_version,
    )

    print("=== BENCHMARK CONFIGURATION ===")

    print("Model:", model)

    print("Prompt version:", prompt_version)
    print("Template hash:", classifier.prompt.template_hash[:12])

    print("Dataset size:", len(cases))

    print("\nWarming up model...")

    warmup = next(
        case for case in cases
        if case.action == "route"
    )

    classifier.classify(*warmup.inputs())

    records = []

    started = time.perf_counter()

    print("\n=== CLASSIFICATION ===")

    for index, case in enumerate(cases, start=1):

        record = evaluate_case(classifier, case)
        record["model"] = model
        record["prompt_version"] = prompt_version
        record["template_hash"] = classifier.prompt.template_hash

        records.append(record)

        outcome = (
            "PASS"
            if record["application_success"]
            else "FAIL"
        )

        print(
            f"[{index:02}/{len(cases)}] "
            f"{case.id:<6}"
            f"{case.split:<12}"
            f"{record['status']:<25}"
            f"{outcome:<7}"
            f"{record['latency']:.3f}s"
        )

    duration = time.perf_counter() - started

    data = pd.DataFrame(records)

    summarize(data, "ALL TICKETS — DIAGNOSTIC SUMMARY")

    summarize(
        data[data["split"] == "routine"],
        "ROUTINE BENCHMARK",
    )

    summarize(
        data[data["split"] == "challenge"],
        "CHALLENGE BENCHMARK",
    )

    show_failures(data)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    safe_model = model.replace(":", "_").replace("/", "_")

    # output = OUTPUT_DIR / (
    #     f"benchmark_{safe_model}_{time.time_ns()}.csv"
    # )

    output = OUTPUT_DIR / (
        f"benchmark_{safe_model}_"
        f"{prompt_version}_{time.time_ns()}.csv"
    )

    data.to_csv(output, index=False)

    print("\n=== BENCHMARK COMPLETE ===")

    print(f"Duration: {duration:.2f}s")

    print("Results saved to:", output)


# if __name__ == "__main__":

#     parser = argparse.ArgumentParser()

#     parser.add_argument(
#         "--model",
#         default="qwen3:4b-instruct",
#     )

#     args = parser.parse_args()

#     run_benchmark(args.model)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default="qwen3:4b-instruct",
    )

    parser.add_argument(
        "--prompt-version",
        default="v2.0.0",
    )

    args = parser.parse_args()

    run_benchmark(
        model=args.model,
        prompt_version=args.prompt_version,
    )