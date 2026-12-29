import argparse
import json
import statistics
import sys
import time

from datetime import datetime, timezone
from pathlib import Path

import requests

from ticket_triage.schemas import TriageResult


WEEK_04 = Path(__file__).resolve().parent
WEEK_03 = WEEK_04.parent / "week_03"

sys.path.insert(0, str(WEEK_03))

from lab06_evaluation_metrics import (
    Observation,
    evaluate,
    load_benchmark,
)


ENDPOINTS = {
    "rule": "http://127.0.0.1:8000",
    "llm": "http://127.0.0.1:8001",
    "hybrid": "http://127.0.0.1:8002",
}

DATASET = (
    WEEK_03 / "benchmarks"
    / "ticket_triage" / "1.0.0"
)


def select_smoke_cases(rows):
    """Select representative cases for a quick test."""

    selected = {}

    for row in rows:
        reference = row["reference"]

        if reference["application"]["action"] == "route":
            key = (
                "route",
                reference["model_prediction"]["category"],
            )
        else:
            key = (
                "defer",
                row["context"]["security_flag"],
            )

        selected.setdefault(key, row)

    return list(selected.values())


def run_case(base_url, row):

    started = time.perf_counter()
    actual = None
    error = None
    trace_id = None

    try:
        response = requests.post(
            f"{base_url}/v1/triage",
            json={
                "ticket": row["input"],
                "context": row["context"],
            },
            timeout=200,
        )

        trace_id = response.headers.get("X-Trace-ID")

        response.raise_for_status()

        body = response.json()

        # Validate the API response contract.
        TriageResult.model_validate(body)

        if body["ticket_id"] != row["input"]["ticket_id"]:
            raise ValueError("Ticket ID mismatch")

        actual = body

    except (requests.RequestException, ValueError) as exc:
        error = f"{type(exc).__name__}: {exc}"

    expected = row["reference"]["application"]["expected"]

    mismatches = [
        field
        for field, value in expected.items()
        if actual is None
        or field not in actual
        or actual[field] != value
    ]

    return {
        "case_id": row["id"],
        "reference": row["reference"],
        "actual": actual,
        "application_pass": actual is not None
        and not mismatches,
        "mismatches": mismatches,
        "elapsed_seconds": time.perf_counter() - started,
        "error": error,
        "trace_id": trace_id,
    }


def summarize(results):

    routes = [
        row for row in results
        if row["reference"]["application"]["action"] == "route"
    ]

    defers = [
        row for row in results
        if row["reference"]["application"]["action"] == "defer"
    ]

    observations = [
        Observation(
            case_id=row["case_id"],
            expected=row["reference"]["model_prediction"],
            predicted=(
                row["actual"]["final_prediction"]
                if row["actual"] is not None
                else None
            ),
        )
        for row in routes
    ]

    return {
        "total_cases": len(results),
        "application_passes": sum(
            row["application_pass"] for row in results
        ),
        "deferral_passes": sum(
            row["application_pass"] for row in defers
        ),
        "expected_deferrals": len(defers),
        "mean_route_latency": statistics.mean(
            row["elapsed_seconds"] for row in routes
        ),
        "execution_errors": sum(
            row["error"] is not None for row in results
        ),
        "prediction_metrics": evaluate(observations),
    }


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()

    manifest, fingerprint, rows, _ = load_benchmark(DATASET)

    cases = list(rows.values())

    if not args.full:
        cases = select_smoke_cases(cases)

    report = {
        "dataset": manifest["name"],
        "dataset_version": manifest["version"],
        "dataset_sha256": fingerprint,
        "mode": "full_dev" if args.full else "smoke",
        "engines": {},
    }

    metadata = {}

    for engine, base_url in ENDPOINTS.items():

        response = requests.get(
            f"{base_url}/v1/metadata",
            timeout=10,
        )

        response.raise_for_status()

        info = response.json()

        if info["engine"] != engine:
            raise RuntimeError(
                f"Backend mismatch for {base_url}"
            )

        metadata[engine] = info

    for field in (
        "model",
        "prompt_version",
        "prompt_hash",
        "config_hash",
        "temperature",
        "max_tokens",
        "max_attempts",
    ):
        if metadata["llm"][field] != metadata["hybrid"][field]:
            raise RuntimeError(
                f"Uncontrolled comparison: {field}"
            )

    report["backend_metadata"] = metadata

    print("Backend configuration verified.")

    for engine, base_url in ENDPOINTS.items():

        print(f"\n=== {engine.upper()} ===")

        response = requests.get(
            f"{base_url}/healthz",
            timeout=10,
        )
        response.raise_for_status()

        results = []

        for row in cases:

            result = run_case(base_url, row)
            results.append(result)

            status = (
                "PASS" if result["application_pass"]
                else "FAIL"
            )

            print(
                f'{row["id"]}: {status} | '
                f'{result["elapsed_seconds"]:.3f}s'
            )

            if result["error"]:
                print("Error:", result["error"])

        summary = summarize(results)

        report["engines"][engine] = {
            "endpoint": base_url,
            "summary": summary,
            "results": results,
        }

        print(
            "Application passes:",
            summary["application_passes"],
            "/",
            summary["total_cases"],
        )

        print(
            "Final prediction exact match:",
            f'{summary["prediction_metrics"]["exact_confirmed_correct_rate"]:.1%}',
        )

        print(
            "Mean route latency:",
            f'{summary["mean_route_latency"]:.3f}s',
        )

    output = WEEK_04 / "reports"
    output.mkdir(exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    path = output / f"api_evaluation_{timestamp}.json"

    path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(f"\nReport saved: {path}")


if __name__ == "__main__":
    main()