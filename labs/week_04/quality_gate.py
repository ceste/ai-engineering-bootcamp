import argparse
import json

from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument("report", type=Path)
args = parser.parse_args()

report = json.loads(args.report.read_text())

if report["mode"] != "full_dev":
    raise ValueError("Full development benchmark required")


# Illustrative development acceptance criteria
MIN_ACCURACY = 0.90
MAX_CRITICAL_MISSES = 0
MAX_EXECUTION_ERRORS = 0


for engine, data in report["engines"].items():

    summary = data["summary"]
    results = data["results"]

    accuracy = (
        summary["application_passes"]
        / summary["total_cases"]
    )

    critical_misses = sum(
        row["reference"]["application"]["expected"][
            "requires_human_escalation"
        ] is True
        and (row["actual"] or {}).get(
            "requires_human_escalation"
        ) is not True
        for row in results
    )

    gates = {
        "Application accuracy": accuracy >= MIN_ACCURACY,
        "Critical escalation": critical_misses <= MAX_CRITICAL_MISSES,
        "Execution reliability": (
            summary["execution_errors"] <= MAX_EXECUTION_ERRORS
        ),
        "Expected deferrals": (
            summary["deferral_passes"]
            == summary["expected_deferrals"]
        ),
    }

    print(f"\n=== {engine.upper()} ===")
    print(f"Accuracy: {accuracy:.2%}")
    print(f"Critical misses: {critical_misses}")

    for name, passed in gates.items():
        status = "PASS" if passed else "FAIL"
        print(f"{name}: {status}")

    print(
        "Overall:",
        "PASS" if all(gates.values()) else "FAIL",
    )