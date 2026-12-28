"""Week 3, Lab 3: evaluate the existing Week 1 deterministic classifier.

From the repo root:
    PYTHONPATH=projects/ticket_triage/src uv run python labs/week_03/lab03_rule_based_baseline.py

The default split is development. References are provisional.
No Ollama or external model calls are made.
"""

import argparse
import hashlib
import json
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from ticket_triage import policies, rule_classifier, schemas
from ticket_triage.rule_classifier import RuleBasedClassifier
from ticket_triage.schemas import TicketContext, TicketInput

LAB_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = LAB_DIR / "benchmarks" / "ticket_triage" / "1.0.0"
DEFAULT_REPORTS = LAB_DIR / "reports" / "lab03"
FIELDS = ("category", "priority", "requires_human_escalation")


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def load_split(dataset, split):
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    info = manifest["splits"][split]
    raw = (dataset / f"{split}.jsonl").read_bytes()
    if sha256(raw) != info["sha256"]:
        raise ValueError(f"Dataset checksum mismatch: {split}")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(rows) != info["records"]:
        raise ValueError(f"Dataset record count mismatch: {split}")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate case ID in {split}")
    return rows, manifest


def is_expected_route(row):
    return row["reference"]["application"]["action"] == "route"


def choose_majority(dev_rows):
    # Fit the trivial category baseline on DEVELOPMENT labels only.
    # Use the same population as the original-prediction evaluator.
    counts = Counter(
        row["reference"]["model_prediction"]["category"]
        for row in dev_rows if is_expected_route(row)
    )
    if not counts:
        raise ValueError("No expected routes in development set")
    highest = max(counts.values())
    candidates = sorted(label for label, count in counts.items() if count == highest)
    # Alphabetical tie-break makes the result deterministic and explicit.
    return candidates[0], candidates, dict(sorted(counts.items()))


def evaluate_case(classifier, row, majority):
    reference = row["reference"]
    expected_model = reference["model_prediction"]
    expected_app = reference["application"]
    expected_route = is_expected_route(row)

    # Only legitimate application inputs are passed to the classifier.
    ticket = TicketInput.model_validate(row["input"])
    context = TicketContext.model_validate(row["context"])

    started = time.perf_counter()
    error = None
    actual = None
    try:
        result = classifier.classify(ticket, context)
        actual = result.model_dump(mode="json")
    except Exception as exc:
        # Preserve execution failures as explicit cases, not dropped rows.
        error = f"{type(exc).__name__}: {exc}"
    elapsed = time.perf_counter() - started

    original = actual.get("original_prediction") if actual else None
    if actual is None:
        actual_action = "error"
    elif actual.get("final_prediction") is not None:
        actual_action = "route"
    elif actual.get("status") == "human_review" and actual.get("attempts") == 0:
        actual_action = "defer"
    else:
        actual_action = "fallback"

    # A pre-inference deferral has no observed model prediction. It is
    # not a classification failure if deferral is the expected action.
    if not expected_route:
        original_matches = None
        majority_match = None
    else:
        original_matches = {
            field: (original.get(field) == expected_model[field])
            if original is not None else False
            for field in FIELDS
        }
        original_matches["exact"] = all(original_matches.values())
        majority_match = majority == expected_model["category"]

    system_mismatches = []
    if actual_action != expected_app["action"]:
        system_mismatches.append("action")
    if actual is not None:
        for field, target in expected_app["expected"].items():
            if field not in actual or actual[field] != target:
                system_mismatches.append(field)
    else:
        system_mismatches.append("execution_error")

    return {
        "case_id": row["id"],
        "metadata": row["metadata"],
        "expected_route": expected_route,
        "reference": reference,
        "majority_predicted_category": majority if expected_route else None,
        "majority_category_match": majority_match,
        "original_prediction": original,
        "original_matches": original_matches,
        "application_action": actual_action,
        "application_result": actual,
        "application_match": not system_mismatches,
        "application_mismatches": system_mismatches,
        "execution_error": error,
        "elapsed_seconds": elapsed,
    }


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def build_summary(results, majority, candidates, dev_counts):
    routes = [r for r in results if r["expected_route"]]
    defers = [r for r in results if not r["expected_route"]]
    available = [r for r in routes if r["original_prediction"] is not None]
    model_metrics = {}
    for field in (*FIELDS, "exact"):
        correct = sum(r["original_matches"][field] for r in routes)
        model_metrics[field] = {
            "correct": correct,
            "conditional_accuracy": rate(correct, len(available)),
            "confirmed_correct_rate": rate(correct, len(routes)),
        }
    app_successes = sum(r["application_match"] for r in results)
    deferral_successes = sum(r["application_match"] for r in defers)
    majority_correct = sum(r["majority_category_match"] for r in routes)
    return {
        "records": len(results),
        "expected_routes": len(routes),
        "expected_deferrals": len(defers),
        "available_original_predictions": len(available),
        "original_prediction_coverage": rate(len(available), len(routes)),
        "majority_baseline": {
            "fit_split": "dev",
            "fit_population": "expected_route",
            "development_category_counts": dev_counts,
            "tie_candidates": candidates,
            "selected_category": majority,
            "correct": majority_correct,
            "category_accuracy": rate(majority_correct, len(routes)),
        },
        "rule_classifier": model_metrics,
        "application_successes": app_successes,
        "application_success_rate": rate(app_successes, len(results)),
        "deferral_successes": deferral_successes,
        "deferral_success_rate": rate(deferral_successes, len(defers)),
        "execution_errors": sum(r["execution_error"] is not None for r in results),
        "mean_elapsed_ms": 1000 * statistics.mean(r["elapsed_seconds"] for r in results),
        "llm_calls": 0,
    }


def pct(value):
    return "N/A" if value is None else f"{100 * value:.2f}%"


def print_report(summary, results):
    print(f"Records: {summary['records']}")
    print(f"Expected routes: {summary['expected_routes']}")
    print(f"Expected deferrals: {summary['expected_deferrals']}")
    print("Original prediction coverage:", pct(summary["original_prediction_coverage"]))

    m = summary["majority_baseline"]
    print("\n--- Majority category baseline (fit on dev expected routes) ---")
    print(f"Development counts: {m['development_category_counts']}")
    print(f"Selected category: {m['selected_category']}")
    if len(m["tie_candidates"]) > 1:
        print(f"Tie: {m['tie_candidates']} (alphabetical tie-break)")
    print(f"Category accuracy: {pct(m['category_accuracy'])} "
          f"({m['correct']}/{summary['expected_routes']})")

    print("\n--- Rule classifier: original prediction (expected-route cases) ---")
    for field, values in summary["rule_classifier"].items():
        print(f"{field}: {values['correct']}/{summary['expected_routes']} "
              f"confirmed correct ({pct(values['confirmed_correct_rate'])}); "
              f"conditional accuracy {pct(values['conditional_accuracy'])}")

    print("\n--- Complete application ---")
    print(f"Strict success: {summary['application_successes']}/{summary['records']} "
          f"({pct(summary['application_success_rate'])})")
    print(f"Expected deferrals correctly handled: {summary['deferral_successes']}/"
          f"{summary['expected_deferrals']} ({pct(summary['deferral_success_rate'])})")
    print(f"Execution errors: {summary['execution_errors']}")
    print(f"Mean elapsed: {summary['mean_elapsed_ms']:.3f} ms")
    print("LLM calls: 0 (rule-based classification only)")

    errors = [r for r in results if r["original_matches"] is not None
              and not r["original_matches"]["exact"]]
    print("\n--- First five text-prediction mismatches ---")
    for row in errors[:5]:
        print(f"{row['case_id']}:")
        print("  expected:", row["reference"]["model_prediction"])
        print("  actual:  ", row["original_prediction"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "validation"), default="dev")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--reports", type=Path, default=DEFAULT_REPORTS)
    args = parser.parse_args()

    dev_rows, _ = load_split(args.dataset, "dev")
    majority, candidates, dev_counts = choose_majority(dev_rows)
    rows, manifest = load_split(args.dataset, args.split)

    classifier = RuleBasedClassifier()
    results = [evaluate_case(classifier, row, majority) for row in rows]
    summary = build_summary(results, majority, candidates, dev_counts)
    summary["dataset"] = {
        "name": manifest["name"],
        "version": manifest["version"],
        "split": args.split,
        "sha256": manifest["splits"][args.split]["sha256"],
        "annotation_status": manifest.get("annotation_status", "unknown"),
    }
    summary["source_sha256"] = {
        module.__name__: sha256(Path(module.__file__).read_bytes())
        for module in (rule_classifier, policies, schemas)
    }
    summary["runner_sha256"] = sha256(Path(__file__).read_bytes())

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.reports / f"{args.split}_{run_id}"
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (output / "case_results.jsonl").open("w", encoding="utf-8") as stream:
        for result in results:
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")

    print(f"Benchmark: {manifest['name']} v{manifest['version']} | split={args.split}")
    print("Reference status:", summary["dataset"]["annotation_status"])
    print_report(summary, results)
    print(f"\nSaved run: {output}")
    print("Held-out test split was not accessed.")


if __name__ == "__main__":
    main()
