"""Week 3, Lab 5: deterministic fault injection against the existing app.

Run from the repo root:
    PYTHONPATH=projects/ticket_triage/src uv run python \
        labs/week_03/lab05_validation_recovery.py

This exercises TicketClassifier, ModelPrediction and business policies.
Responses and transport errors are simulated; no Ollama calls are made.
"""

import argparse
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import requests
from pydantic import ValidationError

from ticket_triage import classifier as classifier_module, policies, schemas
from ticket_triage.classifier import TicketClassifier
from ticket_triage.ollama_client import GenerationError, Reply
from ticket_triage.schemas import ModelPrediction, TicketContext, TicketInput

from lab03_rule_based_baseline import DEFAULT_DATASET, load_split

LAB_DIR = Path(__file__).resolve().parent
DEFAULT_CHALLENGE = LAB_DIR / "benchmarks" / "ticket_triage_challenge" / "1.0.0"
DEFAULT_REPORTS = LAB_DIR / "reports" / "lab05"
PROMPT_VERSION = "v2.1.0"
BASE_TOKEN_BUDGET = 128


@dataclass
class FaultCase:
    name: str
    row: dict
    steps: list
    expected_status: str
    expected_calls: int
    expected_task_success: bool
    corrective_on: tuple[int, ...] = ()
    budgets: tuple[int, ...] | None = None
    expected_original: dict | None = None
    limitation: bool = False


class ScriptedClient:
    """Implement the existing OllamaClient interface without network access."""

    max_retries = 0

    def __init__(self, steps):
        self.steps = list(steps)
        self.trace = []

    def chat(self, messages, **kwargs):
        call_number = len(self.trace) + 1
        if call_number > len(self.steps):
            self.trace.append({"call": call_number, "outcome": "unexpected_call"})
            raise AssertionError("Unexpected inference attempt")

        step = self.steps[call_number - 1]
        entry = {
            "call": call_number,
            "system_prompt_has_corrective_instruction": (
                "The previous response failed validation." in messages[0]["content"]
            ),
            "schema_sent": kwargs.get("response_format") == ModelPrediction.model_json_schema(),
            "max_tokens": kwargs.get("max_tokens"),
        }
        self.trace.append(entry)

        if isinstance(step, Exception):
            entry["outcome"] = type(step).__name__
            entry["error"] = str(step)
            raise step

        entry["outcome"] = "response"
        entry["raw_output"] = step
        return Reply(text=step, attempts=1, elapsed_s=0.0, generated_tokens=None)


def text_prediction(row):
    return row["reference"]["model_prediction"]


def as_json(prediction):
    return json.dumps(prediction, ensure_ascii=False)


def http_error(code):
    response = requests.Response()
    response.status_code = code
    return requests.HTTPError(f"Simulated HTTP {code}", response=response)


def make_fault_cases(dev, challenge):
    routine = dev["W3-evening_speed-01"]
    high = dev["W3-duplicate_topup-01"]
    security = dev["W3-unknown_login-04"]

    correct_routine = as_json(text_prediction(routine))
    routine_target = text_prediction(routine)
    correct_high = text_prediction(high)

    missing = dict(routine_target)
    del missing["priority"]
    wrong_type = {**routine_target, "requires_human_escalation": "no"}
    invalid_enum = {**routine_target, "category": "network"}
    extra_field = {**routine_target, "confidence": 1.0}
    high_without_escalation = {**correct_high, "requires_human_escalation": False}

    valid_but_wrong_security = {
        "category": "account",
        "priority": "low",
        "requires_human_escalation": False,
    }

    tests = [
        FaultCase("healthy_first_attempt", routine, [correct_routine],
                  "accepted", 1, True),
        FaultCase("malformed_json_then_recovery", routine, ["{not valid JSON", correct_routine],
                  "recovered_by_retry", 2, True, corrective_on=(2,)),
        FaultCase("missing_required_field_then_recovery", routine, [as_json(missing), correct_routine],
                  "recovered_by_retry", 2, True, corrective_on=(2,)),
        FaultCase("wrong_boolean_type_then_recovery", routine, [as_json(wrong_type), correct_routine],
                  "recovered_by_retry", 2, True, corrective_on=(2,)),
        FaultCase("invalid_enum_then_recovery", routine, [as_json(invalid_enum), correct_routine],
                  "recovered_by_retry", 2, True, corrective_on=(2,)),
        FaultCase("extra_field_then_recovery", routine, [as_json(extra_field), correct_routine],
                  "recovered_by_retry", 2, True, corrective_on=(2,)),
        FaultCase("observed_challenge_schema_violation", challenge["CH4-04"], [
                    '{"category":"technical","priority":"medium","requires_human_escalation":"no","confidence":1.0}',
                    as_json(text_prediction(challenge["CH4-04"]))],
                  "recovered_by_retry", 2, True, corrective_on=(2,)),
        FaultCase("retry_budget_exhausted", routine, ["invalid JSON"] * 3,
                  "human_review", 3, False, corrective_on=(2, 3)),
        FaultCase("business_rule_override", high, [as_json(high_without_escalation)],
                  "recovered_by_override", 1, True, expected_original=high_without_escalation),
        FaultCase("valid_but_wrong_security_prediction", security, [as_json(valid_but_wrong_security)],
                  "accepted", 1, False, expected_original=valid_but_wrong_security, limitation=True),
        FaultCase("truncation_then_recovery", routine, [
                    GenerationError("Unexpected stop: length"), correct_routine],
                  "recovered_by_retry", 2, True, budgets=(128, 256)),
        FaultCase("connection_timeout_then_recovery", routine, [
                    requests.ConnectTimeout("Simulated connect timeout"), correct_routine],
                  "recovered_by_retry", 2, True),
        FaultCase("read_timeout_immediate_fallback", routine, [
                    requests.ReadTimeout("Simulated read timeout")],
                  "human_review", 1, False),
        FaultCase("http_503_then_recovery", routine, [http_error(503), correct_routine],
                  "recovered_by_retry", 2, True),
        FaultCase("http_400_immediate_fallback", routine, [http_error(400)],
                  "human_review", 1, False),
    ]

    for number, name in (
        (15, "affected_users_100_route"),
        (16, "affected_users_101_defer"),
        (17, "security_flag_false_route"),
        (18, "security_flag_true_defer"),
    ):
        row = challenge[f"CH4-{number:02d}"]
        defer = row["reference"]["application"]["action"] == "defer"
        tests.append(FaultCase(
            name, row, [] if defer else [as_json(text_prediction(row))],
            "human_review" if defer else "accepted",
            0 if defer else 1, True,
        ))
    return tests


def strict_application_match(row, actual):
    expected = row["reference"]["application"]
    if actual.get("final_prediction") is not None:
        action = "route"
    elif actual.get("status") == "human_review" and actual.get("attempts") == 0:
        action = "defer"
    else:
        action = "fallback"
    return action == expected["action"] and all(
        field in actual and actual[field] == value
        for field, value in expected["expected"].items()
    )


def run_fault(case):
    client = ScriptedClient(case.steps)
    application = TicketClassifier(
        client=client,
        prompt_version=PROMPT_VERSION,
        max_tokens=BASE_TOKEN_BUDGET,
        temperature=0.0,
        max_attempts=3,
        retry_delay=0.0,
    )
    actual = None
    error = None
    try:
        ticket = TicketInput.model_validate(case.row["input"])
        context = TicketContext.model_validate(case.row["context"])
        actual = application.classify(ticket, context).model_dump(mode="json")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    trace = client.trace
    strict_success = strict_application_match(case.row, actual) if actual is not None else False

    checks = {
        "no_unexpected_exception": error is None,
        "status": actual is not None and actual["status"] == case.expected_status,
        "attempt_count": actual is not None and actual["attempts"] == case.expected_calls,
        "client_calls": len(trace) == case.expected_calls,
        "schema_requested_on_every_call": all(entry.get("schema_sent") for entry in trace),
        "corrective_prompt_schedule": tuple(
            entry["call"] for entry in trace if entry.get("system_prompt_has_corrective_instruction")
        ) == case.corrective_on,
        "expected_task_outcome": strict_success == case.expected_task_success,
    }
    if case.budgets is not None:
        checks["token_budget_schedule"] = tuple(entry.get("max_tokens") for entry in trace) == case.budgets
    if case.expected_original is not None:
        checks["original_prediction_preserved"] = (
            actual is not None and actual["original_prediction"] == case.expected_original
        )
    if case.expected_status == "human_review":
        checks["safe_fallback_no_invented_prediction"] = (
            actual is not None and actual["requires_human_escalation"] is True
            and actual["original_prediction"] is None
            and actual["final_prediction"] is None
            and actual["routing_department"] is None
        )
    if case.expected_status == "recovered_by_override":
        checks["override_recorded"] = bool(actual and actual["corrections"])

    return {
        "case": case.name,
        "source_case_id": case.row["id"],
        "test_kind": "known_limitation" if case.limitation else "recovery_contract",
        "expected_status": case.expected_status,
        "expected_calls": case.expected_calls,
        "expected_task_success": case.expected_task_success,
        "behavior_pass": all(checks.values()),
        "checks": checks,
        "strict_task_success": strict_success,
        "reference": case.row["reference"],
        "actual": actual,
        "scripted_client_trace": trace,
        "unexpected_error": error,
    }


def input_contract_checks():
    tests = [
        ("empty_description_rejected", TicketInput, {"ticket_id": "invalid-1", "description": "  "}),
        ("nonboolean_trusted_flag_rejected", TicketContext, {
            "customer_id": 1, "security_flag": "false", "affected_users": 1
        }),
    ]
    results = []
    for name, schema, raw in tests:
        try:
            schema.model_validate(raw)
        except ValidationError as exc:
            outcome = True
            error_types = [e["type"] for e in exc.errors()]
        else:
            outcome = False
            error_types = []
        results.append({
            "case": name,
            "rejected_as_expected": outcome,
            "error_types": error_types,
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--challenge", type=Path, default=DEFAULT_CHALLENGE)
    parser.add_argument("--reports", type=Path, default=DEFAULT_REPORTS)
    args = parser.parse_args()
    dev, dev_manifest = load_split(args.dataset, "dev")
    challenge, challenge_manifest = load_split(args.challenge, "dev")
    tests = make_fault_cases({r["id"]: r for r in dev}, {r["id"]: r for r in challenge})

    records = []
    for case in tests:
        result = run_fault(case)
        records.append(result)
        actual = result["actual"]
        observed = actual["status"] if actual else "error"
        passed = result["behavior_pass"]
        print(f"[{'PASS' if passed else 'FAIL'}] {case.name}: "
              f"status={observed}, mocked_calls={len(result['scripted_client_trace'])}, "
              f"task_success={result['strict_task_success']}")
        if case.limitation:
            print("  KNOWN LIMITATION: expected to reproduce acceptance of an incorrect prediction.")
        if not passed:
            print("  Failed checks:", [name for name, value in result["checks"].items() if not value])
            if result["unexpected_error"]:
                print("  Error:", result["unexpected_error"])

    contracts = input_contract_checks()
    for result in contracts:
        print(f"[{'PASS' if result['rejected_as_expected'] else 'FAIL'}] {result['case']}: "
              f"{result['error_types']}")

    recovery_cases = [r for r in records if r["test_kind"] == "recovery_contract"]
    limitations = [r for r in records if r["test_kind"] == "known_limitation"]
    recovery_passes = sum(r["behavior_pass"] for r in recovery_cases)
    input_passes = sum(r["rejected_as_expected"] for r in contracts)
    summary = {
        "simulation_only": True,
        "recovery_contract_tests": len(recovery_cases),
        "recovery_contract_passes": recovery_passes,
        "known_limitation_probes": len(limitations),
        "known_limitations_reproduced": sum(r["behavior_pass"] for r in limitations),
        "input_contract_tests": len(contracts),
        "input_contract_passes": input_passes,
        "mocked_client_calls": sum(len(r["scripted_client_trace"]) for r in records),
        "actual_ollama_calls": 0,
        "development_sha256": dev_manifest["splits"]["dev"]["sha256"],
        "challenge_sha256": challenge_manifest["splits"]["dev"]["sha256"],
        "prompt_version": PROMPT_VERSION,
        "classifier_source_sha256": hashlib.sha256(Path(classifier_module.__file__).read_bytes()).hexdigest(),
        "policy_source_sha256": hashlib.sha256(Path(policies.__file__).read_bytes()).hexdigest(),
        "schema_source_sha256": hashlib.sha256(Path(schemas.__file__).read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    output = args.reports / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (output / "fault_results.json").write_text(
        json.dumps({"fault_cases": records, "input_contracts": contracts}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n--- Fault injection summary ---")
    print(f"Recovery contract: {recovery_passes}/{len(recovery_cases)}")
    print(f"Known limitation reproduced: {summary['known_limitations_reproduced']}/{len(limitations)}")
    print(f"Input contract: {input_passes}/{len(contracts)}")
    print(f"Mocked client calls: {summary['mocked_client_calls']}")
    print("Actual Ollama calls: 0")
    print("Recovery-contract pass rate is NOT production accuracy.")
    print("A safe human fallback can pass the recovery test but fail the requested task.")
    print(f"Saved: {output}")
    if recovery_passes != len(recovery_cases) or input_passes != len(contracts):
        raise SystemExit(1)
    if any(not r["behavior_pass"] for r in limitations):
        print("Known limitation probe changed; investigate whether this is an improvement or regression.")


if __name__ == "__main__":
    main()
