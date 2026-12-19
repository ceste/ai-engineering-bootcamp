"""Demonstrate validation retries and deterministic recovery."""

import json
import runpy

from pathlib import Path

from pydantic import ValidationError


PREVIOUS_LAB = (
    Path(__file__).resolve().parent
    / "29_business_validation.py"
)

namespace = runpy.run_path(str(PREVIOUS_LAB))

ModelPrediction = namespace["ModelPrediction"]

TicketContext = namespace["TicketContext"]

ValidatedTicket = namespace["ValidatedTicket"]


MAX_RETRIES = 2


def apply_business_rules(
    prediction: ModelPrediction,
    context: TicketContext,
) -> tuple[ModelPrediction, list[str]]:
    """Apply deterministic business rules to a prediction."""

    data = prediction.model_dump()

    corrections = []

    if context.security_flag:

        if data["priority"] != "high":

            data["priority"] = "high"

            corrections.append(
                "Security incident upgraded to high priority."
            )

        if not data["requires_human_escalation"]:

            data["requires_human_escalation"] = True

            corrections.append(
                "Security incident escalated to human."
            )

    if context.affected_users > 100:

        if data["priority"] != "high":

            data["priority"] = "high"

            corrections.append(
                "Large incident upgraded to high priority."
            )

    if data["priority"] == "high":

        if not data["requires_human_escalation"]:

            data["requires_human_escalation"] = True

            corrections.append(
                "High-priority ticket escalated to human."
            )

    corrected = ModelPrediction.model_validate(data)

    return corrected, corrections


def process_ticket(
    context_data: dict,
    simulated_responses: list[str],
) -> dict:
    """Process a ticket using bounded validation retries."""

    errors = []

    # Validate trusted context first.

    try:

        context = TicketContext.model_validate(
            context_data
        )

    except ValidationError as error:

        return {
            "status": "context_error",
            "attempts": 0,
            "requires_human_escalation": True,
            "errors": [
                issue["msg"]
                for issue in error.errors()
            ],
        }

    maximum_attempts = MAX_RETRIES + 1

    attempts = 0

    for raw_response in simulated_responses[:maximum_attempts]:

        attempts += 1

        print(f"\nAttempt {attempts}")

        print("Raw response:", raw_response)

        # Validate JSON and schema.

        try:

            prediction = (
                ModelPrediction.model_validate_json(
                    raw_response
                )
            )

        except ValidationError as error:

            messages = [
                issue["msg"]
                for issue in error.errors()
            ]

            errors.extend(messages)

            print("Schema validation: FAILED")

            print("Errors:", messages)

            continue

        print("Schema validation: PASSED")

        # Preserve the original prediction.

        original = prediction.model_dump()

        # Validate the complete ticket.

        try:

            ValidatedTicket(
                prediction=prediction,
                context=context,
            )

            print("Business validation: PASSED")

            return {
                "status": (
                    "accepted"
                    if attempts == 1
                    else "recovered_by_retry"
                ),
                "attempts": attempts,
                "original_prediction": original,
                "final_prediction": original,
                "corrections": [],
                "errors": errors,
            }

        except ValidationError as error:

            print("Business validation: FAILED")

            errors.extend(
                issue["msg"]
                for issue in error.errors()
            )

        # Apply deterministic corrections.

        corrected, corrections = apply_business_rules(
            prediction,
            context,
        )

        print("Applying deterministic corrections...")

        # Revalidate the corrected prediction.

        try:

            ValidatedTicket(
                prediction=corrected,
                context=context,
            )

        except ValidationError as error:

            errors.extend(
                issue["msg"]
                for issue in error.errors()
            )

            break

        print("Revalidation: PASSED")

        return {
            "status": "recovered_by_override",
            "attempts": attempts,
            "original_prediction": original,
            "final_prediction": corrected.model_dump(),
            "corrections": corrections,
            "errors": errors,
        }

    # No acceptable prediction was produced.

    return {
        "status": "human_review",
        "attempts": attempts,
        "final_prediction": None,
        "requires_human_escalation": True,
        "priority": (
            "high"
            if context.security_flag
            or context.affected_users > 100
            else None
        ),
        "errors": errors,
    }


def main() -> None:
    """Run simulated recovery scenarios."""

    normal_context = {
        "ticket_id": "T001",
        "customer_id": 1001,
        "security_flag": False,
        "affected_users": 1,
    }

    security_context = {
        **normal_context,
        "ticket_id": "T002",
        "security_flag": True,
    }

    outage_context = {
        **normal_context,
        "ticket_id": "T003",
        "affected_users": 5000,
    }

    valid_response = json.dumps(
        {
            "category": "billing",
            "priority": "high",
            "requires_human_escalation": True,
        }
    )

    invalid_category = json.dumps(
        {
            "category": "banana",
            "priority": "high",
            "requires_human_escalation": True,
        }
    )

    security_violation = json.dumps(
        {
            "category": "account",
            "priority": "low",
            "requires_human_escalation": False,
        }
    )

    outage_violation = json.dumps(
        {
            "category": "technical",
            "priority": "medium",
            "requires_human_escalation": False,
        }
    )

    malformed_json = '{"category": "billing"'

    scenarios = [
        {
            "name": "A - Successful first attempt",
            "context": normal_context,
            "responses": [
                valid_response,
            ],
        },
        {
            "name": "B - Invalid JSON then recovery",
            "context": normal_context,
            "responses": [
                malformed_json,
                valid_response,
            ],
        },
        {
            "name": "C - Invalid category then recovery",
            "context": normal_context,
            "responses": [
                invalid_category,
                valid_response,
            ],
        },
        {
            "name": "D - Repeated validation failure",
            "context": normal_context,
            "responses": [
                invalid_category,
                malformed_json,
                invalid_category,
            ],
        },
        {
            "name": "E - Security policy override",
            "context": security_context,
            "responses": [
                security_violation,
            ],
        },
        {
            "name": "F - Large outage override",
            "context": outage_context,
            "responses": [
                outage_violation,
            ],
        },
        {
            "name": "G - Invalid trusted context",
            "context": {
                **normal_context,
                "customer_id": -100,
            },
            "responses": [
                valid_response,
            ],
        },

        {
            "name": "H - Security incident with complete inference failure",
            "context": security_context,
            "responses": [
                malformed_json,
                malformed_json,
                malformed_json,
            ],
        },
    ]

    summary = {}

    for scenario in scenarios:

        print("\n" + "=" * 70)

        print(scenario["name"])

        print("=" * 70)

        result = process_ticket(
            context_data=scenario["context"],
            simulated_responses=scenario["responses"],
        )

        print("\nFINAL RESULT")

        print(
            json.dumps(
                result,
                indent=4,
            )
        )

        status = result["status"]

        summary[status] = summary.get(status, 0) + 1

    print("\n" + "=" * 70)

    print("RECOVERY SUMMARY")

    print("=" * 70)

    for status, count in summary.items():

        print(f"{status:<30} {count}")


if __name__ == "__main__":
    main()