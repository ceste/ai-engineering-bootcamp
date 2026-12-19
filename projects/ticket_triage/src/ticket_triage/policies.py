"""Deterministic business policies for support ticket triage."""

from ticket_triage.schemas import (
    ModelPrediction,
    TicketContext,
)


ROUTING_MAP: dict[str, str] = {
    "billing": "billing_support",
    "technical": "technical_support",
    "account": "account_support",
    "other": "general_support",
}


LARGE_INCIDENT_THRESHOLD = 100


def determine_department(category: str) -> str:
    """Determine the responsible department from a category."""

    if category not in ROUTING_MAP:
        raise ValueError(
            f"Unsupported ticket category: {category!r}"
        )

    return ROUTING_MAP[category]


def validate_business_rules(
    prediction: ModelPrediction,
    context: TicketContext,
) -> list[str]:
    """Return all business rule violations."""

    violations: list[str] = []

    # R01: High-priority tickets require escalation.

    if (
        prediction.priority == "high"
        and not prediction.requires_human_escalation
    ):
        violations.append(
            "R01: High-priority tickets require human escalation."
        )

    # R02: Security incidents require high priority.

    if (
        context.security_flag
        and prediction.priority != "high"
    ):
        violations.append(
            "R02: Security incidents require high priority."
        )

    # R03: Security incidents require escalation.

    if (
        context.security_flag
        and not prediction.requires_human_escalation
    ):
        violations.append(
            "R03: Security incidents require human escalation."
        )

    # R04: Large incidents require high priority.

    if (
        context.affected_users > LARGE_INCIDENT_THRESHOLD
        and prediction.priority != "high"
    ):
        violations.append(
            "R04: Incidents affecting more than "
            f"{LARGE_INCIDENT_THRESHOLD} users require high priority."
        )

    return violations


def apply_business_rules(
    prediction: ModelPrediction,
    context: TicketContext,
) -> tuple[ModelPrediction, list[str]]:
    """Apply deterministic corrections without modifying the original."""

    corrections: list[str] = []

    data = prediction.model_dump()

    # R02: Enforce security priority.

    if context.security_flag:

        if data["priority"] != "high":

            data["priority"] = "high"

            corrections.append(
                "R02: Security incident upgraded to high priority."
            )

        # R03: Enforce security escalation.

        if not data["requires_human_escalation"]:

            data["requires_human_escalation"] = True

            corrections.append(
                "R03: Security incident escalated to human."
            )

    # R04: Enforce large incident priority.

    if context.affected_users > LARGE_INCIDENT_THRESHOLD:

        if data["priority"] != "high":

            data["priority"] = "high"

            corrections.append(
                "R04: Large incident upgraded to high priority."
            )

    # R01: Enforce escalation after all priority corrections.

    if (
        data["priority"] == "high"
        and not data["requires_human_escalation"]
    ):

        data["requires_human_escalation"] = True

        corrections.append(
            "R01: High-priority ticket escalated to human."
        )

    # Revalidate the corrected data structure.

    corrected_prediction = ModelPrediction.model_validate(data)

    # Revalidate business policies.

    remaining_violations = validate_business_rules(
        corrected_prediction,
        context,
    )

    if remaining_violations:

        raise RuntimeError(
            "Business policy correction failed: "
            + " | ".join(remaining_violations)
        )

    return corrected_prediction, corrections