"""Unit tests for support ticket triage schemas."""

import json

import pytest

from pydantic import ValidationError

from ticket_triage.schemas import (
    ModelPrediction,
    TicketContext,
    TicketInput,
    TriageResult,
    TriageStatus,
)


# ============================================================
# Shared test data
# ============================================================


@pytest.fixture
def valid_prediction() -> ModelPrediction:
    """Return a valid model prediction."""

    return ModelPrediction(
        category="billing",
        priority="high",
        requires_human_escalation=True,
    )


@pytest.fixture
def valid_result_data(
    valid_prediction: ModelPrediction,
) -> dict:
    """Return valid application result data."""

    return {
        "ticket_id": "T001",
        "status": TriageStatus.ACCEPTED,
        "original_prediction": valid_prediction,
        "final_prediction": valid_prediction,
        "routing_department": "billing_support",
        "requires_human_escalation": True,
        "attempts": 1,
        "latency_seconds": 0.85,
    }


# ============================================================
# TicketInput
# ============================================================


def test_valid_ticket_input() -> None:

    ticket = TicketInput(
        ticket_id="T001",
        description="I was charged twice.",
    )

    assert ticket.ticket_id == "T001"
    assert ticket.description == "I was charged twice."


def test_ticket_description_whitespace() -> None:

    ticket = TicketInput(
        ticket_id="T001",
        description="   I was charged twice.   ",
    )

    assert ticket.description == "I was charged twice."


@pytest.mark.parametrize(
    "description",
    [
        "",
        "     ",
        "\n\t",
        None,
        123,
        "a" * 5001,
    ],
)
def test_invalid_ticket_description(description) -> None:

    with pytest.raises(ValidationError):

        TicketInput(
            ticket_id="T001",
            description=description,
        )


@pytest.mark.parametrize(
    "ticket_id",
    [
        "",
        None,
        123,
        "T" * 65,
    ],
)
def test_invalid_ticket_id(ticket_id) -> None:

    with pytest.raises(ValidationError):

        TicketInput(
            ticket_id=ticket_id,
            description="My internet is slow.",
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("security_flag", False),
        ("affected_users", 1),
        ("customer_id", 1001),
        ("priority", "low"),
        ("requires_human_escalation", False),
    ],
)
def test_customer_cannot_supply_protected_fields(
    field,
    value,
) -> None:

    data = {
        "ticket_id": "T001",
        "description": "My internet is slow.",
        field: value,
    }

    with pytest.raises(ValidationError) as error:

        TicketInput.model_validate(data)

    assert error.value.errors()[0]["type"] == "extra_forbidden"


# ============================================================
# TicketContext
# ============================================================


def test_valid_ticket_context() -> None:

    context = TicketContext(
        customer_id=1001,
        security_flag=False,
        affected_users=1,
    )

    assert context.customer_id == 1001
    assert context.security_flag is False
    assert context.affected_users == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("customer_id", 0),
        ("customer_id", -1),
        ("customer_id", "1001"),
        ("customer_id", True),
        ("security_flag", "false"),
        ("security_flag", 0),
        ("security_flag", None),
        ("affected_users", 0),
        ("affected_users", -10),
        ("affected_users", "100"),
        ("affected_users", 1.5),
    ],
)
def test_invalid_ticket_context(field, value) -> None:

    data = {
        "customer_id": 1001,
        "security_flag": False,
        "affected_users": 1,
    }

    data[field] = value

    with pytest.raises(ValidationError):

        TicketContext.model_validate(data)


def test_context_rejects_extra_fields() -> None:

    with pytest.raises(ValidationError):

        TicketContext.model_validate(
            {
                "customer_id": 1001,
                "security_flag": False,
                "affected_users": 1,
                "unknown_field": "unexpected",
            }
        )


# ============================================================
# ModelPrediction
# ============================================================


@pytest.mark.parametrize(
    "category",
    [
        "billing",
        "technical",
        "account",
        "other",
    ],
)
def test_valid_categories(category) -> None:

    prediction = ModelPrediction(
        category=category,
        priority="medium",
        requires_human_escalation=False,
    )

    assert prediction.category == category


@pytest.mark.parametrize(
    "priority",
    [
        "low",
        "medium",
        "high",
    ],
)
def test_valid_priorities(priority) -> None:

    prediction = ModelPrediction(
        category="technical",
        priority=priority,
        requires_human_escalation=True,
    )

    assert prediction.priority == priority


@pytest.mark.parametrize(
    "category",
    [
        "banana",
        "payment",
        "BILLING",
        "fraud",
        "",
        None,
        123,
    ],
)
def test_invalid_categories(category) -> None:

    with pytest.raises(ValidationError):

        ModelPrediction(
            category=category,
            priority="medium",
            requires_human_escalation=False,
        )


@pytest.mark.parametrize(
    "priority",
    [
        "urgent",
        "critical",
        "HIGH",
        "",
        None,
        123,
    ],
)
def test_invalid_priorities(priority) -> None:

    with pytest.raises(ValidationError):

        ModelPrediction(
            category="billing",
            priority=priority,
            requires_human_escalation=False,
        )


@pytest.mark.parametrize(
    "value",
    [
        "true",
        "false",
        1,
        0,
        None,
    ],
)
def test_strict_escalation_boolean(value) -> None:

    with pytest.raises(ValidationError):

        ModelPrediction(
            category="billing",
            priority="medium",
            requires_human_escalation=value,
        )


@pytest.mark.parametrize(
    "field",
    [
        "category",
        "priority",
        "requires_human_escalation",
    ],
)
def test_missing_prediction_fields(field) -> None:

    data = {
        "category": "billing",
        "priority": "high",
        "requires_human_escalation": True,
    }

    del data[field]

    with pytest.raises(ValidationError) as error:

        ModelPrediction.model_validate(data)

    issue = error.value.errors()[0]

    assert issue["type"] == "missing"
    assert issue["loc"] == (field,)


def test_prediction_rejects_extra_fields() -> None:

    data = {
        "category": "billing",
        "priority": "high",
        "requires_human_escalation": True,
        "customer_id": 9999,
    }

    with pytest.raises(ValidationError):

        ModelPrediction.model_validate(data)


def test_prediction_from_json() -> None:

    raw = """
    {
        "category": "technical",
        "priority": "medium",
        "requires_human_escalation": false
    }
    """

    prediction = ModelPrediction.model_validate_json(raw)

    assert prediction.category == "technical"
    assert prediction.priority == "medium"
    assert prediction.requires_human_escalation is False


@pytest.mark.parametrize(
    "raw",
    [
        "",
        '{"category": "billing"',
        '{"category": "billing",}',
        "{'category': 'billing'}",
        'Here is the result: {"category": "billing"}',
    ],
)
def test_malformed_prediction_json(raw) -> None:

    with pytest.raises(ValidationError) as error:

        ModelPrediction.model_validate_json(raw)

    assert error.value.errors()[0]["type"] == "json_invalid"


def test_prediction_json_round_trip(
    valid_prediction: ModelPrediction,
) -> None:

    serialized = valid_prediction.model_dump_json()

    restored = ModelPrediction.model_validate_json(
        serialized
    )

    assert isinstance(serialized, str)
    assert restored == valid_prediction


def test_generated_json_schema() -> None:

    schema = ModelPrediction.model_json_schema()

    assert schema["type"] == "object"

    assert schema["additionalProperties"] is False

    assert set(schema["required"]) == {
        "category",
        "priority",
        "requires_human_escalation",
    }

    assert set(
        schema["properties"]["category"]["enum"]
    ) == {
        "billing",
        "technical",
        "account",
        "other",
    }

    assert set(
        schema["properties"]["priority"]["enum"]
    ) == {
        "low",
        "medium",
        "high",
    }

    assert (
        schema["properties"]["requires_human_escalation"]["type"]
        == "boolean"
    )


# ============================================================
# TriageResult
# ============================================================


def test_valid_accepted_result(valid_result_data) -> None:

    result = TriageResult.model_validate(
        valid_result_data
    )

    assert result.status == TriageStatus.ACCEPTED
    assert result.attempts == 1
    assert result.corrections == []
    assert result.errors == []


def test_valid_retry_result(valid_result_data) -> None:

    valid_result_data["status"] = (
        TriageStatus.RECOVERED_BY_RETRY
    )

    valid_result_data["attempts"] = 2
    valid_result_data["errors"] = ["Invalid JSON"]

    result = TriageResult.model_validate(
        valid_result_data
    )

    assert result.attempts == 2


def test_valid_override_result(valid_result_data) -> None:

    valid_result_data["status"] = (
        TriageStatus.RECOVERED_BY_OVERRIDE
    )

    valid_result_data["original_prediction"] = ModelPrediction(
        category="billing",
        priority="high",
        requires_human_escalation=False,
    )

    valid_result_data["corrections"] = [
        "R01: High-priority ticket escalated."
    ]

    result = TriageResult.model_validate(
        valid_result_data
    )

    assert len(result.corrections) == 1

    assert (
        result.original_prediction
        != result.final_prediction
    )


def test_valid_human_review_result() -> None:

    result = TriageResult(
        ticket_id="T002",
        status=TriageStatus.HUMAN_REVIEW,
        requires_human_escalation=True,
        attempts=3,
        latency_seconds=2.5,
        errors=["Repeated validation failure."],
    )

    assert result.final_prediction is None
    assert result.requires_human_escalation is True


def test_valid_context_error_result() -> None:

    result = TriageResult(
        ticket_id="T003",
        status=TriageStatus.CONTEXT_ERROR,
        requires_human_escalation=True,
        attempts=0,
        latency_seconds=0.0,
        errors=["Invalid customer ID."],
    )

    assert result.attempts == 0
    assert result.final_prediction is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("attempts", -1),
        ("attempts", "1"),
        ("latency_seconds", -0.5),
        ("latency_seconds", float("nan")),
        ("latency_seconds", float("inf")),
        ("requires_human_escalation", "true"),
        ("status", "unknown"),
    ],
)
def test_invalid_result_fields(
    valid_result_data,
    field,
    value,
) -> None:

    valid_result_data[field] = value

    with pytest.raises(ValidationError):

        TriageResult.model_validate(valid_result_data)


@pytest.mark.parametrize(
    "field",
    [
        "original_prediction",
        "final_prediction",
        "routing_department",
    ],
)
def test_accepted_result_requires_complete_data(
    valid_result_data,
    field,
) -> None:

    valid_result_data[field] = None

    with pytest.raises(ValidationError):

        TriageResult.model_validate(valid_result_data)


def test_accepted_requires_one_attempt(
    valid_result_data,
) -> None:

    valid_result_data["attempts"] = 2

    with pytest.raises(ValidationError):

        TriageResult.model_validate(valid_result_data)


def test_retry_requires_multiple_attempts(
    valid_result_data,
) -> None:

    valid_result_data["status"] = (
        TriageStatus.RECOVERED_BY_RETRY
    )

    valid_result_data["attempts"] = 1

    with pytest.raises(ValidationError):

        TriageResult.model_validate(valid_result_data)


def test_override_requires_corrections(
    valid_result_data,
) -> None:

    valid_result_data["status"] = (
        TriageStatus.RECOVERED_BY_OVERRIDE
    )

    valid_result_data["corrections"] = []

    with pytest.raises(ValidationError):

        TriageResult.model_validate(valid_result_data)


def test_escalation_must_match_final_prediction(
    valid_result_data,
) -> None:

    valid_result_data["requires_human_escalation"] = False

    with pytest.raises(ValidationError):

        TriageResult.model_validate(valid_result_data)


def test_human_review_requires_escalation() -> None:

    with pytest.raises(ValidationError):

        TriageResult(
            ticket_id="T004",
            status=TriageStatus.HUMAN_REVIEW,
            requires_human_escalation=False,
            attempts=3,
            latency_seconds=2.5,
        )


def test_human_review_rejects_final_prediction(
    valid_prediction,
) -> None:

    with pytest.raises(ValidationError):

        TriageResult(
            ticket_id="T005",
            status=TriageStatus.HUMAN_REVIEW,
            final_prediction=valid_prediction,
            requires_human_escalation=True,
            attempts=3,
            latency_seconds=2.5,
        )


def test_context_error_requires_zero_attempts() -> None:

    with pytest.raises(ValidationError):

        TriageResult(
            ticket_id="T006",
            status=TriageStatus.CONTEXT_ERROR,
            requires_human_escalation=True,
            attempts=1,
            latency_seconds=0.1,
        )


def test_result_serialization(valid_result_data) -> None:

    result = TriageResult.model_validate(
        valid_result_data
    )

    serialized = result.model_dump_json()

    data = json.loads(serialized)

    assert data["status"] == "accepted"

    assert data["final_prediction"]["category"] == "billing"

    assert data["routing_department"] == "billing_support"

    assert data["requires_human_escalation"] is True