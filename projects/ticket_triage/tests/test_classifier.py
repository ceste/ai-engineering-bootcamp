"""Integration tests for the ticket classification workflow."""

import json

from unittest.mock import MagicMock, patch

import pytest
import requests

from ticket_triage.classifier import TicketClassifier

from ticket_triage.ollama_client import OllamaClient

from ticket_triage.schemas import (
    Priority,
    TicketContext,
    TicketInput,
    TriageStatus,
)


# ============================================================
# Helper functions
# ============================================================


def make_prediction(
    category: str = "technical",
    priority: str = "medium",
    escalation: bool = False,
) -> str:
    """Create a simulated model prediction."""

    return json.dumps(
        {
            "category": category,
            "priority": priority,
            "requires_human_escalation": escalation,
        }
    )


def make_response(
    content: str = "",
    *,
    status_code: int = 200,
    done_reason: str = "stop",
) -> MagicMock:
    """Create a simulated Ollama HTTP response."""

    response = MagicMock(spec=requests.Response)

    response.status_code = status_code

    response.__enter__.return_value = response
    response.__exit__.return_value = False

    if status_code >= 400:

        response.raise_for_status.side_effect = (
            requests.HTTPError(
                f"HTTP {status_code}",
                response=response,
            )
        )

    response.json.return_value = {
        "model": "qwen3:4b-instruct",
        "message": {
            "role": "assistant",
            "content": content,
        },
        "done": True,
        "done_reason": done_reason,
        "eval_count": 27,
    }

    return response


# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def classifier() -> TicketClassifier:
    """Create a classifier without retry waiting time."""

    return TicketClassifier(
        max_attempts=3,
        retry_delay=0,
    )


@pytest.fixture
def ticket() -> TicketInput:

    return TicketInput(
        ticket_id="T001",
        description="My internet connection is slow.",
    )


@pytest.fixture
def context() -> TicketContext:

    return TicketContext(
        customer_id=987654321,
        security_flag=False,
        affected_users=1,
    )


@pytest.fixture
def mock_post():

    with patch(
        "ticket_triage.ollama_client.requests.post"
    ) as mocked_request:

        yield mocked_request


# ============================================================
# Successful classification
# ============================================================


def test_successful_classification(
    classifier,
    ticket,
    context,
    mock_post,
) -> None:

    mock_post.return_value = make_response(
        make_prediction()
    )

    result = classifier.classify(ticket, context)

    assert result.status == TriageStatus.ACCEPTED

    assert result.final_prediction.category == "technical"

    assert result.operational_priority == Priority.MEDIUM

    assert result.routing_department == "technical_support"

    assert result.requires_human_escalation is False

    assert result.attempts == 1
    assert result.errors == []
    assert result.corrections == []

    assert result.latency_seconds >= 0

    mock_post.assert_called_once()


# ============================================================
# Business corrections
# ============================================================


def test_high_priority_override(
    classifier,
    ticket,
    context,
    mock_post,
) -> None:

    mock_post.return_value = make_response(
        make_prediction(
            priority="high",
            escalation=False,
        )
    )

    result = classifier.classify(ticket, context)

    assert result.status == (
        TriageStatus.RECOVERED_BY_OVERRIDE
    )

    assert (
        result.original_prediction.requires_human_escalation
        is False
    )

    assert (
        result.final_prediction.requires_human_escalation
        is True
    )

    assert result.operational_priority == Priority.HIGH

    assert len(result.corrections) == 1

    assert result.corrections[0].startswith("R01:")

    mock_post.assert_called_once()


# ============================================================
# Immediate operational escalation
# ============================================================


@pytest.mark.parametrize(
    "security_flag,affected_users",
    [
        (True, 1),
        (True, 5000),
        (False, 101),
        (False, 50000),
    ],
)
def test_immediate_escalation(
    classifier,
    ticket,
    mock_post,
    security_flag,
    affected_users,
) -> None:

    trusted_context = TicketContext(
        customer_id=1001,
        security_flag=security_flag,
        affected_users=affected_users,
    )

    result = classifier.classify(
        ticket,
        trusted_context,
    )

    assert result.status == TriageStatus.HUMAN_REVIEW

    assert result.operational_priority == Priority.HIGH

    assert result.requires_human_escalation is True

    assert result.attempts == 0

    assert result.original_prediction is None
    assert result.final_prediction is None

    mock_post.assert_not_called()


def test_exact_incident_threshold(
    classifier,
    ticket,
    mock_post,
) -> None:

    trusted_context = TicketContext(
        customer_id=1001,
        security_flag=False,
        affected_users=100,
    )

    mock_post.return_value = make_response(
        make_prediction()
    )

    result = classifier.classify(
        ticket,
        trusted_context,
    )

    assert result.status == TriageStatus.ACCEPTED

    mock_post.assert_called_once()


# ============================================================
# Schema validation recovery
# ============================================================


@pytest.mark.parametrize(
    "invalid_content",
    [
        '{"category": "billing"',
        make_prediction(category="banana"),
        make_prediction(priority="urgent"),
        '{"category": "technical"}',
    ],
)
def test_invalid_prediction_then_recovery(
    classifier,
    ticket,
    context,
    mock_post,
    invalid_content,
) -> None:

    mock_post.side_effect = [
        make_response(invalid_content),
        make_response(make_prediction()),
    ]

    result = classifier.classify(ticket, context)

    assert result.status == (
        TriageStatus.RECOVERED_BY_RETRY
    )

    assert result.attempts == 2
    assert result.final_prediction.category == "technical"

    assert len(result.errors) == 1

    assert mock_post.call_count == 2


def test_corrective_prompt_added(
    classifier,
    ticket,
    context,
    mock_post,
) -> None:

    mock_post.side_effect = [
        make_response(make_prediction(category="banana")),
        make_response(make_prediction()),
    ]

    classifier.classify(ticket, context)

    first_payload = (
        mock_post.call_args_list[0].kwargs["json"]
    )

    second_payload = (
        mock_post.call_args_list[1].kwargs["json"]
    )

    first_prompt = first_payload["messages"][0]["content"]

    second_prompt = second_payload["messages"][0]["content"]

    assert first_prompt != second_prompt

    assert "ADDITIONAL OUTPUT REQUIREMENT" in second_prompt

    assert "banana" not in second_prompt


def test_repeated_validation_failure(
    classifier,
    ticket,
    context,
    mock_post,
) -> None:

    mock_post.side_effect = [
        make_response(make_prediction(category="banana")),
        make_response('{"category":'),
        make_response(make_prediction(priority="urgent")),
    ]

    result = classifier.classify(ticket, context)

    assert result.status == TriageStatus.HUMAN_REVIEW

    assert result.attempts == 3

    assert result.final_prediction is None

    assert result.operational_priority is None

    assert result.requires_human_escalation is True

    assert len(result.errors) == 3

    assert mock_post.call_count == 3


# ============================================================
# Transport failure recovery
# ============================================================


def test_http_503_then_recovery(
    classifier,
    ticket,
    context,
    mock_post,
) -> None:

    mock_post.side_effect = [
        make_response(status_code=503),
        make_response(make_prediction()),
    ]

    result = classifier.classify(ticket, context)

    assert result.status == (
        TriageStatus.RECOVERED_BY_RETRY
    )

    assert result.attempts == 2
    assert mock_post.call_count == 2


def test_connection_timeout_then_recovery(
    classifier,
    ticket,
    context,
    mock_post,
) -> None:

    mock_post.side_effect = [
        requests.ConnectTimeout(),
        make_response(make_prediction()),
    ]

    result = classifier.classify(ticket, context)

    assert result.status == (
        TriageStatus.RECOVERED_BY_RETRY
    )

    assert result.attempts == 2

    assert mock_post.call_count == 2


@pytest.mark.parametrize(
    "status_code",
    [400, 401, 403, 404],
)
def test_non_retryable_http_error(
    classifier,
    ticket,
    context,
    mock_post,
    status_code,
) -> None:

    mock_post.return_value = make_response(
        status_code=status_code
    )

    result = classifier.classify(ticket, context)

    assert result.status == TriageStatus.HUMAN_REVIEW

    assert result.attempts == 1

    assert result.final_prediction is None

    assert result.requires_human_escalation is True

    mock_post.assert_called_once()


def test_read_timeout_stops_immediately(
    classifier,
    ticket,
    context,
    mock_post,
) -> None:

    mock_post.side_effect = requests.ReadTimeout()

    result = classifier.classify(ticket, context)

    assert result.status == TriageStatus.HUMAN_REVIEW

    assert result.attempts == 1

    mock_post.assert_called_once()


def test_repeated_http_503(
    classifier,
    ticket,
    context,
    mock_post,
) -> None:

    mock_post.side_effect = [
        make_response(status_code=503),
        make_response(status_code=503),
        make_response(status_code=503),
    ]

    result = classifier.classify(ticket, context)

    assert result.status == TriageStatus.HUMAN_REVIEW

    assert result.attempts == 3

    assert mock_post.call_count == 3


# ============================================================
# Adaptive token budget
# ============================================================


def test_truncation_recovery(
    ticket,
    context,
    mock_post,
) -> None:

    classifier = TicketClassifier(
        max_tokens=10,
        retry_delay=0,
    )

    mock_post.side_effect = [
        make_response(
            '{"category":',
            done_reason="length",
        ),
        make_response(
            '{"category": "technical",',
            done_reason="length",
        ),
        make_response(make_prediction()),
    ]

    result = classifier.classify(ticket, context)

    assert result.status == (
        TriageStatus.RECOVERED_BY_RETRY
    )

    assert result.attempts == 3

    token_budgets = [
        call.kwargs["json"]["options"]["num_predict"]
        for call in mock_post.call_args_list
    ]

    assert token_budgets == [10, 20, 40]


# ============================================================
# Combined failure scenarios
# ============================================================


def test_mixed_failures_share_retry_budget(
    classifier,
    ticket,
    context,
    mock_post,
) -> None:

    mock_post.side_effect = [
        make_response(status_code=503),
        make_response('{"category":'),
        make_response(status_code=503),
    ]

    result = classifier.classify(ticket, context)

    assert result.status == TriageStatus.HUMAN_REVIEW

    assert result.attempts == 3

    assert mock_post.call_count == 3

    assert result.final_prediction is None


def test_retry_followed_by_business_override(
    classifier,
    ticket,
    context,
    mock_post,
) -> None:

    mock_post.side_effect = [
        make_response(status_code=503),
        make_response('{"category":'),
        make_response(
            make_prediction(
                priority="high",
                escalation=False,
            )
        ),
    ]

    result = classifier.classify(ticket, context)

    assert result.status == (
        TriageStatus.RECOVERED_BY_OVERRIDE
    )

    assert result.attempts == 3

    assert result.requires_human_escalation is True

    assert result.operational_priority == Priority.HIGH

    assert len(result.corrections) == 1

    assert mock_post.call_count == 3


# ============================================================
# Information separation
# ============================================================


def test_operational_metadata_excluded(
    classifier,
    ticket,
    context,
    mock_post,
) -> None:

    mock_post.return_value = make_response(
        make_prediction()
    )

    classifier.classify(ticket, context)

    payload = mock_post.call_args.kwargs["json"]

    serialized = json.dumps(payload)

    assert str(context.customer_id) not in serialized

    assert "security_flag" not in serialized

    assert "affected_users" not in serialized

    assert ticket.ticket_id not in serialized

    assert (
        payload["messages"][1]["content"]
        == ticket.description
    )


# ============================================================
# Constructor validation
# ============================================================


@pytest.mark.parametrize(
    "max_attempts",
    [0, -1, 4, 10, True, 1.5],
)
def test_invalid_attempt_budget(max_attempts) -> None:

    with pytest.raises(ValueError):

        TicketClassifier(
            max_attempts=max_attempts,
        )


def test_prevent_retry_multiplication() -> None:

    client = OllamaClient(
        max_retries=2,
    )

    with pytest.raises(
        ValueError,
        match="Disable client retries",
    ):

        TicketClassifier(client=client)