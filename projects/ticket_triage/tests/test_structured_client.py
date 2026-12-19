"""Test structured generation support in OllamaClient."""

import json

# from unittest.mock import Mock, patch
from unittest.mock import MagicMock, patch

import pytest
import requests

from pydantic import ValidationError

from ticket_triage.ollama_client import (
    GenerationError,
    OllamaClient,
)

from ticket_triage.schemas import ModelPrediction


# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def client() -> OllamaClient:
    """Create a client with retries disabled."""

    return OllamaClient(
        model="qwen3:4b-instruct",
        max_retries=0,
    )


@pytest.fixture
def messages() -> list[dict[str, str]]:
    """Return sample conversation messages."""

    return [
        {
            "role": "system",
            "content": "Classify the customer ticket.",
        },
        {
            "role": "user",
            "content": "I was charged twice.",
        },
    ]


@pytest.fixture
def valid_content() -> str:
    """Return a valid structured model response."""

    return json.dumps(
        {
            "category": "billing",
            "priority": "high",
            "requires_human_escalation": True,
        }
    )


@pytest.fixture
def mock_post(valid_content):
    """Replace the HTTP request with a controlled response."""

    response = MagicMock(spec=requests.Response)

    response.status_code = 200

    # Support context manager behavior.
    response.__enter__.return_value = response
    response.__exit__.return_value = False

    response.json.return_value = {
        "model": "qwen3:4b-instruct",
        "message": {
            "role": "assistant",
            "content": valid_content,
        },
        "done": True,
        "done_reason": "stop",
        "eval_count": 27,
    }

    with patch(
        "ticket_triage.ollama_client.requests.post",
        return_value=response,
    ) as mocked_request:

        yield mocked_request

# ============================================================
# Backward compatibility
# ============================================================


def test_default_request_has_no_format(
    client,
    messages,
    mock_post,
) -> None:

    client.chat(messages)

    mock_post.assert_called_once()

    payload = mock_post.call_args.kwargs["json"]

    assert "format" not in payload


def test_explicit_none_has_no_format(
    client,
    messages,
    mock_post,
) -> None:

    client.chat(
        messages,
        response_format=None,
    )

    payload = mock_post.call_args.kwargs["json"]

    assert "format" not in payload


# ============================================================
# JSON mode
# ============================================================


def test_json_mode_payload(
    client,
    messages,
    mock_post,
) -> None:

    client.chat(
        messages,
        response_format="json",
    )

    payload = mock_post.call_args.kwargs["json"]

    assert payload["format"] == "json"


# ============================================================
# Schema-constrained generation
# ============================================================


def test_schema_payload(
    client,
    messages,
    mock_post,
) -> None:

    schema = ModelPrediction.model_json_schema()

    client.chat(
        messages,
        response_format=schema,
    )

    payload = mock_post.call_args.kwargs["json"]

    assert payload["format"] == schema

    assert payload["format"]["type"] == "object"

    assert payload["format"]["additionalProperties"] is False


def test_schema_required_fields(
    client,
    messages,
    mock_post,
) -> None:

    schema = ModelPrediction.model_json_schema()

    client.chat(
        messages,
        response_format=schema,
    )

    payload = mock_post.call_args.kwargs["json"]

    required = payload["format"]["required"]

    assert set(required) == {
        "category",
        "priority",
        "requires_human_escalation",
    }


def test_generation_options_preserved(
    client,
    messages,
    mock_post,
) -> None:

    client.chat(
        messages,
        response_format=ModelPrediction.model_json_schema(),
        max_tokens=128,
        temperature=0.2,
        top_p=0.85,
    )

    payload = mock_post.call_args.kwargs["json"]

    assert payload["options"]["num_predict"] == 128
    assert payload["options"]["temperature"] == 0.2
    assert payload["options"]["top_p"] == 0.85

    assert payload["messages"] == messages
    assert payload["model"] == "qwen3:4b-instruct"

    assert payload["stream"] is False


# ============================================================
# Invalid response formats
# ============================================================


@pytest.mark.parametrize(
    "invalid_format",
    [
        "xml",
        "yaml",
        "JSON",
        "",
        123,
        True,
        [],
        {},
    ],
)
def test_invalid_response_format(
    client,
    messages,
    mock_post,
    invalid_format,
) -> None:

    with pytest.raises(
        ValueError,
        match="response_format",
    ):

        client.chat(
            messages,
            response_format=invalid_format,
        )

    mock_post.assert_not_called()


# ============================================================
# Response handling
# ============================================================


def test_structured_response(
    client,
    messages,
    mock_post,
    valid_content,
) -> None:

    reply = client.chat(
        messages,
        response_format=ModelPrediction.model_json_schema(),
    )

    assert reply.text == valid_content
    assert reply.attempts == 1
    assert reply.generated_tokens == 27
    assert reply.elapsed_s >= 0

    assert isinstance(reply.text, str)


def test_structured_response_pydantic_validation(
    client,
    messages,
    mock_post,
) -> None:

    reply = client.chat(
        messages,
        response_format=ModelPrediction.model_json_schema(),
    )

    prediction = ModelPrediction.model_validate_json(
        reply.text
    )

    assert prediction.category == "billing"
    assert prediction.priority == "high"

    assert prediction.requires_human_escalation is True


def test_invalid_model_output_rejected_by_pydantic(
    client,
    messages,
    mock_post,
) -> None:

    mock_post.return_value.json.return_value[
        "message"
    ]["content"] = json.dumps(
        {
            "category": "banana",
            "priority": "high",
            "requires_human_escalation": True,
        }
    )

    reply = client.chat(
        messages,
        response_format=ModelPrediction.model_json_schema(),
    )

    with pytest.raises(ValidationError):

        ModelPrediction.model_validate_json(
            reply.text
        )


def test_truncated_structured_response(
    client,
    messages,
    mock_post,
) -> None:

    response = mock_post.return_value.json.return_value

    response["done_reason"] = "length"

    response["message"]["content"] = (
        '{"category": "billing"'
    )

    with pytest.raises(GenerationError):

        client.chat(
            messages,
            response_format=ModelPrediction.model_json_schema(),
        )