import pytest
import requests

from fastapi.testclient import TestClient

from ticket_triage import api
from ticket_triage.classifier import TicketClassifier
from ticket_triage.ollama_client import Reply

import json
import logging

class FakeOllamaClient:

    max_retries = 0

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def chat(self, *args, **kwargs):

        self.calls += 1

        if not self.responses:
            raise AssertionError("Unexpected model call")

        response = self.responses.pop(0)

        if isinstance(response, Exception):
            raise response

        return response


def make_reply(text):
    return Reply(
        text=text,
        attempts=1,
        elapsed_s=0.01,
        generated_tokens=20,
    )


VALID_REPLY = make_reply(
    '{"category":"billing",'
    '"priority":"medium",'
    '"requires_human_escalation":false}'
)


def call_api(
    monkeypatch,
    responses,
    security_flag=False,
):

    fake = FakeOllamaClient(responses)

    classifier = TicketClassifier(
        client=fake,
        prompt_version="v2.2.0",
        max_attempts=3,
        retry_delay=0,
    )

    monkeypatch.setattr(api, "classifier", classifier)

    with TestClient(api.app) as client:

        response = client.post(
            "/v1/triage",
            json={
                "ticket": {
                    "ticket_id": "RESILIENCE-001",
                    "description": "My payment failed.",
                },
                "context": {
                    "customer_id": 123,
                    "security_flag": security_flag,
                    "affected_users": 1,
                },
            },
        )

    assert response.status_code == 200

    return response.json(), fake.calls


def test_connection_timeout_recovery(monkeypatch):

    result, calls = call_api(
        monkeypatch,
        [
            requests.ConnectTimeout("Simulated timeout"),
            VALID_REPLY,
        ],
    )

    assert result["status"] == "recovered_by_retry"
    assert result["attempts"] == 2
    assert calls == 2


@pytest.mark.parametrize(
    "failure",
    [
        requests.ConnectionError("Ollama unavailable"),
        requests.ReadTimeout("Response timed out"),
    ],
)
def test_unrecoverable_connection_failure(
    monkeypatch,
    failure,
):

    result, calls = call_api(
        monkeypatch,
        [failure],
    )

    assert result["status"] == "human_review"
    assert result["final_prediction"] is None
    assert result["requires_human_escalation"] is True
    assert result["attempts"] == 1
    assert calls == 1


def test_invalid_output_exhaustion(monkeypatch):

    result, calls = call_api(
        monkeypatch,
        [make_reply("not valid JSON")] * 3,
    )

    assert result["status"] == "human_review"
    assert result["final_prediction"] is None
    assert result["requires_human_escalation"] is True
    assert result["attempts"] == 3
    assert calls == 3


def test_security_override_without_llm(monkeypatch):

    result, calls = call_api(
        monkeypatch,
        [],
        security_flag=True,
    )

    assert result["status"] == "human_review"
    assert result["operational_priority"] == "high"
    assert result["attempts"] == 0
    assert calls == 0


def test_retry_traceability(monkeypatch, caplog):

    caplog.set_level(
        logging.INFO,
        logger="uvicorn.error.ticket_triage",
    )

    result, calls = call_api(
        monkeypatch,
        [
            requests.ConnectTimeout("Simulated timeout"),
            make_reply("Invalid JSON"),
            VALID_REPLY,
        ],
    )

    assert result["status"] == "recovered_by_retry"
    assert calls == 3

    events = [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name == "uvicorn.error.ticket_triage"
    ]

    actual = [
        (event["event"], event["attempt"])
        for event in events
        if "attempt" in event
    ]

    expected = [
        ("llm_attempt_started", 1),
        ("llm_attempt_failed", 1),
        ("llm_attempt_started", 2),
        ("llm_attempt_completed", 2),
        ("llm_output_validation_failed", 2),
        ("llm_attempt_started", 3),
        ("llm_attempt_completed", 3),
        ("llm_output_validation_passed", 3),
        ("business_policy_checked", 3),
    ]

    assert actual == expected

    trace_ids = {
        event["trace_id"] for event in events
    }

    assert len(trace_ids) == 1