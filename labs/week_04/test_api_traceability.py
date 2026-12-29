import json
import logging

from uuid import UUID
from fastapi.testclient import TestClient

from ticket_triage import api
from ticket_triage.rule_classifier import RuleBasedClassifier


def test_trace_correlation(monkeypatch, caplog):

    monkeypatch.setattr(
        api,
        "classifier",
        RuleBasedClassifier(),
    )

    caplog.set_level(
        logging.INFO,
        logger="uvicorn.error.ticket_triage",
    )

    with TestClient(api.app) as client:

        response = client.post(
            "/v1/triage",
            json={
                "ticket": {
                    "ticket_id": "TRACE-001",
                    "description": "My payment failed.",
                },
                "context": {
                    "customer_id": 123,
                    "security_flag": False,
                    "affected_users": 1,
                },
            },
        )

    assert response.status_code == 200

    trace_id = response.headers["X-Trace-ID"]

    assert UUID(trace_id).version == 4

    events = [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name == "uvicorn.error.ticket_triage"
    ]

    assert len(events) == 2

    assert {
        event["event"] for event in events
    } == {
        "triage_completed",
        "http_request_completed",
    }

    assert all(
        event["trace_id"] == trace_id
        for event in events
    )


def test_unique_trace_ids():

    with TestClient(api.app) as client:

        first = client.get("/healthz")
        second = client.get("/healthz")

        assert (
            first.headers["X-Trace-ID"]
            != second.headers["X-Trace-ID"]
        )


def test_invalid_request_traceability():

    with TestClient(api.app) as client:

        response = client.post("/v1/triage", json={})

        assert response.status_code == 422
        assert "X-Trace-ID" in response.headers