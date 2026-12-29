import requests

BASE_URL = "http://127.0.0.1:8000"


def make_payload(security_flag=False):
    return {
        "ticket": {
            "ticket_id": "TEST-001",
            "description": "My payment failed."
        },
        "context": {
            "customer_id": 123,
            "security_flag": security_flag,
            "affected_users": 1
        }
    }


def test_health():
    response = requests.get(
        f"{BASE_URL}/healthz",
        timeout=10
    )

    assert response.status_code == 200


def test_valid_request():
    response = requests.post(
        f"{BASE_URL}/v1/triage",
        json=make_payload(),
        timeout=60
    )

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "accepted"
    assert result["final_prediction"]["category"] == "billing"
    assert result["attempts"] >= 1


def test_invalid_boolean():
    response = requests.post(
        f"{BASE_URL}/v1/triage",
        json=make_payload(security_flag="false"),
        timeout=10
    )

    assert response.status_code == 422


def test_security_override():
    response = requests.post(
        f"{BASE_URL}/v1/triage",
        json=make_payload(security_flag=True),
        timeout=10
    )

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "human_review"
    assert result["requires_human_escalation"] is True
    assert result["attempts"] == 0
    assert result["original_prediction"] is None
    assert result["final_prediction"] is None