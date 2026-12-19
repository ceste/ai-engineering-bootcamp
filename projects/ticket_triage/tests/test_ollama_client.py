"""Offline tests with simulated HTTP responses."""

import json
from unittest.mock import patch

import pytest
import requests

from ticket_triage.ollama_client import GenerationError, OllamaClient

MESSAGES = [{"role": "user", "content": "Duplicate charge"}]
OK = {"message": {"content": "billing"}, "done": True, "done_reason": "stop", "eval_count": 2}


def response(status=200, body=None):
    result = requests.Response()
    result.status_code = status
    result._content = (body if body is not None else json.dumps(OK)).encode()
    result._content_consumed = True
    return result


@pytest.fixture
def http():
    with patch("ticket_triage.ollama_client.requests.post") as post, patch(
        "ticket_triage.ollama_client.time.sleep"
    ) as sleep:
        yield post, sleep


def test_recovery(http):
    post, sleep = http
    post.side_effect = [requests.ConnectTimeout(), response(503), response()]
    reply = OllamaClient().chat(MESSAGES)
    assert (reply.text, reply.attempts, reply.generated_tokens) == ("billing", 3, 2)
    assert [c.args[0] for c in sleep.call_args_list] == [0.5, 1.0]


@pytest.mark.parametrize("status,retries,expected", [(404, 2, 1), (503, 0, 1), (503, 2, 3)])
def test_http_limits(http, status, retries, expected):
    post, _ = http
    post.side_effect = [response(status) for _ in range(3)]
    with pytest.raises(requests.HTTPError):
        OllamaClient(max_retries=retries).chat(MESSAGES)
    assert post.call_count == expected


def test_read_timeout(http):
    post, _ = http
    post.side_effect = requests.ReadTimeout()
    with pytest.raises(requests.ReadTimeout):
        OllamaClient().chat(MESSAGES)
    assert post.call_count == 1


@pytest.mark.parametrize("body", [
    "invalid", json.dumps({**OK, "done_reason": "length"}),
    json.dumps({**OK, "message": {"content": " "}}),
])
def test_bad_output(http, body):
    post, _ = http
    post.return_value = response(body=body)
    with pytest.raises(GenerationError):
        OllamaClient().chat(MESSAGES)
    assert post.call_count == 1


@pytest.mark.parametrize("ending", ["", '{"error":"failed"}'])
def test_interrupted_stream(http, ending):
    post, _ = http
    post.return_value = response(body='{"message":{"content":"bill"}}\n' + ending)
    chunks = []
    with pytest.raises(GenerationError):
        OllamaClient().chat(MESSAGES, emit=chunks.append)
    assert chunks == ["bill"]
    assert post.call_count == 1


def test_complete_stream(http):
    post, _ = http
    post.return_value = response(body='{"message":{"content":"bill"}}\n' + json.dumps(
        {**OK, "message": {"content": "ing"}}
    ))
    chunks = []
    reply = OllamaClient().chat(MESSAGES, emit=chunks.append)
    assert chunks == ["bill", "ing"]
    assert reply.text == "billing"
