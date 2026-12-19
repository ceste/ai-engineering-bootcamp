# Support ticket triage · Module 3

From the repository root, use the existing locked requests and pytest dependencies.

```bash
uv sync --locked
uv run python labs/week_01/15_retry_policy.py
PYTHONPATH=projects/ticket_triage/src uv run python -m pytest -q projects/ticket_triage/tests
PYTHONPATH=projects/ticket_triage/src uv run --env-file .env python -m ticket_triage.demo
```

The last command requires local Ollama and qwen3:4b-instruct. Omit --env-file .env for defaults. The demo reads TRIAGE_BASE_URL, TRIAGE_MODEL, TRIAGE_MAX_RETRIES, TRIAGE_TIMEOUT, TRIAGE_MAX_TOKENS, TRIAGE_TEMPERATURE and TRIAGE_TOP_P. This client fixes thinking off and context at 4096 for the baseline.

Pass a list of messages to OllamaClient.chat. Supplying an emit callback enables streaming. Display chunks as provisional text. Append the completed Reply.text to user history only after success. The caller owns history and validates task-specific labels. Reply.elapsed_s includes retries and waits.

Only connect timeouts and HTTP 503 before a stream starts are retried. Read timeouts can occur after processing has started. The read timeout limits inactivity, not total elapsed time. Tests simulate HTTP responses and do not measure model quality.
