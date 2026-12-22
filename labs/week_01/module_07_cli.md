# Module 7 — Local ticket triage

The operator supplies a description and trusted incident context. Use synthetic or redacted data because command arguments may appear in shell history. A future API must obtain trusted context from authorized backend systems.

Run from the repository root after installing the editable project with uv sync --locked. The config and prompt loaders resolve files relative to the source tree. This exercise supports the editable checkout only.

```bash
uv run --locked python -m ticket_triage --help
uv run --locked python -m ticket_triage --engine rule --ticket-id T001 --customer-id 1001 --description "I forgot my password." --output pretty
uv run --locked python -m ticket_triage --ticket-id T002 --customer-id 1002 --description "My connection is slow." --affected-users 101
uv run --locked python -m ticket_triage --ticket-id T003 --customer-id 1003 --description "I was charged twice."
uv run --locked python -m pytest projects/ticket_triage/tests -q
```

## Reading the results

- T001 exercises the deterministic path without an Ollama server. Expect account_support.
- T002 uses the default hybrid engine. Expect human_review, high priority, no prediction and zero attempts.
- T003 needs Ollama and qwen3:4b-instruct. The desired result is billing, high priority and escalation. Check the actual result, including corrections and errors.
- Select --engine llm to use the LLM classifier without the additional rule vote. Both inference engines default to prompt v2.1.0. The rule engine ignores model and prompt settings.

The module entry point calls main. The CLI validates arguments, selects an engine and renders its TriageResult. Shared classifiers own retries and deferrals. The hybrid can add an escalation and preserves the original prediction.

Exit 0 means a structured result was produced. Inspect status even on success because human review can also follow exhausted retries. Invalid arguments exit 2. Configuration failures exit 1. JSON is the default output for downstream programs.

Week 1 delivers a local prototype. The Module 6 holdout missed production criteria. CLI tests check integration and do not change that decision.
