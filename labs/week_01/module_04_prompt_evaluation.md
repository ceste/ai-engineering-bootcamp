# Module 4 — Support ticket prompt evaluation

**Decision:** Advance v1.2.0 to holdout evaluation. It classified all 15 development tickets correctly. Compared with v1.1.0, it corrected two tickets and added 25.0 ms to mean latency. Production readiness remains untested.

## Experiment design

The [comparison runner](23_prompt_comparison.py) evaluated three system prompts with the same model, business configuration and [synthetic tickets](19_instruction_design.py). Each prompt saw each ticket three times. One warm-up request preceded the 135 measured requests. The runner shuffled the schedule with seed 42. This seed controls request order only.

| Setting | Value |
|---|---|
| Experiment ID | `a50423bf-3806-4ade-a7ca-602106ac39bc` |
| Model | `qwen3:4b-instruct` via local Ollama |
| Hardware | NVIDIA RTX 5060 Laptop GPU, 8 GB VRAM |
| Generation | Temperature 0.0, top-p 0.95, maximum 32 generated tokens |
| [Telecommunications configuration](../../projects/ticket_triage/config/telecommunications.yaml) | Version 1.0.0 |
| Measured duration | 18.836 seconds |

## Results

| Prompt | Characters | Correct tickets | Accuracy | Mean ms | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|
| [v1.0.0](../../projects/ticket_triage/prompts/classification/v1.0.0.txt) · Categories only | 211 | 10/15 | 66.7% | 132.9 | 124.0 | 189.0 |
| [v1.1.0](../../projects/ticket_triage/prompts/classification/v1.1.0.txt) · Adds definitions | 414 | 13/15 | 86.7% | 130.1 | 125.7 | 165.3 |
| [v1.2.0](../../projects/ticket_triage/prompts/classification/v1.2.0.txt) · Adds decision rules and an output instruction | 723 | 15/15 | 100.0% | 155.1 | 165.3 | 205.2 |

All 135 requests succeeded and returned allowed labels after trimming whitespace and converting to lowercase. Each prompt gave the same label across all three repetitions of each ticket. Consequently, accuracy over 45 requests per version equals accuracy over 15 unique tickets. The baseline repeated five errors consistently.

Latency covers successful requests. P50 is the median. P95 uses the nearest-rank method, taking the 43rd sorted observation out of 45 per version. Character counts measure rendered system prompt length, not token usage.

## Error analysis

Only five tickets changed predictions. Neither revision introduced a correct-to-incorrect regression on this dataset.

| Ticket | Expected | v1.0.0 | v1.1.0 | v1.2.0 |
|---|---|---|---|---|
| T03 · Forgotten password | account | technical | account | account |
| T04 · Service center location | other | account | other | other |
| T08 · Login failure after purchase | account | technical | account | account |
| T12 · OTP rejected during login | account | technical | technical | account |
| T13 · Refund requested after poor service | billing | technical | technical | billing |

The baseline routed nine tickets to technical support. Only five belonged there, giving **55.6% precision** despite **100% recall** for that category. The two later versions reduced unnecessary technical referrals to two and zero respectively.

T13 illustrates the business policy behind the labels. The customer reported poor connectivity but explicitly requested a refund. The expected route was billing. T09 also reflects a local policy of sending unspecified failures to technical support for initial investigation.

## Traceability

The experiment UUID identifies this execution. The SHA-256 prefixes below identify the text used during the run. The local JSON report stores full digests, rendered prompts, the dataset digest and per-request results.

| Version | Template hash prefix | Rendered system prompt hash prefix |
|---|---|---|
| v1.0.0 | `4a02dcd8f5d1` | `c47fe42fb990` |
| v1.1.0 | `24631a7cc3aa` | `a8f8e6dff16d` |
| v1.2.0 | `713c95cedcc4` | `700366b33ede` |

Configuration hash prefix across all versions was `0c2eb9804d5b`. The rendered system prompt excludes the customer ticket.

## Reproduce the comparison

From the repository root, with uv installed and local Ollama running with the model available, run the following command.

```bash
PYTHONPATH=projects/ticket_triage/src \
uv run --locked python labs/week_01/23_prompt_comparison.py
```

Each execution writes a new report under `outputs/evaluations/comparison_<experiment_id>.json`. Git ignores this directory. The original run did not record the model digest or Git revision, so an exact replay cannot be guaranteed.

## Limitations and next decision

These 15 examples informed prompt development. Repeating them measures consistency without increasing the number of independent cases. The final revision changed both decision rules and output wording, so this comparison cannot isolate the effect of either change.

Before deployment, freeze the candidate and evaluate it on unseen tickets, including ambiguous, multi-issue and Indonesian-language complaints. Compare per-category precision and recall, inspect routing regressions and repeat latency measurements under representative load. Record the model digest and code revision for the next run.
