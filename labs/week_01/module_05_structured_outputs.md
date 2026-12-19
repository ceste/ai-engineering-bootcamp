# Module 5 — Structured Outputs and Validation

## Objective

Develop a reliable structured classification workflow for a local
LLM-powered telecommunications support ticket triage application.

The implementation combines schema-constrained generation,
application-level validation, deterministic business policies,
bounded retries and human-review fallback.

## Development environment

| Component | Specification |
|---|---|
| Operating system | Linux Mint 22.2 |
| Python | 3.12.3 |
| Dependency management | uv |
| Inference server | Ollama 0.18.2 |
| Model | qwen3:4b-instruct |
| Quantization | Q4_K_M |
| GPU | NVIDIA RTX 5060 Laptop GPU |
| GPU memory | 8 GB |
| Validation | Pydantic |
| Testing | pytest |

## 1. Validation architecture

The application distinguishes four levels of output quality.

| Level | Responsibility |
|---|---|
| Syntax validation | Determine whether generated JSON can be parsed |
| Schema validation | Verify required fields, data types and allowed values |
| Business validation | Enforce deterministic operational policies |
| Semantic evaluation | Compare predictions against independently labeled examples |

A prediction can satisfy structural and business requirements while
still containing an incorrect classification.

Semantic evaluation is addressed separately in Module 6.

## 2. Structured generation experiments

Three generation approaches were investigated.

- Prompt-based JSON generation.
- Ollama JSON mode.
- JSON Schema-constrained generation.

The initial experiment used five synthetic telecommunications tickets.

| Generation mode | Token limit | JSON validity | Schema validity | Category accuracy |
|---|---:|---:|---:|---:|
| Prompt-based JSON | 128 | 100% | 100% | 100% |
| Ollama JSON mode | 128 | 100% | 100% | 100% |

Both approaches successfully classified the five development examples.

The experiment was repeated with a deliberately insufficient output
token budget.

| Generation mode | Token limit | JSON validity | Truncation rate |
|---|---:|---:|---:|
| Prompt-based JSON | 10 | 0% | 100% |
| Ollama JSON mode | 10 | 0% | 100% |

JSON mode cannot guarantee a complete response when generation is
interrupted by an insufficient token budget.

The sample size is insufficient to establish comparative reliability
or generalization performance.

## 3. Application architecture

```mermaid
flowchart TD
    A[Customer ticket] --> B[TicketInput validation]
    C[Trusted context] --> D[Operational urgency checks]
    B --> D
    D -->|Urgent| E[High-priority human review]
    D -->|Routine| F[Prompt rendering]
    F --> G[Ollama inference]
    G --> H[Prediction validation]
    H -->|Invalid| I[Bounded recovery]
    I -->|Retry| G
    I -->|Exhausted| J[Human review]
    H -->|Valid| K[Business policies]
    K --> L[Department routing]
    L --> M[TriageResult]
```

## 4. Application components

| Component | Responsibility |
|---|---|
| config_loader.py | Load and validate business configuration |
| prompt_loader.py | Load and render versioned prompt templates |
| ollama_client.py | Communicate with the local inference server |
| schemas.py | Define validated application data structures |
| policies.py | Enforce deterministic business policies |
| classifier.py | Coordinate inference, validation and recovery |

## 5. Prediction schema

The LLM generates three fields.

```json
{
    "category": "billing",
    "priority": "high",
    "requires_human_escalation": true
}
```

Supported categories:

- billing
- technical
- account
- other

Supported priority levels:

- low
- medium
- high

The prediction schema is generated from the Pydantic model and
provided to Ollama through its format parameter.

Generated responses are independently validated before application
processing continues.

## 6. Business policies

| Rule | Condition | Required action |
|---|---|---|
| R01 | High priority | Require human escalation |
| R02 | Confirmed security incident | Require high priority |
| R03 | Confirmed security incident | Require human escalation |
| R04 | More than 100 affected users | Require high priority |

Confirmed security incidents and large outages receive immediate
high-priority human-review decisions before inference.

The policy module also supports deterministic correction of existing
predictions for these conditions.

### Department routing

| Category | Department |
|---|---|
| billing | billing_support |
| technical | technical_support |
| account | account_support |
| other | general_support |

Department routing is implemented deterministically.

## 7. Prompt versioning

The structured classifier introduces a new major prompt version
because the expected output contract changes from a category string
to a structured JSON object.

| Property | Value |
|---|---|
| Prompt version | v2.0.0 |
| Configuration version | 1.0.0 |
| Template hash prefix | 8f5f47c0165e |
| Rendered hash prefix | 7829d1e73a68 |
| Rendered characters | 2,509 |

Earlier prompt versions remain available for reproducibility.

## 8. Failure recovery

The classifier owns a shared budget of three inference attempts.

Internal Ollama client retries are disabled when used through
the classifier to prevent retry multiplication.

| Failure | Recovery strategy |
|---|---|
| Connection timeout | Bounded retry |
| HTTP 503 | Bounded retry |
| HTTP 404 | Human review |
| Read timeout | Human review |
| Invalid prediction | Corrective prompt and retry |
| Truncated generation | Increased token budget and retry |
| Exhausted attempts | Human review |
| Business violation | Deterministic correction |
| Confirmed urgent incident | Immediate human review |

Exponential backoff is applied between retry attempts.

## 9. Recovery experiment results

Four scenarios were executed against the local inference workflow.

| Scenario | Status | Attempts | Latency |
|---|---|---:|---:|
| Normal classification | accepted | 1 | 2.049 s |
| Confirmed major incident | human_review | 0 | 0.004 ms |
| Unavailable model | human_review | 1 | 3.782 ms |
| Truncated generation | recovered_by_retry | 3 | 8.316 s |

The truncation recovery experiment used the following token budgets.

| Attempt | Maximum tokens | Outcome |
|---|---:|---|
| 1 | 10 | Truncated |
| 2 | 20 | Truncated |
| 3 | 40 | Successful |

These observations demonstrate recovery behavior under selected
conditions. They are individual measurements rather than
statistically representative performance benchmarks.

## 10. Automated testing

The automated test suite covers validation, client behavior,
business policies and classifier integration.

| Component | Test cases |
|---|---:|
| Ollama client | 11 |
| Configuration loader | 27 |
| Prompt loader | 27 |
| Application schemas | 90 |
| Business policies | 239 |
| Structured generation client | 18 |
| Classifier integration | 32 |
| Total | 444 |

All 444 tests passed in 0.70 seconds during the recorded execution.

Integration tests use simulated HTTP responses while exercising
the actual application components.

The business policy suite includes 192 combinations of selected
category, priority, escalation and operational context values.

Test execution:

```bash
PYTHONPATH=projects/ticket_triage/src \
uv run --locked python -m pytest \
    projects/ticket_triage/tests -q
```

## 11. Architectural decisions

- Separate customer-provided information from trusted operational context.
- Restrict the model to classification recommendations.
- Keep operational enforcement deterministic.
- Preserve original and corrected model predictions.
- Maintain operational priority independently of prediction availability.
- Use bounded retries across transport and validation failures.
- Preserve earlier prompt versions.
- Validate generated responses independently of generation constraints.

## 12. Known limitations

- Human-review decisions do not yet dispatch tickets to a persistent queue.
- Deferred classification is not implemented.
- The classifier has no overall processing deadline.
- Truncation detection depends on exception message text.
- Structured production logging is not implemented.
- Customer-provided text may contain sensitive information.
- Configuration and schema category definitions require synchronization.
- Concurrent request handling has not been benchmarked.
- Line and branch coverage have not been measured.
- Generalization performance on unseen tickets remains unknown.

## 13. Next steps

Module 6 will introduce formal LLM evaluation, including labeled
development and holdout datasets, rule-based baselines, classification
metrics, error analysis and comparisons between raw model predictions
and final application decisions.