# Week 4 — API Engineering & Statistical Model Comparison

## Status

COMPLETED

## Objectives

- Build an API for an LLM-powered application.
- Evaluate interchangeable classification backends.
- Implement resilience and observability.
- Conduct statistically informed model comparisons.
- Establish development acceptance criteria.

## Engineering Deliverables

- FastAPI endpoints and strict request validation.
- Rule-based, LLM and hybrid classification backends.
- Classifier factory and configurable engine selection.
- Runtime backend metadata.
- Black-box HTTP evaluation runner.
- Fault injection and recovery testing.
- Structured logging using trace IDs.
- Request-level and inference attempt-level tracing.
- ContextVar-based request context propagation.
- Automated regression and quality-gate testing.

## Full Development Benchmark

60 tickets across 15 scenario groups.

| Metric | Rule | LLM | Hybrid |
|---|---:|---:|---:|
| Application accuracy | 65.00% | 91.67% | 91.67% |
| Prediction exact match | 62.50% | 91.07% | 91.07% |
| Critical escalation misses | 12 | 4 | 3 |
| Expected deferrals | 4/4 | 4/4 | 4/4 |
| Mean routing latency | 0.003s | 1.099s | 1.130s |

LLM configuration: Qwen3 4B Instruct, prompt v2.2.0.

## Statistical Comparison

Rule-based versus LLM:

- Improvements: 17
- Regressions: 1
- Accuracy improvement: +26.67 percentage points
- Exact McNemar p-value: 0.000145
- Group-level sign-flip p-value: 0.015625
- 95% cluster bootstrap interval: +10 to +45 pp

LLM versus hybrid:

- Identical application-level pass/fail outcomes.
- Hybrid reduced missed escalations from four to three.
- Identical aggregate accuracy does not establish equivalence.

## Evaluation Framework Lessons

- Model correctness differs from application correctness.
- Schema validity does not guarantee semantic correctness.
- Critical failure detection must complement aggregate metrics.
- Escalation recall and precision should be evaluated separately.
- Paired comparisons identify improvements and regressions.
- Related benchmark cases require group-aware statistical tests.
- Fault injection measures application resilience.
- Trace IDs connect evaluation findings with application logs.
- Backend metadata supports reproducible comparisons.
- Statistical improvement does not establish deployment readiness.
- Quality gates should reflect documented business requirements.

## Development Quality Gates

All three engines failed the illustrative zero-critical-miss
requirement. The LLM and hybrid engines passed the 90% application
accuracy requirement.

These are development evaluation findings, not production approval
decisions.

## Final Verification

- 464 tests passed.
- 4 subtests passed.
- Final API smoke evaluation: 15/15 passed.
- No regression detected by the executed automated test suite.

## Limitations

- Provisional, purposefully constructed development benchmark.
- Separate LLM and hybrid inference calls.
- No independent production-representative validation.
- Backend metadata is self-reported.
- No actual Ollama outage test.
- Persistent audit storage and production hardening remain future work.

## Next Phase

Week 5 — Embeddings, Vector Search and Retrieval Engineering.

Portfolio Project 2: Public Handbook Assistant.
