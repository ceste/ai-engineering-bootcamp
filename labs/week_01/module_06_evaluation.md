# Module 6 — Evaluating local LLM applications

**Decision — hold production release.** The hybrid classifier handled all 40 development tickets correctly. On 24 fresh synthetic tickets it matched Qwen alone at 21/24 successful outcomes. Adding rules prevented one missed escalation and introduced one unnecessary escalation. Only mean latency met the four release criteria.

## Choosing an evaluator

Labs 31–38 explored how to evaluate a pipeline, a generated explanation and a structured decision. Each task required a different measure.

- **Pipeline success.** In the 10,000-request simulation, improving SQL generation recovered 388 SQL predictions and 359 final answers. Another component still failed on the other 29 requests.
- **Business explanations.** A wrong number scored 0.9901 with layer-12 BERTScore, above a correct paraphrase at 0.6673. All 120 manual calculations matched the library within tolerance. A correct implementation can still measure the wrong property for a release decision.
- **Evidence checks.** The NLI model rejected both the correct and incorrect net-add figures. Computing acquisitions minus churn directly resolved the discrepancy.
- **LLM judges.** Both judges repeated their decisions consistently across three runs. Agreement with the five provisional decisions was 60% for Qwen 4B and 80% for Qwen 8B. Both penalized a supported but incomplete answer for faithfulness. Review dimension scores separately.
- **Ticket triage.** Structured labels allow direct checks of category, priority, escalation and routing. Keep the original prediction available for inspection after policy corrections.

## Benchmark design

The 40-case development pilot contained 24 routine tickets and 16 challenges. The 35 eligible classifications and five immediate reviews have separate denominators. The fresh set contained 12 routine and 12 challenge tickets, with 22 eligible classifications and two immediate reviews. Both datasets are synthetic and labels are provisional. The sample mix does not estimate live traffic.

Confirmed security flags and incidents affecting more than 100 users require immediate high-priority human review with zero inference attempts. For eligible tickets, the hybrid retains Qwen's category and priority and escalates if either Qwen or the rules request it. Both read the original description. The comparison reuses each Qwen response to isolate the effect of adding the rule vote.

Application success requires all expected operational fields to match. Escalation precision and recall use tickets expected to be classified. Latency covers eligible requests after warmup. The local benchmark measured sequential calls on an RTX 5060 Laptop GPU. It did not test concurrent load.

## Development results

| Configuration | Exact match on 35 | Application success on 40 |
|---|---:|---:|
| Qwen 4B v2.0.0 | 29 | 34 |
| Qwen 8B v2.0.0 | 30 | 35 |
| Rules | 32 | 37 |
| Qwen 4B v2.1.0 | 33 | 38 |
| Hybrid v2.1.0 | 35 | 40 |

The revised prompt fixed four development failures without introducing a regression. The rule vote then recovered C06 and C07. Both the rule design and the prompt benefited from inspecting the pilot.

## Fresh-set results

| Approach | Application success | Escalation precision | Recall | Extra escalations | Missed escalations | Mean latency |
|---|---:|---:|---:|---:|---:|---:|
| Rules | 15/24 | 77.8% | 58.3% | 2 | 5 | 0.208 ms |
| Qwen 4B v2.1.0 | 21/24 | 90.9% | 83.3% | 1 | 2 | 1,100.749 ms |
| Hybrid | 21/24 | 84.6% | 91.7% | 2 | 1 | 1,101.056 ms |

The hybrid passed 12/12 routine cases and 9/12 challenges. It escalated C34 correctly but introduced a false escalation on C32, where the customer explicitly denied being hacked. C31 also contained a negated risk phrase. C33 remained an unrecognized ambiguous failure.

| Hybrid release criterion | Target | Observed | Decision |
|---|---:|---:|---|
| Application success | ≥95% | 87.5% | Miss |
| Escalation recall | ≥95% | 11/12 | Miss |
| Escalation precision | ≥85% | 11/13 | Miss |
| Mean routed latency | ≤1.5 s | 1.101 s | Pass |

One missed escalation among 12 positive cases reduced recall by 8.3 percentage points. Preserve this run as a baseline. Before release, review negation and ambiguity handling, independently adjudicate labels, and evaluate on a larger unseen sample. Treat these 24 cases as regression examples once used for tuning.

## Reproduce from the repository root

Use the locked Python environment and a running local Ollama instance with qwen3:4b-instruct installed.

```bash
uv lock --check
export PYTHONPATH=projects/ticket_triage/src
uv run --locked python -m pytest projects/ticket_triage/tests -q
uv run --locked python projects/ticket_triage/evaluation/benchmark_comparison.py
```

The comparison refreshes the [benchmark results](../../projects/ticket_triage/evaluation/module_06_results.md) and saves timestamped diagnostics under outputs/evaluations/ticket_triage/. Review changes before committing a rerun. The recorded local suite passed 446 tests and four subtests.

Rendered prompt SHA-256 for the paired run is `2c75364e63f20edcb4b644c6158e151986c2799acc75179b01782920aae1d024`.
