# Module 6 evaluation

Qwen3 4B Instruct, prompt v2.1.0. Rendered prompt SHA-256 2c75364e63f20edcb4b644c6158e151986c2799acc75179b01782920aae1d024

Earlier development runs on the 40-case pilot achieved 34/40 for 4B v2.0, 35/40 for 8B v2.0, 38/40 for 4B v2.1 and 37/40 for rules.

The hybrid keeps Qwen category and priority. Either classifier can request escalation. Trusted deferrals and failure recovery remain intact. All methods use the same inputs.

Targets are application success ≥95%, escalation precision ≥85%, recall ≥95% and mean routed latency ≤1.5 seconds. Only the full fresh set determines the candidate decision. Other rows are diagnostic. Escalation counts cover expected routes, including fallback actions. Application success includes deferrals. Latency uses sequential local calls after warmup.

The 24 new synthetic cases are a one-time stress test with provisional labels. They do not establish production reliability, throughput or performance on actual traffic.

## Pilot

| Method | Slice | N | Success | Precision | Recall | FP | FN | Mean ms | Targets |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Rules | all | 40 | 92.5% | 100.0% | 88.9% | 0 | 1 | 0.469 | MISS |
| Rules | routine | 24 | 95.8% | 100.0% | 75.0% | 0 | 1 | 0.603 | MISS |
| Rules | challenge | 16 | 87.5% | 100.0% | 100.0% | 0 | 0 | 0.177 | MISS |
| Qwen | all | 40 | 95.0% | 100.0% | 77.8% | 0 | 2 | 1105.011 | MISS |
| Qwen | routine | 24 | 100.0% | 100.0% | 100.0% | 0 | 0 | 1103.507 | PASS |
| Qwen | challenge | 16 | 87.5% | 100.0% | 60.0% | 0 | 2 | 1108.293 | MISS |
| Hybrid | all | 40 | 100.0% | 100.0% | 100.0% | 0 | 0 | 1105.481 | PASS |
| Hybrid | routine | 24 | 100.0% | 100.0% | 100.0% | 0 | 0 | 1104.059 | PASS |
| Hybrid | challenge | 16 | 100.0% | 100.0% | 100.0% | 0 | 0 | 1108.585 | PASS |

Hybrid fixes versus Qwen — C06, C07

Hybrid regressions — none

Hybrid failures

None

## Fresh

| Method | Slice | N | Success | Precision | Recall | FP | FN | Mean ms | Targets |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Rules | all | 24 | 62.5% | 77.8% | 58.3% | 2 | 5 | 0.208 | MISS |
| Rules | routine | 12 | 66.7% | 100.0% | 71.4% | 0 | 2 | 0.200 | MISS |
| Rules | challenge | 12 | 58.3% | 50.0% | 40.0% | 2 | 3 | 0.219 | MISS |
| Qwen | all | 24 | 87.5% | 90.9% | 83.3% | 1 | 2 | 1100.749 | MISS |
| Qwen | routine | 12 | 100.0% | 100.0% | 100.0% | 0 | 0 | 1098.589 | PASS |
| Qwen | challenge | 12 | 75.0% | 75.0% | 60.0% | 1 | 2 | 1103.341 | MISS |
| Hybrid | all | 24 | 87.5% | 84.6% | 91.7% | 2 | 1 | 1101.056 | MISS |
| Hybrid | routine | 12 | 100.0% | 100.0% | 100.0% | 0 | 0 | 1098.877 | PASS |
| Hybrid | challenge | 12 | 75.0% | 66.7% | 80.0% | 2 | 1 | 1103.670 | MISS |

Hybrid fixes versus Qwen — C34

Hybrid regressions — C32

Hybrid failures

- C31 — operational_priority, requires_human_escalation, final_prediction
- C32 — requires_human_escalation, final_prediction
- C33 — requires_human_escalation, final_prediction

The hybrid missed the combined fresh-set criteria. Preserve this run before tuning. Any subsequent changes need another unseen set.
