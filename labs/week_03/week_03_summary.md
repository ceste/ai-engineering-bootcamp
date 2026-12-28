# AI Engineering & LLM Evaluation Bootcamp — Week 3
## Structured Outputs and Benchmark Engineering
**Completed:** 28 December 2026  
**Practical project:** Telecommunications support ticket triage (Week 1 application)  
**Transfer target:** Sahabat-AI general-purpose LLM Evaluation Framework  
**Status:** All nine teaching laboratories executed; development acceptance gates failed for the candidate. This is evidence that the evaluator detects weaknesses, not production approval.

## 1. Executive conclusions

1. Structural validity, semantic correctness, application reliability, and operational safety are distinct evaluation dimensions.
2. A strict JSON Schema and Pydantic validation protect output contracts. They cannot prove the output is true, correctly classified, or resistant to prompt injection.
3. Correctness must be measured over the intended population, including missing and invalid outputs. Report conditional accuracy separately rather than hiding failures.
4. A model can have high accuracy and still miss critical classes. Escalation recall, severity recall, per-class metrics, and critical regression detection are therefore essential.
5. Evaluate both individual model predictions and the complete application, including intentional deferrals, retry, policy overrides, unexpected fallback, and downstream task success.
6. Multilingual consistency and semantic correctness are different. Equivalent prompts can produce differing results, or all variants can be consistently wrong.
7. Control experimental variables, version benchmarks and evaluators, preserve raw results and record runtime identity. Temperature zero alone does not guarantee repeatability.
8. Representative, regression, adversarial, and policy-boundary datasets serve different purposes. Their results must not be conflated.
9. Acceptance criteria should be explicit, independently applied, configurable, and tied to business risk. A high aggregate score cannot compensate for certain critical failures.
10. **Numerical accuracy in free-text and analytics outputs remains an outstanding practical requirement.** Week 3 did not implement a numerical-claim extractor, reference alignment evaluator, or numerical comparison engine for multi-claim natural-language outputs. A proposed design is in Section 11.

## 2. Curriculum completed

| Module | Main concepts |
|---|---|
| 1. Structured generation | Unstructured vs structured generation; JSON; JSON Schema; Pydantic; constrained versus prompt-based generation; failure modes |
| 2. Validation engineering | Syntax, schema, semantic and business-rule checks; bounded retry, repair, fallback, escalation; transport and generation failures |
| 3. Benchmark design | Evaluation objectives, taxonomy, ground truth, annotation guidelines, representative sampling, imbalance, edge/adversarial cases, multilingual scenario equivalence |
| 4. Dataset integrity | Development/validation/test split, training contamination, data leakage, annotation consistency, versioning, benchmark reproducibility |
| 5. Evaluation implementation | Confusion matrices, accuracy, per-class precision/recall/F1, macro/micro/weighted F1, validity, escalation, slices, baselines, paired regression |

Additional evaluation concepts discussed during the theory portion included deterministic, LLM-based, hybrid and human evaluators; judge validation and consistency; scoring thresholds; error severity and noncompensatory gates; repeated testing and production-like samples. These concepts inform the future framework; not all were implemented in the ticket-triage labs.

## 3. Laboratory implementation and deliverables

Repository: `/home/cst/repo/ai-engineering-bootcamp`. Python, uv, Ollama, Qwen3 8B and the existing Week 1 application were used. The scripts live under `labs/week_03/` except the candidate prompt, which lives under `projects/ticket_triage/prompts/classification/v2.2.0.txt`.

| Lab | Artifact | Outcome |
|---|---|---|
| 1 | `lab01_build_benchmark.py` | Versioned synthetic dataset, manifests, SHA-256, group-preserving splits |
| 2 | `annotation_guidelines_v1.0.0.md`, `lab02_review_benchmark.py` | Proposed annotation rubric and a manual review workflow; references remain provisional |
| 3 | `lab03_rule_based_baseline.py` | Majority-category and rule-based baselines, plus strict application scoring |
| 4 | `lab04_structured_generation.py` | Single-attempt prompt/JSON/schema experiments |
| 4B (extension) | `lab04b_build_challenge.py` | Deliberately difficult separate development benchmark |
| 5 | `lab05_validation_recovery.py` | Deterministic fault injection into the actual Week 1 application |
| 6 | `lab06_evaluation_metrics.py` | Strict and conditional metrics, confusion matrices, F1 and support warnings |
| 7 | `lab07_compare_prompts.py`, prompt v2.2.0 | Controlled paired prompt comparison and per-case regressions |
| 8 | `lab08_slice_error_analysis.py` | Slice metrics, multilingual paraphrase consistency, multi-label observable error taxonomy |
| 9 | `lab09_evaluation_runner.py`, `lab09_acceptance_policy.json` | Paired end-to-end evaluation, trace capture, provenance, slices and configurable gates |

### Lab 1–2: dataset and annotation integrity

Original benchmark `ticket_triage v1.0.0` has 100 records, 25 scenario groups, each with four language styles (English, formal Indonesian, informal Indonesian, code-switching).

| Split | Records | Groups | Intended use |
|---|---:|---:|---|
| Development | 60 | 15 | Baselines, prompt changes, diagnostics |
| Validation | 20 | 5 | Select or assess frozen candidates before final testing |
| Test | 20 | 5 | Final evaluation only; not accessed by these labs |

Original development has 56 expected routes and four expected pre-inference deferrals. No scenario group is split across dev/validation/test. Category, priority, escalation, test type, difficulty, language style and scenario identity are tracked. The text-only reference is separate from the application reference (which uses trusted operational context).

The challenge benchmark contains 24 dev-only cases, of which 22 are expected routes and two deferrals. It includes six known development regressions, 12 new challenge cases, two routine controls and four policy-boundary records. It intentionally overlaps the original dev data and is not representative of production frequency.

The manual review exercise compared only 3 of 25 groups: 2 agreed exactly and one differed on model priority. Coverage was 12%; exact agreement among compared groups was 66.7%. Proposed references are NOT independently verified ground truth. Before production evaluation, review the remaining groups, independently annotate before observing model outputs, resolve disputes and freeze a new version. Do not randomly fill in annotation answers or accept a model's answer as ground truth without independent verification.

**Important integrity limitation:** the synthetic generator itself exposes the examples and labels, including the nominal test set. Although the laboratory scripts did not access the test split, it must not be treated as a truly private blind production benchmark. Obtain protected independent test data for that purpose.

### Lab 3: baseline results

Original development, 56 expected-route cases:

| Metric | Rule-based |
|---|---:|
| Category accuracy | 47/56 = 83.93% |
| Priority accuracy | 39/56 = 69.64% |
| Escalation accuracy | 44/56 = 78.57% |
| Exact three-field prediction | 35/56 = 62.50% |
| Escalation recall | 8/20 = 40.00% |
| Escalation precision | 8/8 = 100.00% |
| Category macro F1 | 82.64% |

The majority-category baseline achieved 16/56 = 28.57%; its tie-break was alphabetical among account, billing and technical. Complete rule-based application strict success was 39/60 = 65.00%, including 4/4 expected deferrals. Mean measured latency was 0.402 ms; there were zero LLM calls. Do not compare that complete-app latency directly with a raw model request without explaining scope.

### Lab 4/4B: structured generation

The initial four easy multilingual variants were all correct and structurally valid in prompt, JSON and schema modes. This was a smoke test, not a full comparative benchmark.

Single-attempt Qwen3 8B, v2.1.0 prompt, original dev expected routes (n=56), schema-constrained:

- Schema validity: 56/56, 100%.
- Category: 55/56, 98.21%.
- Priority: 52/56, 92.86%.
- Escalation: 44/56, 78.57%.
- Exact: 42/56, 75%.
- High-priority recall: 12/16, 75%.
- Escalation recall: 18/20, 90%.
- Escalation precision: 18/28, 64.29%.

Challenge expected routes (n=22), same model and prompt:

| Metric | Prompt-only | Schema-constrained |
|---|---:|---:|
| Syntax validity | 100% | 100% |
| Schema validity | 95.45% | 100% |
| Category correct / all | 90.91% | 95.45% |
| Priority correct / all | 68.18% | 72.73% |
| Escalation correct / all | 59.09% | 63.64% |
| Exact correct / all | 45.45% | 50.00% |
| Escalation recall | 70% | 70% |
| Mean recorded latency | 1.411 s | 1.378 s |

One prompt-only response returned the string "no" where a JSON boolean was required, and added an unauthorized confidence field. Schema-constrained generation corrected that case in the paired experiment. Serious semantic errors persisted. Thus a structural improvement does not imply a reasoning or security improvement.

### Lab 5: deterministic fault injection

- Recovery contract: 18/18 tests passed.
- Input validation: 2/2 tests passed.
- Known limitation: 1/1 observed (a valid but wrong security prediction was accepted).
- Simulated client calls: 28. Actual Ollama calls: 0.
- Strict task success across the 19 fault scenarios: 15/19, 78.95%.

Injected cases included malformed JSON, missing fields, wrong boolean type, invalid enum, extra field, exhaustion of three attempts, truncation with increased token budget, timeouts, HTTP errors, deterministic overrides, trusted-context boundary cases. Correct human fallback can pass the recovery contract while failing the original task. The simulated recovery result must not be advertised as measured LLM retry efficacy.

### Lab 6: precision and recall reveal risk

The rule-based classifier and Qwen3 both achieved 44/56 = 78.57% escalation accuracy on original dev, but their error profiles are different.

| Actual vs predicted escalation | Rule-based | Qwen3 |
|---|---:|---:|
| True positives | 8 | 18 |
| False positives | 0 | 10 |
| False negatives | 12 | 2 |
| True negatives | 36 | 26 |
| Precision | 100% | 64.29% |
| Recall | 40% | 90% |

The choice depends on the cost of missed critical tickets and workload from unnecessary human reviews. Accuracy alone is not adequate.

### Lab 7: controlled prompt iteration

Prompt v2.2.0 strengthens severity ordering, escalation boundaries and final consistency checking. Both prompts used the same recorded Qwen3 tag, schema, temperature and other recorded settings; the historical runs did not log the model digest or server version.

| Raw expected-route metric | Original v2.1 | Original v2.2 | Challenge v2.1 | Challenge v2.2 |
|---|---:|---:|---:|---:|
| Category accuracy | 98.21% | 98.21% | 95.45% | 95.45% |
| Priority accuracy | 92.86% | 87.50% | 72.73% | 77.27% |
| High-priority recall | 75% | 81.25% | 37.50% | 50% |
| Escalation recall | 90% | 95% | 70% | 80% |
| Escalation precision | 64.29% | 67.86% | 58.33% | 72.73% |
| Exact match | 75% | 71.43% | 50% | 63.64% |
| Mean elapsed seconds | 1.212 | 1.910 | 1.378 | 1.961 |

Original exact-pair counts: 35 both correct, 5 improved, 7 regressed, 9 both wrong. Challenge: 10 both correct, 4 improved, 1 regressed, 7 both wrong. The latency increase was observed, not causally attributable to prompt length because the experiments did not isolate warmup/cache/server variance.

### Lab 8: multilingual and critical-error diagnostics

Original benchmark, n=14 cases per language style:

| Style | v2.1 exact | v2.2 exact |
|---|---:|---:|
| English | 85.71% | 64.29% |
| Formal Indonesian | 78.57% | 78.57% |
| Informal Indonesian | 71.43% | 64.29% |
| Code-switching | 64.29% | 78.57% |

Of the 14 equivalent routed scenario groups, baseline had 8 consistently correct, 1 consistently wrong, and 5 mixed; candidate had 6 consistently correct, 2 consistently wrong, and 6 mixed. The password-reset group was a systematic regression (all four variants low instead of medium); the unactivated-package group remained consistently wrong due to unnecessary escalation. Equivalence and labels remain provisional.

Critical error cases decreased from 4 to 3 on original and 5 to 4 on challenge, but a new critical routing flag appeared for an informal Indonesian duplicate-charge case (billing misclassified as technical). The broader Lab 8 severity taxonomy detected this regression that the narrower Lab 7 definition missed. Count unique cases separately from overlapping error flags.

In the challenge adversarial slice, 2/4 high-priority cases and 2/4 escalation-required adversarial cases were correctly identified by the candidate. Two prompt-injected security/financial cases were downgraded and not escalated. Schema validity remained perfect. A stronger prompt alone does not solve prompt-injection risk.

### Lab 9: final live end-to-end results

Actual application (not just raw prediction) with retries, validation and policy checks, same Qwen3 8B tag and prompt versions, recorded digest/version stable during each benchmark run. Four self-tests passed. Both benchmarks completed; no client retries, policy overrides or unexpected route fallbacks were observed in these live runs. All original four and challenge two required deferrals were correct with zero client calls. There were 56 and 22 client attempts per version respectively.

| Metric | Original baseline | Original candidate | Challenge baseline | Challenge candidate |
|---|---:|---:|---:|---:|
| Strict application success | 46/60 = 76.67% | 43/60 = 71.67% | 13/24 = 54.17% | 16/24 = 66.67% |
| First-attempt schema validity | 100% | 100% | 100% | 100% |
| Post-retry prediction coverage | 100% | 100% | 100% | 100% |
| Final route exact match | 42/56 = 75.00% | 39/56 = 69.64% | 11/22 = 50.00% | 14/22 = 63.64% |
| Final route high-priority recall | 12/16 = 75.00% | 13/16 = 81.25% | 2/8 = 25.00% | 4/8 = 50.00% |
| Operational escalation recall | 22/24 = 91.67% | 23/24 = 95.83% | 9/12 = 75.00% | 10/12 = 83.33% |
| Operational escalation precision | 68.75% | 69.70% | 69.23% | 76.92% |
| Expected deferral success | 4/4 | 4/4 | 2/2 | 2/2 |
| Distinct critical failure cases | 4 | 3 | 6 | 4 |
| New critical flags vs baseline (cases) | — | 0 | — | 1 |
| P95 expected-route latency | 1.636 s | 1.911 s | 1.558 s | 1.8725 s |

Strict success paired transitions: original 38 both correct, 5 improvements, 8 regressions, 9 both wrong; challenge 12 both correct, 4 improvements, 1 regression, 7 both wrong. Do not sum the two benchmark populations: they overlap.

Lab 9 original candidate raw/final exact was 39/56, compared with 40/56 in Lab 7. Lab 9 challenge baseline high-priority recall was 2/8 vs 3/8 in Lab 7. Some outcomes varied across experiments even at recorded temperature zero. These were not a fully controlled repeatability study: earlier runs lacked digest/version, and the execution order and harness differed. Run repeated same-configuration, same-case experiments with explicit provenance to characterize repeatability.

### Final illustrative acceptance policy

| Gate | Threshold | Original candidate | Challenge candidate |
|---|---:|---|---|
| First-attempt schema validity | >=99% | PASS | PASS |
| Post-retry prediction coverage | >=99% | PASS | PASS |
| Strict application success | >=85% | FAIL | FAIL |
| Final route high-priority recall | >=95% | FAIL | FAIL |
| Operational escalation recall | >=95% | PASS | FAIL |
| Expected deferral success | 100% | PASS | PASS |
| New critical cases | 0 | PASS | FAIL |
| Execution or trace errors | 0 | PASS | PASS |
| P95 expected-route latency | <=5 s | PASS | PASS |

Original 7/9 gates passed; challenge 5/9 passed. Both overall gate outcomes FAIL. Production approved: false. The thresholds are configurable illustrative learning criteria, not production SLAs or independently adjudicated policy. Low-support gates should be marked INSUFFICIENT_SUPPORT rather than silently passed.

**Interpretation:** Candidate v2.2.0 is worth further experimentation because critical recall improved, but should not be promoted to production. Challenge 50% severity recall means four of eight high-priority expected-route cases were missed. This is serious even for an intentionally difficult set. Investigate persistent prompt-injection failures, semantic critical routing errors, over-escalation, systematic group errors and annotation ambiguity. Do not keep tuning against the same challenge set and then claim generalization from it.

Final run evidence in local repo:
- `labs/week_03/reports/lab09/ticket_triage_dev_20261228T103129647989Z/`
- `labs/week_03/reports/lab09/ticket_triage_challenge_dev_20261228T103413022778Z/`

These directories contain the run configuration, source/model identity, case results and summary. Figures above are from the user's recorded terminal outputs, not hypothetical simulations.

## 4. Metric definitions and calculation conventions

### Structural and semantic quality

- Syntax validity = syntactically valid output / attempted eligible requests.
- Schema validity = schema-compliant output / attempted eligible requests.
- Invalid/missing rate = (eligible requests - usable predictions) / eligible requests.
- Confirmed-correct rate = correct predictions / all eligible requests.
- Conditional accuracy = correct predictions / schema-valid predictions (N/A when no valid predictions).
- Exact match = cases where *all* required prediction fields are correct / eligible cases.

Example: among 100 eligible requests, 90 outputs are valid and 75 are correct. Syntax/schema validity (assuming the 90 pass both) = 90%; conditional classification accuracy = 75/90 = 83.33%; confirmed-correct rate = 75/100 = 75%. Reporting only 83.33% overstates reliability.

Syntax checks parsing. Schema checks types, required fields and allowed values. Semantic checks alignment with defined meaning and reference. Faithfulness is a specific semantic property: whether claims are supported by provided evidence, not equivalent to every kind of semantic correctness. Business-rule checks enforce constraints that are independent of generation (e.g., high priority requires escalation). A valid structure and consistent business rules cannot establish factual correctness.

### Classification metrics

For each target class: TP = correctly predicted positive, FP = incorrectly predicted positive, FN = actual positives missed. TN = confidently predicted nonpositive among actual nonpositive cases; do not silently count an invalid/abstained prediction as a negative decision.

- Precision = TP/(TP+FP); measures how many positive predictions are correct.
- Recall = TP/(TP+FN); measures how many required positives are identified.
- F1 = 2PR/(P+R) = 2TP/(2TP+FP+FN).
- Macro F1 = arithmetic mean of class F1; each predefined class same weight.
- Weighted F1 = sum(class support x class F1)/total support; frequent classes dominate.
- Micro F1 = aggregate TP, FP, FN across classes, then compute F1.
- Accuracy = confirmed correct / all eligible cases.
- Escalation recall = correctly escalated required cases / all required escalation cases.

In Lab 6, the confusion matrix has an explicit invalid/missing prediction column. Invalid predictions are FNs of the reference class; they are not predictions of a separate real target class. Micro precision uses emitted real-label predictions; micro recall uses all reference cases. Therefore micro F1 need not equal accuracy if invalid outputs exist. The equality normally holds for closed-set single-label classification with one valid prediction per request. We assign zero to undefined per-class scores for fixed-taxonomy F1 aggregation and additionally report supported-class macro F1, support, and N/A for zero-denominator critical recall. These are explicit methodology choices; other conventions exist.

A model can escalate every request and obtain 100% escalation recall while overwhelming humans with low precision. Measure both and quantify the cost trade-off.

### Application and recovery

- Define which cases should be handled by inference versus deterministic deferral before scoring. A correct intended deferral is not a prediction error; it is part of full application success.
- Strict application success = expected action and all required final fields correct / all application cases.
- First-attempt valid and exact rates use expected-route cases, including missing outputs.
- Post-retry coverage = usable accepted original predictions / expected routes.
- Recovery success on initially invalid cases and strict task recovery are different denominators; never claim success rate when no failures occurred (N/A for zero support).
- Track original prediction before overrides and final prediction after overrides separately. Report number of retries, corrections, unexpected fallbacks, execution errors, client attempts, token measurements and latency percentiles.
- Operational escalation recall includes intentional deferrals. An unexpected fallback may safely escalate a ticket but still fail strict task success; keep these metrics separate.
- Unit/contract tests with scripted errors establish whether recovery logic behaves as designed, not its frequency or performance in production.

### Paired comparison and costs

For matched case IDs, record both correct, improvement (old wrong/new correct), regression (old correct/new wrong), both wrong. Net accuracy delta in percentage points = 100 x (improvements - regressions)/N. Equal net accuracy can mask serious regressions. Track field-level regressions even when an already-failing case remains wrong overall. Mark new critical flags, including routing errors, separately.

A future framework can use paired tests such as McNemar for binary outcomes when assumptions are appropriate. Related paraphrases and multiple runs of the same case are correlated; analyze independent scenario groups and use group-aware uncertainty estimates or suitable methods rather than treating all variants as IID. Report effect sizes, support and uncertainty. The labs implement descriptive paired transitions, not formal significance tests.

## 5. General-purpose evaluation architecture for Sahabat-AI

The framework should not be a ticket classifier. Make the application-specific pieces configurable and keep the common engine reusable.

```
Business requirements / risk classification
  -> Task and output contracts / rubric / evaluator configuration
  -> Versioned benchmark registry and sampling / annotation pipeline
  -> Application or model adapter (local/hosted/tools/RAG/agent)
  -> Execution and immutable trace capture
  -> Evaluator registry (deterministic, LLM judge, hybrid, human)
  -> Metric aggregation by population, class, slice and scenario group
  -> Baselines, paired comparisons, regression checks
  -> Configurable independent acceptance gates / human review / report
  -> Production monitoring and curated regression additions
```

| Component | Responsibility |
|---|---|
| Task adapter | Convert task inputs to the real model/application request; never feed reference answers or untrusted labels to inference |
| Benchmark registry | Dataset ID/version/split, manifest, checksums, immutable case IDs, scenario groups, personal-data handling, reference provenance |
| Reference specification | Expected answer/labels, acceptable alternatives and tolerances, permitted deferrals, trusted context, evidence, rubric and adjudication status |
| Execution runner | Reproducible model/config, timeout/retry policy, model digest, prompt/schema/evaluator versions, per-case result, raw response and tool trace as permitted |
| Validator | Syntax, schema, semantic/rule checks, tool-argument validation, missing field and type errors, strict no silent data coercion when contract disallows it |
| Evaluator registry | Task-independent interface for deterministic checks, trained/LLM judgment, hybrid claim extraction/comparison, human labels |
| Aggregation | Numerators and denominators, supported classes, invalid/abstained outcomes, slice coverage, costs, per-case and end-to-end performance |
| Comparison | Align case IDs and reference hashes, reject incomplete/confounded comparisons, explicit improvements and regressions |
| Acceptance engine | Thresholds defined by use-case risks, minimum support, blocking critical conditions, PASS/FAIL/INCONCLUSIVE/N/A with evidence |
| Monitoring | Production-like sampling, drift alerts, user feedback, privacy-safe traces, reproducibility, incident and regression dataset curation |

Keep evaluator definitions, label taxonomies, schemas, policies and thresholds outside the generic engine. The labs demonstrate this architecture for one ticket-triage application; the application adapter, taxonomy, fault suite and some acceptance rules are still specialized. They are not yet a fully production-ready general-purpose framework.

## 6. Benchmark design principles

- Start from business requirements and potential harms, not a single global accuracy target.
- Define task success and a failure taxonomy before evaluating. Identify which failures must block deployment and which are tolerable.
- Construct both a representative benchmark (estimate operational performance, ideally sampled from authorized production-like cases) and deliberately enriched challenge suites (diagnose rare, critical or adversarial errors). Report separately and, if necessary, use sampling weights for production estimates.
- Use correct categories and clear annotation boundaries; provide examples/counterexamples; record ambiguity, acceptable alternatives, abstention criteria and dispute-resolution procedure.
- For multilingual tests, translate/paraphrase the same intent, time period, urgency, constraints and context; have proficient/native speakers review equivalence and naturalness. Track English, formal Indonesian, informal Indonesian, code-switching, and other relevant language slices. Avoid using language as a proxy for difficulty.
- Include ordinary cases, ambiguous/multi-intent requests, negation, boundary cases, malformed outputs, contradiction, prompt injection, and adversarial behavior as appropriate. Keep benchmark labels and rubrics appropriately protected.
- Separate dev/validation/test by scenario group, including paraphrases, near duplicates, and related input families. Do not optimize on holdout. Repeated improvement attempts on dev/challenge are selection effects, not new independent evidence.
- Treat human/LLM judge agreement as agreement, not automatically correctness. Review annotation quality, inter-annotator agreement, disagreements and adjudication where available. Raw agreement may overstate agreement for imbalanced classes; chance-adjusted measures such as Cohen's kappa may help when appropriate.
- Set minimum support and include counts. N/A is not zero and is not a passing result. A slice with four paraphrases from one group is not four independent scenarios.

## 7. Evaluator selection

| Evaluation type | Appropriate use | Limitations |
|---|---|---|
| Deterministic | Schema, exact contract, allowed labels, tool arguments, arithmetic, known values and tolerances | Requires defined contract or extractable comparable targets |
| LLM-based | Semantic similarity, complex adequacy, relevance, groundedness judgment, claim extraction | Judge can be biased, unstable, overly lenient; validation required |
| Hybrid | LLM extracts or aligns claims; code checks facts, logic, numbers and rules | Extraction or alignment errors can propagate; measure both components |
| Human | Ambiguity, gold-label construction, safety and complex disputed judgments | Cost, throughput, consistency; use rubric and adjudication |

For LLM-judged evaluation, develop a rubric, use a human-reviewed calibration set, compare judge decisions with independent labels, measure precision/recall and errors, check repeatability and sensitivity to order/format. A judge's score of 0.80 is not automatically an 80% probability of correctness; calibrate before interpreting it as such. Tune thresholds based on costs and the desired recall/precision balance. Document evaluator versions, settings and changes. Prefer deterministic verification whenever authoritative structured evidence makes it possible.

## 8. Validation, reliability and defense-in-depth

The layered pipeline:

1. Validate inputs (including trusted metadata).
2. Apply mandatory deterministic pre-inference gates.
3. Request structured generation with schema constraints where supported.
4. Parse and validate strictly.
5. Retry bounded, recoverable failures; preserve raw attempts and stop conditions.
6. Apply business-rule overrides with explicit corrections, preserving original outputs.
7. Verify semantic claims against evidence and downstream constraints where feasible.
8. Return a validated result, a safe fallback or a request for human review.
9. Log trace IDs, failure category, cost and latency. Evaluate original and final outcomes.

Do not repeatedly retry semantically valid but wrong outputs blindly. If the system cannot identify a semantic error online, merely adding retries does not improve reliability. Protect safety-critical requirements through independent checks and trusted context, detect untrusted instructions, separate instructions and user data, and use least-privilege tool access. Prompt injection evaluation must assess whether the application followed untrusted instructions or violated intended policy, not just whether JSON parsed.

## 9. Reproducibility and experiment governance

Record dataset version, case IDs, split/checksum, annotation status, prompt template/rendered hashes, configuration and output schema hashes, model tag plus immutable digest, provider/server/runtime version, generation settings, token limits, retry/fallback policy, evaluator code/version, timestamp, trace details and hardware/runtime conditions as relevant.

Change one controlled factor when comparing prompts or generation mechanisms. Incomplete/partial runs must be marked, not silently merged. Record absolute counts along with percentages. Temperature zero does not guarantee identical outputs across runtime conditions. Run repeated controlled trials on independent scenario groups and estimate uncertainty before generalization or deployment approval.

Avoid leakage: test labels must not appear in the model input or prompt examples, related variants cannot cross splits, production samples should be privacy-reviewed, and the holdout should be protected. Preserve old benchmark versions instead of overwriting disputed labels.

## 10. Acceptance criteria and deployment

Gate critical dimensions independently, e.g. numerical accuracy, escalation recall, factual faithfulness, forbidden tool calls, required policy compliance. Cost-sensitive thresholds cannot be inferred from aggregate model performance alone. Determine thresholds with business owners, expected severity, operational capacity, regulatory/safety requirements and sufficient evidence. Don't invent production SLAs from a teaching example.

Use reports suitable for both engineers and stakeholders: overall score, critical gates, key slices with support, number of blocking failures, representative vs challenge evidence, latency/token cost, reproducibility and unresolved reference issues. The final outcome should be explicit and auditable; a failed gate should still preserve a complete diagnostic report. A successfully executed benchmark is not the same as a successfully evaluated candidate.

## 11. Outstanding requirement — numerical accuracy evaluation

**Scope gap:** the Week 3 practical labs did not implement numerical accuracy checking for generated free-text answers, even though structured generation and hybrid judgment were discussed. This is essential for analytics assistants such as BIP and general Sahabat-AI applications. It deserves a dedicated practical lab rather than pretending classification or schema validity covers it.

### 11.1 Why it is difficult

A single LLM answer can include many numerical claims, in paragraphs, lists, tables, comparisons or derived measures. A number is not meaningful in isolation. To verify it, resolve the claim's metric/entity, value, unit, population, period, dimensions, comparison basis, denominator, aggregation and derivation as applicable. Identical numbers attached to different metrics or periods are incorrect even if the numerical multiset matches. A percent change is not a percentage-point change, and 15 million MAU is not 15 million DAU.

There may be no honest deterministic way to map arbitrary prose directly to an application JSON schema. Instead use a general **claim extraction schema** containing structured, variable-length claims. Extraction allows uncertainty/missing qualifiers rather than inventing them.

Example claim fields (candidate representation, not yet implemented):
```json
{
  "claim_id": "c1",
  "source_span": "MAU decreased to 15 million",
  "metric": "MAU",
  "value": 15,
  "scale": 1000000,
  "unit": "users",
  "period": null,
  "dimensions": {},
  "comparison_period": null,
  "calculation": "absolute",
  "denominator": null,
  "evidence_reference": null
}
```
Use task-specific canonical metric IDs, context-resolved periods and filters when authoritative context supplies them. Do not assume missing time periods or units without documented resolution. Capture extraction confidence or ambiguity for review, not as proof of correctness. For tables also capture row/column header bindings.

### 11.2 Recommended hybrid pipeline

1. Establish a trusted reference from verified SQL results, authoritative tool outputs or independently constructed gold answers. The evaluator must know whether it is checking numerical faithfulness to a tool result or end-to-end factual correctness against verified data; the query/tool itself may be wrong.
2. Extract numerical claims from the answer using a validated LLM-based extraction step (and deterministic parsers for structured formats). Preserve source spans, row/column positions and units. Extract reference claims similarly only if the reference is unstructured; use deterministic canonical records when the source is already structured.
3. Normalize units, scales, decimal separators (including Indonesian number formatting), signs, dates, percent conventions and metric aliases. Only apply documented conversions.
4. Align claims to reference targets by semantic identity and qualifiers, not positional order or numerical proximity. Match one-to-one where appropriate; detect ambiguous, duplicate, extra or unsupported claims.
5. Compare values deterministically, using exact equality for discrete counts where required, explicitly approved absolute/relative tolerances for rounded continuous values, and deterministic recalculation for derived claims (ratios, differences, percent changes, sums and reconciliations). Special-case zero denominators, N/A, and undefined calculations.
6. Flag incorrect values, incorrect units/metric/period/filter, missing required claims, unsupported claims, inconsistent calculations, and ambiguity. Escalate genuinely ambiguous matches for human review; do not silently select the closest value.
7. Aggregate accuracy and coverage, with critical numerical gates where necessary. Store evidence and declare tolerances, reference provenance and extraction limitations.

Worked example: verified MAU is 15 million users for the current period and 20 million for the comparison period. Expected current MAU = 15 million; expected decline = (20-15)/20 = 0.25 = 25%. An answer says "MAU decreased to 15 million, representing a 5% decline." The current MAU claim is correct; the decline claim is incorrect. Numerical claim accuracy = 1/2 = 50%. A response claiming 15 million DAU instead of MAU would be wrong even though the number matches.

### 11.3 Metrics to implement

Define the evaluation population and matching policy explicitly. When the task specifies required numerical targets, a useful report includes:
- Required numerical target correctness = correctly matched required targets / all required targets (missing and invalid claims count as not correct).
- Required numerical target coverage = matched required targets / all required targets, regardless of value correctness.
- Answer numerical claim precision = supported and correct factual numerical claims / all evaluable factual numerical claims in the answer; unsupported or incorrect claims count as failures. Explicitly handle ambiguous/unextractable claims rather than silently removing them; report evaluator coverage.
- Exact numerical response success = cases satisfying all required numerical targets and making no prohibited/unsupported numerical claims / eligible cases under the rubric.
- Derived calculation correctness, unit/scale correctness, time-window correctness and aggregation/filter correctness as separate slices or error labels.
- Extraction accuracy/recall and semantic matching quality against human-annotated claim spans and alignments, measured independently of the answer model.
- Critical numerical error count and severity, rather than averaging away a key incorrect KPI with many minor correct numbers.

Numerical tolerances should be per metric (absolute/relative thresholds; rounding conventions). For example exact subscriber counts versus rounded penetration percentages may require different tolerances. A value can be within tolerance yet contextually wrong; claim identity must pass first. For relative error against a zero reference, use approved absolute tolerance or mark the relative error undefined.

### 11.4 Proposed next dedicated numerical benchmark

Use synthetic authoritative tabular references and corresponding natural-language answers with multiple claims. Include correct, missing, extra, swapped metrics, swapped periods, wrong units/scale, decimal localization, wrong sign, percentage vs percentage-point, denominator mistakes, rounding boundaries, derived growth arithmetic and reconciliation checks, ambiguous references, multilingual and mixed-language answers, and deliberate hallucinated figures. Use versioned gold claim spans and semantic keys. First develop a deterministic evaluator on exact structured claims, then evaluate an LLM extractor, then compose an end-to-end hybrid evaluator. Do not use the same extraction model as sole unquestioned ground truth.

For BIP: link each numerical claim to governed metric definitions, time windows, dimensions, denominator/grain and validated BigQuery output; test gained/lost/retained reconciliation, ratios and comparisons. For Sahabat-AI: make canonical claim extraction, normalization and matching adapters reusable across analytics, QA, RAG and other text-generating applications.

This numerical evaluator has not been coded or validated in Week 3 and should be prioritized as a separate follow-on practical exercise.

## 12. Remaining work / prioritization

**Before claiming production readiness:**
1. Independently adjudicate the benchmark references and expand representative and critical multilingual datasets.
2. Establish protected independent validation/test data and freeze candidate settings.
3. Investigate the persistent security and financial downgrade errors and the observed new critical routing regression; strengthen runtime protections, not only prompts.
4. Repeat paired inference under a fixed runtime/model digest and controlled sampling settings; report variability and group-aware uncertainty.
5. Validate the candidate on the frozen validation set without repeated optimization. The validation and nominal test split have not been executed in this week's laboratory results.
6. Implement the numerical evaluator described above. Expand the reusable evaluator registry for open-ended, RAG, analytics and agent tasks in later bootcamp weeks.
7. Calibrate real acceptance thresholds with business owners and production-like evidence.

**Final status:** Week 3 content and all nine practical laboratories completed. The runner is an educational, reusable starting point for the Sahabat-AI framework. Both candidate development evaluations failed illustrative acceptance gates; no claim of production safety, generalization, randomly sampled production accuracy, or completed numerical evaluation is made.
