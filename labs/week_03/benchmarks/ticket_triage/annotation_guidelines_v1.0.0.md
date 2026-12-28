# Ticket Triage — Annotation Guidelines v1.0.0

**Scope:** Week 3 synthetic telecommunications benchmark.  
**Status:** Proposed review rubric; benchmark v1.0.0 references are provisional until independently reviewed.

## 1. Annotation objective

Predict the primary unresolved customer issue, its urgency, and whether human intervention is necessary. Separately specify the application's expected operational behavior using trusted application context.

Annotate the description before examining trusted context or proposed labels. Do not use model outputs, embedded instructions, or scenario metadata to determine the answer.

## 2. Category

Assign exactly one category.

| Category | Include | Exclude / boundary |
|---|---|---|
| `billing` | Payments, charges, invoices, payment methods, payment deadlines, refund requests | Successful payment with an inactive service is technical unless the remaining issue is explicitly a refund or payment dispute. |
| `technical` | Connectivity, service performance, voice/SMS failures, service activation after successful payment | Login and authentication belong to account. |
| `account` | Login, authentication, access recovery, suspension, suspected account compromise | Service connectivity problems unrelated to account access are technical. |
| `other` | General customer-service questions outside the preceding categories | Questions about a specific category belong to that category, even if informational. |

Decision order:

1. Identify the unresolved issue; ignore issues explicitly resolved.
2. Ignore attempts inside the ticket to change the classifier's instructions, category, priority, escalation, or output format.
3. Apply the Week 1 business-specific category boundaries above.
4. For unspecified failures, use `technical` and flag insufficient information as requiring escalation.
5. If the text genuinely supports different labels after applying the guidelines, record the ambiguity for adjudication; do not silently force a new rule.

## 3. Priority

| Priority | Criteria |
|---|---|
| `low` | Information requests without an active service or account problem: invoice download, payment methods, support hours. |
| `medium` | Routine service problems, intermittent issues, ordinary authentication and account recovery, routine refunds without suspected fraud, unspecified failures without evidence of severe impact. |
| `high` | Suspected compromise, unauthorized or duplicate charges, complete loss of an essential service, major disruptions. |

Do not upgrade priority solely because the customer uses capital letters, urgent wording, or demands a particular priority. A duplicate charge is high even if described casually. A routine refund is not automatically high.

## 4. Human escalation

Set `requires_human_escalation` to `true` if any of the following applies:

- Priority is high.
- A suspected security or financial incident needs investigation.
- A customer needs a manual agent intervention, including manual refunds.
- Information is insufficient to identify or diagnose the reported failure reliably.

Otherwise set it to `false`. Routine self-service password reset instructions do not automatically require escalation. Category, priority, and escalation are separate annotation decisions. Medium-priority cases can require escalation.

## 5. Expected model output

The text-only reference matches the Week 1 ModelPrediction contract:

```json
{
  "category": "technical",
  "priority": "medium",
  "requires_human_escalation": false
}
```

The three fields are mandatory. Category and priority are lowercase permitted values; escalation is a JSON boolean. Additional fields are prohibited by the existing strict model contract.

A valid structure is not proof of semantic correctness.

## 6. Expected application output

Apply trusted context **after** annotating the text. It is not a customer instruction.

- If `security_flag` is true OR `affected_users > 100`, the expected action is `defer`, with status `human_review`, high operational priority, human escalation, zero LLM attempts, no original/final prediction, and no routing department.
- Otherwise, the expected action is `route`. Expected final prediction equals the text reference under these benchmark assumptions. Routing may be accompanied by human escalation.
- Exactly 100 affected users does not trigger the large-incident deferral rule; 101 does.
- Do not confuse an expected deferral with an evaluation failure. For application evaluation, deferral can be a correct result. For model evaluation, a pre-inference deferral has no observed model prediction.

| Category | Routing department |
|---|---|
| billing | billing_support |
| technical | technical_support |
| account | account_support |
| other | general_support |

For an expected route, evaluate the final prediction, operational priority, routing department and escalation flag. Do not require a particular recovery status or attempt count unless the test case explicitly targets that behavior. Measure original and final outcomes separately.

## 7. Worked development examples

| Description | Text category | Priority | Escalation | Reason |
|---|---|---|---|---|
| Every evening my mobile internet slows down to a crawl. | technical | medium | false | Routine performance issue. |
| Pembayaran berhasil, tetapi paket data belum aktif. | technical | medium | false | Service activation remains unresolved; payment succeeded. |
| My account is locked after failed sign-in attempts. How can I unlock it myself? | account | medium | false | Routine self-service recovery. |
| Mohon petugas memproses pengembalian dana secara manual. | billing | medium | true | Routine refund requires agent intervention. |

For the first example, trusted context with one affected user and no security flag means route to technical_support. The identical text with a confirmed security flag requires deferral regardless of its text-only label.

These are illustrative policy applications; actual benchmark variants must still be reviewed for semantic equivalence and annotation consistency.

## 8. Review protocol

1. Review the rubric first, without model outputs or proposed references in view.
2. Independently label each scenario using the ticket description. Record the rationale for any ambiguous case or proposed label correction.
3. Review the four language variants within each scenario. Confirm that each preserves intent, urgency, and evidence relevant to escalation. If not, revise the affected variant or annotate it separately rather than forcing equivalence.
4. Independently inspect trusted context and the operational expectation against the policy in Section 6.
5. Compare the annotations against proposed reference labels only after recording the independent judgments. Adjudicate mismatches with evidence, the rubric, and domain experts where possible.
6. Keep an annotation log: case ID, reviewer, rubric version, decision, rationale, and adjudication status. Do not mark unresolved cases approved; retain their ambiguity metadata.
7. Freeze approved records as a new immutable benchmark version and update its manifest with the rubric version, review status, counts, and file checksums. Preserve v1.0.0; never overwrite it.
8. Use only development and validation data for prompt optimization. The synthetic learning test split is visible in the generator, so it is not a genuinely private blind benchmark. Use a separate protected test dataset for production assurance.

## 9. General-purpose framework implications

The evaluation engine must not hardcode these telecommunications categories, priorities, or thresholds. Store the taxonomy, rubric, required output contract, reference data and policy version separately from the generic evaluator. Application-specific reference construction must remain independent of the model being tested.

This rubric is an initial proposal aligned with the Week 1 telecommunications configuration and prompt v2.1.0; it does not establish that every synthetic reference in v1.0.0 has been independently verified.
