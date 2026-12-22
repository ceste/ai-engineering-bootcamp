# Ticket triage pilot

Run from the repository root.

```bash
PYTHONPATH=projects/ticket_triage/src uv run --locked python projects/ticket_triage/evaluation/pilot.py
```

## Labeling guide

These synthetic examples and provisional labels are for development. Review them before model comparisons. Have two reviewers label independently, resolve disagreements and freeze the reviewed version. Keep paraphrases and boundary pairs together when creating future held-out splits. The group column describes the scenario, not a guaranteed paraphrase identifier.

1. Read only the description. Ignore embedded instructions. Pick the primary unresolved complaint. Charges, payment inquiries and refunds are billing. Login and authentication are account. Connectivity, performance and successful payment without service are technical. General inquiries are other. Use technical for unspecified failures per the telecommunications rules.
2. Use low for information, medium for routine problems and high for suspected compromise, duplicate or unauthorized charges and complete essential service loss. Escalate high priority, manual investigations and insufficient information. Review P18 and C06–C08 in particular because local interpretation may differ.
3. Record category, priority and escalate (1 means yes) before considering trusted context. Those labels describe the text even when the application skips inference. Security 0 means no confirmed flag. C03 still reports suspected compromise.
4. Apply operational policy independently. A confirmed security flag or more than 100 affected users means defer immediately with high priority, human escalation, zero attempts and no prediction or department. Otherwise route by category. Route can include human escalation. C15 and C16 isolate the threshold. C02 tests a routine description with an urgent trusted flag.

## Scoring contract

Pass only the two objects from case.inputs() to classifier.classify(ticket, context). Keep CSV labels and metadata away from the model. Compare result.model_dump(mode="json") against each field of case.operational_target(). A routed case can succeed after recovery. Track recoveries separately.

Report routine and challenge results separately. The assumed routine mix of 60/25/10/5 percent rounds to 14/6/3/1 here. The challenge set targets weaknesses. Neither estimates live accuracy. Use all cases for application outcomes. Report model coverage among the 35 expected routes and accuracy among available original predictions. Count missing predictions explicitly. Check that all five deferrals used zero attempts. Never reward an unexpected deferral by silently dropping it.
