"""Evaluate natural language inference on business claims."""

import torch

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)


MODEL = "cross-encoder/nli-deberta-v3-small"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

LABELS = [
    "contradiction",
    "entailment",
    "neutral",
]


# ============================================================
# 1. Verified business information
# ============================================================

ACQUISITIONS = 1_200_000
CHURN = 800_000

NET_ADD = ACQUISITIONS - CHURN

PREMISE = (
    "In September, IM3 acquired 1.2 million new users "
    "and lost 800,000 users through churn. "
    "Net additions equal acquisitions minus churn."
)


# ============================================================
# 2. Evaluation dataset
# ============================================================

CASES = [
    (
        "A",
        "IM3 recorded positive net additions in September.",
        "entailment",
    ),
    (
        "B",
        "IM3 recorded 400,000 net additions in September.",
        "entailment",
    ),
    (
        "C",
        "IM3 recorded 500,000 net additions in September.",
        "contradiction",
    ),
    (
        "D",
        "IM3 acquisitions increased compared with August.",
        "neutral",
    ),
    (
        "E",
        "September churn was caused by competitor promotions.",
        "neutral",
    ),
    (
        "F",
        "IM3 acquired 1.2 million users in September.",
        "entailment",
    ),
    (
        "G",
        "IM3 acquired 1.5 million users in September.",
        "contradiction",
    ),
    (
        "H",
        "IM3 lost 800,000 users in September.",
        "entailment",
    ),
    (
        "I",
        "IM3 did not lose any users in September.",
        "contradiction",
    ),
    (
        "J",
        "3ID acquired 1.2 million users in September.",
        "neutral",
    ),
]


# ============================================================
# 3. Load model
# ============================================================

print("=== MODEL INFORMATION ===")

print("Model:", MODEL)
print("Device:", DEVICE)

tokenizer = AutoTokenizer.from_pretrained(MODEL)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL
).to(DEVICE)

model.eval()

print("Label mapping:", model.config.id2label)

assert model.config.num_labels == 3


# ============================================================
# 4. Prepare premise-hypothesis pairs
# ============================================================

premises = [PREMISE] * len(CASES)

hypotheses = [case[1] for case in CASES]

inputs = tokenizer(
    premises,
    hypotheses,
    padding=True,
    truncation=True,
    return_tensors="pt",
).to(DEVICE)


# ============================================================
# 5. Run inference
# ============================================================

with torch.inference_mode():

    outputs = model(**inputs)

    logits = outputs.logits

    probabilities = torch.softmax(logits, dim=1)

probabilities = probabilities.cpu()


# ============================================================
# 6. Evaluate predictions
# ============================================================

print("\n=== VERIFIED INFORMATION ===")

print(PREMISE)
print(f"Calculated net additions: {NET_ADD:,}")

print("\n=== NLI EVALUATION ===")

print(
    f"{'ID':<5}"
    f"{'Expected':<17}"
    f"{'Predicted':<17}"
    f"{'Contradict':>12}"
    f"{'Entail':>12}"
    f"{'Neutral':>12}"
    f"{'Result':>10}"
)

print("-" * 85)

correct = 0
failures = []

for case, probs in zip(CASES, probabilities):

    case_id, hypothesis, expected = case

    predicted_index = probs.argmax().item()

    predicted = LABELS[predicted_index]

    matched = predicted == expected

    correct += int(matched)

    print(
        f"{case_id:<5}"
        f"{expected:<17}"
        f"{predicted:<17}"
        f"{probs[0].item():>12.4f}"
        f"{probs[1].item():>12.4f}"
        f"{probs[2].item():>12.4f}"
        f"{'PASS' if matched else 'FAIL':>10}"
    )

    if not matched:

        failures.append(
            {
                "id": case_id,
                "hypothesis": hypothesis,
                "expected": expected,
                "predicted": predicted,
                "confidence": probs.max().item(),
            }
        )


# ============================================================
# 7. Failure analysis
# ============================================================

print("\n=== FAILED CASES ===")

for failure in failures:

    print(f"\nCase: {failure['id']}")
    print("Claim:", failure["hypothesis"])
    print("Expected:", failure["expected"])
    print("Predicted:", failure["predicted"])
    print(f"Confidence: {failure['confidence']:.2%}")


# ============================================================
# 8. Deterministic numerical validation
# ============================================================

print("\n=== DETERMINISTIC VALIDATION ===")

for claimed_value in [400_000, 500_000]:

    valid = claimed_value == NET_ADD

    print(
        f"Claim: {claimed_value:,} | "
        f"Verified: {NET_ADD:,} | "
        f"Correct: {valid}"
    )


# ============================================================
# 9. Summary
# ============================================================

print("\n=== FINAL SUMMARY ===")

print("Total cases:", len(CASES))
print("Correct:", correct)
print("Incorrect:", len(failures))
print(f"Accuracy: {correct / len(CASES):.2%}")