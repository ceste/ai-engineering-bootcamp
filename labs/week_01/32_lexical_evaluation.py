"""Evaluate generated text using lexical similarity metrics."""

import re

from collections import Counter


REFERENCE = (
    "IM3 MAU increased by 10% in September."
)


RESPONSES = [
    {
        "id": "A",
        "text": "IM3 MAU increased by 10% in September.",
        "correct": True,
    },
    {
        "id": "B",
        "text": "im3 mau increased by 10% in september",
        "correct": True,
    },
    {
        "id": "C",
        "text": (
            "September saw a ten percent increase "
            "in IM3 monthly active users."
        ),
        "correct": True,
    },
    {
        "id": "D",
        "text": "IM3 MAU decreased by 10% in September.",
        "correct": False,
    },
    {
        "id": "E",
        "text": "IM3 MAU increased by 15% in September.",
        "correct": False,
    },
]


def normalize(text: str) -> str:
    """Normalize capitalization, punctuation and whitespace."""

    text = text.lower()

    text = re.sub(
        r"[!?;,]|[.](?!\d)",
        " ",
        text,
    )

    return " ".join(text.split())


def tokenize(text: str) -> list[str]:
    """Split normalized text into word-level tokens."""

    return normalize(text).split()


def exact_match(
    reference: str,
    prediction: str,
) -> int:
    """Compare original strings."""

    return int(reference == prediction)


def normalized_exact_match(
    reference: str,
    prediction: str,
) -> int:
    """Compare normalized strings."""

    return int(
        normalize(reference) == normalize(prediction)
    )


def token_metrics(
    reference: str,
    prediction: str,
) -> dict[str, float]:
    """Calculate token-level precision, recall and F1."""

    reference_tokens = tokenize(reference)

    prediction_tokens = tokenize(prediction)

    reference_counts = Counter(reference_tokens)

    prediction_counts = Counter(prediction_tokens)

    common_tokens = (
        reference_counts & prediction_counts
    )

    matches = sum(common_tokens.values())

    precision = (
        matches / len(prediction_tokens)
        if prediction_tokens
        else 0.0
    )

    recall = (
        matches / len(reference_tokens)
        if reference_tokens
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def inspect_response(
    reference: str,
    prediction: str,
) -> None:
    """Display intermediate token transformations."""

    reference_tokens = tokenize(reference)

    prediction_tokens = tokenize(prediction)

    reference_counts = Counter(reference_tokens)

    prediction_counts = Counter(prediction_tokens)

    common = reference_counts & prediction_counts

    missing = reference_counts - prediction_counts

    additional = prediction_counts - reference_counts

    print("\nReference tokens:")

    print(reference_tokens)

    print("\nPrediction tokens:")

    print(prediction_tokens)

    print("\nMatching tokens:")

    print(list(common.elements()))

    print("\nMissing tokens:")

    print(list(missing.elements()))

    print("\nAdditional tokens:")

    print(list(additional.elements()))

    print("\nReference length:", len(reference_tokens))

    print("Prediction length:", len(prediction_tokens))

    print("Matches:", sum(common.values()))


def main() -> None:

    print("=== REFERENCE ANSWER ===")

    print(REFERENCE)

    results = []

    for response in RESPONSES:

        prediction = response["text"]

        print("\n" + "=" * 70)

        print("Response:", response["id"])

        print("Generated answer:", prediction)

        print("Human judgment:", response["correct"])

        inspect_response(
            REFERENCE,
            prediction,
        )

        em = exact_match(
            REFERENCE,
            prediction,
        )

        normalized_em = normalized_exact_match(
            REFERENCE,
            prediction,
        )

        metrics = token_metrics(
            REFERENCE,
            prediction,
        )

        print("\nExact match:", em)

        print("Normalized exact match:", normalized_em)

        print(f"Precision: {metrics['precision']:.2%}")

        print(f"Recall: {metrics['recall']:.2%}")

        print(f"F1: {metrics['f1']:.2%}")

        results.append(
            {
                "id": response["id"],
                "correct": response["correct"],
                "em": em,
                "normalized_em": normalized_em,
                **metrics,
            }
        )

    print("\n" + "=" * 80)

    print("EVALUATION SUMMARY")

    print("=" * 80)

    print(
        f"{'ID':<6}"
        f"{'Human':<10}"
        f"{'EM':<8}"
        f"{'Norm EM':<12}"
        f"{'Precision':<14}"
        f"{'Recall':<14}"
        f"{'F1':<12}"
    )

    print("-" * 80)

    for result in results:

        print(
            f"{result['id']:<6}"
            f"{str(result['correct']):<10}"
            f"{result['em']:<8}"
            f"{result['normalized_em']:<12}"
            f"{result['precision']:<14.2%}"
            f"{result['recall']:<14.2%}"
            f"{result['f1']:<12.2%}"
        )

    print("\n=== THRESHOLD EXPERIMENT ===")

    for threshold in [0.30, 0.50, 0.80, 0.90, 1.00]:

        agreement = 0
        false_acceptance = 0
        false_rejection = 0

        for result in results:

            accepted = result["f1"] >= threshold

            if accepted == result["correct"]:

                agreement += 1

            elif accepted:

                false_acceptance += 1

            else:

                false_rejection += 1

        print(
            f"Threshold={threshold:.0%} | "
            f"Agreement={agreement / len(results):.0%} | "
            f"False acceptance={false_acceptance} | "
            f"False rejection={false_rejection}"
        )


if __name__ == "__main__":

    main()