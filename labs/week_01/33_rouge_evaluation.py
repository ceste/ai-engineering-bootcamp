"""Lab 33: Evaluate generated business answers using ROUGE."""

import re

from collections import Counter
from dataclasses import dataclass


# ============================================================
# Experiment configuration
# ============================================================


REFERENCE = "IM3 MAU increased by 10 percent in September."


@dataclass(frozen=True)
class EvaluationCase:
    case_id: str
    variation: str
    response: str
    expected_correct: bool


@dataclass(frozen=True)
class RougeScore:
    precision: float
    recall: float
    f1: float


CASES = [
    EvaluationCase(
        "A",
        "Identical",
        "IM3 MAU increased by 10 percent in September.",
        True,
    ),
    EvaluationCase(
        "B",
        "Word order",
        "In September IM3 MAU increased by 10 percent.",
        True,
    ),
    EvaluationCase(
        "C",
        "Paraphrasing",
        (
            "September recorded a ten percent growth "
            "in IM3 monthly active users."
        ),
        True,
    ),
    EvaluationCase(
        "D",
        "Wrong number",
        "IM3 MAU increased by 15 percent in September.",
        False,
    ),
    EvaluationCase(
        "E",
        "Wrong direction",
        "IM3 MAU decreased by 10 percent in September.",
        False,
    ),
    EvaluationCase(
        "F",
        "Wrong period",
        "IM3 MAU increased by 10 percent in August.",
        False,
    ),
    EvaluationCase(
        "G",
        "Wrong brand",
        "3ID MAU increased by 10 percent in September.",
        False,
    ),
    EvaluationCase(
        "H",
        "Unsupported cause",
        (
            "IM3 MAU increased by 10 percent in September "
            "because of successful marketing campaigns."
        ),
        False,
    ),
    EvaluationCase(
        "I",
        "Missing number",
        "IM3 MAU increased in September.",
        False,
    ),
    EvaluationCase(
        "J",
        "Unrelated",
        "The customer forgot their password.",
        False,
    ),
]


# ============================================================
# Text preprocessing
# ============================================================


def tokenize(text: str) -> list[str]:
    """Normalize text and extract tokens."""

    text = text.lower()

    return re.findall(
        r"\b\w+(?:\.\d+)?\b|%",
        text,
    )


def generate_ngrams(
    tokens: list[str],
    n: int,
) -> list[tuple[str, ...]]:
    """Generate consecutive groups of n tokens."""

    if n < 1:
        raise ValueError("n must be at least 1.")

    return [
        tuple(tokens[index:index + n])
        for index in range(len(tokens) - n + 1)
    ]


# ============================================================
# Shared scoring function
# ============================================================


def calculate_score(
    matches: int,
    candidate_count: int,
    reference_count: int,
) -> RougeScore:
    """Calculate precision, recall and F1."""

    precision = (
        matches / candidate_count
        if candidate_count
        else 0.0
    )

    recall = (
        matches / reference_count
        if reference_count
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    return RougeScore(
        precision=precision,
        recall=recall,
        f1=f1,
    )


# ============================================================
# ROUGE-N
# ============================================================


def rouge_n(
    reference: str,
    candidate: str,
    n: int,
) -> RougeScore:
    """Calculate ROUGE-N using clipped n-gram overlap."""

    reference_tokens = tokenize(reference)
    candidate_tokens = tokenize(candidate)

    reference_ngrams = generate_ngrams(
        reference_tokens,
        n,
    )

    candidate_ngrams = generate_ngrams(
        candidate_tokens,
        n,
    )

    reference_counts = Counter(reference_ngrams)
    candidate_counts = Counter(candidate_ngrams)

    overlap = reference_counts & candidate_counts

    matches = sum(overlap.values())

    return calculate_score(
        matches=matches,
        candidate_count=len(candidate_ngrams),
        reference_count=len(reference_ngrams),
    )


# ============================================================
# Longest Common Subsequence
# ============================================================


def lcs_matrix(
    reference: list[str],
    candidate: list[str],
) -> list[list[int]]:
    """Build a longest common subsequence matrix."""

    rows = len(reference) + 1
    columns = len(candidate) + 1

    matrix = [
        [0] * columns
        for _ in range(rows)
    ]

    for i in range(1, rows):

        for j in range(1, columns):

            if reference[i - 1] == candidate[j - 1]:

                matrix[i][j] = (
                    matrix[i - 1][j - 1] + 1
                )

            else:

                matrix[i][j] = max(
                    matrix[i - 1][j],
                    matrix[i][j - 1],
                )

    return matrix


def rouge_l(
    reference: str,
    candidate: str,
) -> RougeScore:
    """Calculate sentence-level ROUGE-L."""

    reference_tokens = tokenize(reference)
    candidate_tokens = tokenize(candidate)

    matrix = lcs_matrix(
        reference_tokens,
        candidate_tokens,
    )

    lcs_length = matrix[-1][-1]

    return calculate_score(
        matches=lcs_length,
        candidate_count=len(candidate_tokens),
        reference_count=len(reference_tokens),
    )


# ============================================================
# Demonstrate intermediate calculations
# ============================================================


def demonstrate_ngrams() -> None:

    print("\n=== 1. TOKENIZATION AND N-GRAMS ===")

    reference = REFERENCE
    candidate = CASES[3].response

    reference_tokens = tokenize(reference)
    candidate_tokens = tokenize(candidate)

    print("\nReference:", reference)
    print("Candidate:", candidate)

    print("\nReference tokens:")
    print(reference_tokens)

    print("\nCandidate tokens:")
    print(candidate_tokens)

    for n in [1, 2]:

        print(f"\n--- ROUGE-{n} ---")

        reference_ngrams = generate_ngrams(
            reference_tokens,
            n,
        )

        candidate_ngrams = generate_ngrams(
            candidate_tokens,
            n,
        )

        overlap = (
            Counter(reference_ngrams)
            & Counter(candidate_ngrams)
        )

        print("\nReference n-grams:")
        print(reference_ngrams)

        print("\nCandidate n-grams:")
        print(candidate_ngrams)

        print("\nMatching n-grams:")
        print(list(overlap.elements()))

        print("\nMatches:", sum(overlap.values()))
        print("Reference count:", len(reference_ngrams))
        print("Candidate count:", len(candidate_ngrams))

        score = rouge_n(reference, candidate, n)

        print(f"Precision: {score.precision:.2%}")
        print(f"Recall: {score.recall:.2%}")
        print(f"F1: {score.f1:.2%}")


def demonstrate_lcs() -> None:

    print("\n=== 2. LONGEST COMMON SUBSEQUENCE ===")

    reference = "IM3 MAU increased substantially"
    candidate = "IM3 MAU increased very substantially"

    reference_tokens = tokenize(reference)
    candidate_tokens = tokenize(candidate)

    matrix = lcs_matrix(
        reference_tokens,
        candidate_tokens,
    )

    print("\nReference:", reference)
    print("Candidate:", candidate)

    print("\nLCS matrix:\n")

    width = 15

    print(
        f"{'':<{width}}"
        + "".join(
            f"{token:>{width}}"
            for token in ["-", *candidate_tokens]
        )
    )

    for token, row in zip(
        ["-", *reference_tokens],
        matrix,
    ):

        print(
            f"{token:<{width}}"
            + "".join(
                f"{value:>{width}}"
                for value in row
            )
        )

    score = rouge_l(reference, candidate)

    print("\nLCS length:", matrix[-1][-1])

    print(f"Precision: {score.precision:.2%}")
    print(f"Recall: {score.recall:.2%}")
    print(f"F1: {score.f1:.2%}")


# ============================================================
# Evaluate the diagnostic dataset
# ============================================================


def evaluate_cases():

    print("\n=== 3. ROUGE COMPARISON ===")

    print("\nReference:", REFERENCE)

    results = []

    for case in CASES:

        results.append(
            {
                "case": case,
                "rouge_1": rouge_n(
                    REFERENCE,
                    case.response,
                    1,
                ),
                "rouge_2": rouge_n(
                    REFERENCE,
                    case.response,
                    2,
                ),
                "rouge_l": rouge_l(
                    REFERENCE,
                    case.response,
                ),
            }
        )

    print()

    print(
        f"{'ID':<6}"
        f"{'Variation':<23}"
        f"{'Correct':<11}"
        f"{'ROUGE-1':>12}"
        f"{'ROUGE-2':>12}"
        f"{'ROUGE-L':>12}"
    )

    print("-" * 76)

    for result in results:

        case = result["case"]

        print(
            f"{case.case_id:<6}"
            f"{case.variation:<23}"
            f"{str(case.expected_correct):<11}"
            f"{result['rouge_1'].f1:>12.2%}"
            f"{result['rouge_2'].f1:>12.2%}"
            f"{result['rouge_l'].f1:>12.2%}"
        )

    return results


# ============================================================
# Evaluate the evaluator
# ============================================================


def evaluate_thresholds(results) -> None:

    print("\n=== 4. THRESHOLD EVALUATION ===")

    thresholds = [0.30, 0.50, 0.70, 0.80, 0.90, 1.00]

    metrics = [
        "rouge_1",
        "rouge_2",
        "rouge_l",
    ]

    for metric in metrics:

        print(f"\n--- {metric.upper()} ---")

        print(
            f"{'Threshold':<14}"
            f"{'Agreement':<14}"
            f"{'False accept':<16}"
            f"{'False reject':<16}"
        )

        print("-" * 60)

        for threshold in thresholds:

            correct_decisions = 0
            false_accepts = 0
            false_rejects = 0

            for result in results:

                expected = result["case"].expected_correct

                accepted = (
                    result[metric].f1 >= threshold
                )

                if accepted == expected:
                    correct_decisions += 1

                elif accepted:
                    false_accepts += 1

                else:
                    false_rejects += 1

            agreement = (
                correct_decisions / len(results)
            )

            print(
                f"{threshold:<14.0%}"
                f"{agreement:<14.2%}"
                f"{false_accepts:<16}"
                f"{false_rejects:<16}"
            )


# ============================================================
# Inspect recall limitations
# ============================================================


def demonstrate_recall_limitation() -> None:

    print("\n=== 5. RECALL LIMITATION ===")

    candidate = CASES[7].response

    print("\nReference:", REFERENCE)
    print("Candidate:", candidate)

    score = rouge_n(
        REFERENCE,
        candidate,
        1,
    )

    print(f"\nPrecision: {score.precision:.2%}")
    print(f"Recall: {score.recall:.2%}")
    print(f"F1: {score.f1:.2%}")

    print("\nHuman assessment: Incorrect")
    print("Reason: Unsupported causal explanation.")


# ============================================================
# Basic verification
# ============================================================


def verify_implementation() -> None:

    print("\n=== 6. IMPLEMENTATION CHECKS ===")

    for n in [1, 2]:

        score = rouge_n(
            REFERENCE,
            REFERENCE,
            n,
        )

        assert score.f1 == 1.0

    assert rouge_l(
        REFERENCE,
        REFERENCE,
    ).f1 == 1.0

    assert rouge_n(
        "apple",
        "orange",
        1,
    ).f1 == 0.0

    assert rouge_n(
        "apple",
        "apple apple",
        1,
    ).precision == 0.5

    assert rouge_l(
        "a b c",
        "c b a",
    ).f1 == 1 / 3

    print("All implementation checks passed.")


# ============================================================
# Main
# ============================================================


def main() -> None:

    demonstrate_ngrams()

    demonstrate_lcs()

    results = evaluate_cases()

    evaluate_thresholds(results)

    demonstrate_recall_limitation()

    verify_implementation()


if __name__ == "__main__":
    main()