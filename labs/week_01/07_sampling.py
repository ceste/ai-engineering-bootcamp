import math
import random
from collections import Counter


def softmax(
    logits: list[float],
    temperature: float = 1.0,
) -> list[float]:
    """Convert logits into probabilities."""

    if not logits:
        raise ValueError("Logits cannot be empty.")

    if temperature <= 0:
        raise ValueError("Temperature must be positive.")

    max_logit = max(logits)

    scaled_logits = [
        (value - max_logit) / temperature
        for value in logits
    ]

    exponentials = [
        math.exp(value)
        for value in scaled_logits
    ]

    total = sum(exponentials)

    return [
        value / total
        for value in exponentials
    ]


def normalize(
    probabilities: list[float],
) -> list[float]:
    """Normalize probabilities to sum to one."""

    total = sum(probabilities)

    if total <= 0:
        raise ValueError("Probability sum must be positive.")

    return [
        probability / total
        for probability in probabilities
    ]


def apply_top_k(
    probabilities: list[float],
    top_k: int,
) -> list[float]:
    """Retain the k most probable candidates."""

    if top_k < 1:
        raise ValueError("Top-k must be at least one.")

    ranked_indices = sorted(
        range(len(probabilities)),
        key=lambda index: probabilities[index],
        reverse=True,
    )

    selected_indices = set(ranked_indices[:top_k])

    filtered = [
        probability if index in selected_indices else 0.0
        for index, probability in enumerate(probabilities)
    ]

    return normalize(filtered)


def apply_top_p(
    probabilities: list[float],
    top_p: float,
) -> list[float]:
    """Retain candidates until cumulative probability reaches top-p."""

    if not 0 < top_p <= 1:
        raise ValueError("Top-p must be in (0, 1].")

    ranked_indices = sorted(
        range(len(probabilities)),
        key=lambda index: probabilities[index],
        reverse=True,
    )

    filtered = [0.0] * len(probabilities)

    cumulative_probability = 0.0

    for index in ranked_indices:

        filtered[index] = probabilities[index]

        cumulative_probability += probabilities[index]

        if cumulative_probability >= top_p:
            break

    return normalize(filtered)


def sampling_distribution(
    logits: list[float],
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float = 1.0,
) -> list[float]:
    """Construct a simplified next-token sampling distribution."""

    if not logits:
        raise ValueError("Logits cannot be empty.")

    if temperature < 0:
        raise ValueError("Temperature cannot be negative.")

    if temperature == 0:

        best_index = logits.index(max(logits))

        probabilities = [0.0] * len(logits)

        probabilities[best_index] = 1.0

        return probabilities

    probabilities = softmax(logits, temperature)

    if top_k is not None:
        probabilities = apply_top_k(
            probabilities,
            top_k,
        )

    probabilities = apply_top_p(
        probabilities,
        top_p,
    )

    return probabilities


def main() -> None:
    """Compare token sampling configurations."""

    # tokens = ["fish", "meat", "rice", "bread", "water"]

    # logits = [4.0, 3.0, 2.0, 1.0, 0.0]

    tokens = [
        "billing",
        "technical",
        "account",
        "other",
    ]

    logits = [2.1, 2.0, 0.8, 0.2]

    experiments = [
        ("Greedy", 0.0, None, 1.0),
        ("Low temperature", 0.5, None, 1.0),
        ("Standard", 1.0, None, 1.0),
        ("High temperature", 2.0, None, 1.0),
        ("Top-k", 1.0, 3, 1.0),
        ("Top-p", 1.0, None, 0.8),
        ("Combined", 0.7, 3, 0.9),
    ]

    for name, temperature, top_k, top_p in experiments:

        probabilities = sampling_distribution(
            logits=logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )

        rng = random.Random(42)

        samples = rng.choices(
            tokens,
            weights=probabilities,
            k=10_000,
        )

        counts = Counter(samples)

        print(f"\n=== {name} ===")

        print(
            f"Temperature={temperature}, "
            f"Top-k={top_k}, "
            f"Top-p={top_p}"
        )

        print(
            f"{'Token':<12}"
            f"{'Expected':>12}"
            f"{'Observed':>12}"
        )

        for token, probability in zip(
            tokens,
            probabilities,
            strict=True,
        ):
            observed = counts[token] / len(samples)

            print(
                f"{token:<12}"
                f"{probability:>12.2%}"
                f"{observed:>12.2%}"
            )


if __name__ == "__main__":
    main()