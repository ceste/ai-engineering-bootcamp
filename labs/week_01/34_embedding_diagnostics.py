"""Lab 34: Diagnose embedding quality and preprocessing sensitivity."""

import json
import time

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import requests


# ============================================================
# 1. Configuration
# ============================================================


MODEL = "nomic-embed-text"

BASE_URL = "http://localhost:11434"

EXPECTED_DIMENSIONS = 768

TIMEOUT = 120

OUTPUT_DIRECTORY = (
    Path(__file__).resolve().parents[2]
    / "outputs"
    / "evaluations"
)


# ============================================================
# 2. Diagnostic datasets
# ============================================================


WORDS = [
    "revenue",
    "profit",
    "churn",
    "temperature",
    "pizza",
]


BUSINESS_METRICS = [
    "MAU",
    "DAU",
    "ARPU",
    "EBITDA",
    "SMS",
]


SEMANTIC_CASES = {
    "reference": "Revenue increased significantly.",
    "wrong_metric": "Profit increased significantly.",
    "churn": "Churn increased significantly.",
    "temperature": "Temperature increased significantly.",
    "pizza": "Pizza increased significantly.",
    "opposite": "Revenue decreased significantly.",
    "negation": "Revenue did not increase significantly.",
    "synonym": "Revenue grew substantially.",
}


STRATEGIES = {
    "raw": {
        "lowercase": False,
        "prefix": "",
    },
    "lowercase": {
        "lowercase": True,
        "prefix": "",
    },
    "prefix": {
        "lowercase": False,
        "prefix": "clustering: ",
    },
    "prefix_lowercase": {
        "lowercase": True,
        "prefix": "clustering: ",
    },
}


# ============================================================
# 3. Embedding functions
# ============================================================


def embed(texts: list[str]) -> np.ndarray:
    """Generate embeddings using local Ollama."""

    response = requests.post(
        f"{BASE_URL}/api/embed",
        json={
            "model": MODEL,
            "input": texts,
            "truncate": False,
        },
        timeout=TIMEOUT,
    )

    response.raise_for_status()

    vectors = np.asarray(
        response.json()["embeddings"],
        dtype=np.float64,
    )

    if vectors.ndim != 2 or len(vectors) != len(texts):
        raise ValueError("Unexpected embedding matrix shape.")

    if not np.isfinite(vectors).all():
        raise ValueError("Embedding contains non-finite values.")

    if np.any(np.linalg.norm(vectors, axis=1) == 0):
        raise ValueError("Embedding contains a zero vector.")

    return vectors


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Normalize each embedding to unit length."""

    norms = np.linalg.norm(
        vectors,
        axis=1,
        keepdims=True,
    )

    return vectors / norms


def similarity_scores(vectors: np.ndarray) -> np.ndarray:
    """Compare every vector against the first vector."""

    normalized = normalize(vectors)

    return normalized @ normalized[0]


def count_unique(vectors: np.ndarray) -> int:
    """Count exactly distinct embedding vectors."""

    return int(
        np.unique(vectors, axis=0).shape[0]
    )


# ============================================================
# 4. Preprocessing
# ============================================================


def preprocess(
    text: str,
    *,
    lowercase: bool,
    prefix: str,
) -> str:
    """Prepare text for embedding generation."""

    text = text.strip()

    if lowercase:
        text = text.lower()

    return prefix + text


# ============================================================
# 5. Embedding properties
# ============================================================


def evaluate_properties() -> dict:

    print("\n=== 1. EMBEDDING PROPERTIES ===")

    text = "IM3 MAU increased by 10 percent in September."

    first = embed([text])[0]
    second = embed([text])[0]

    magnitude = float(np.linalg.norm(first))

    results = {
        "dimensions": len(first),
        "expected_dimensions": EXPECTED_DIMENSIONS,
        "dimensions_valid": len(first) == EXPECTED_DIMENSIONS,
        "magnitude": magnitude,
        "normalized": bool(np.isclose(magnitude, 1.0)),
        "exactly_reproducible": bool(
            np.array_equal(first, second)
        ),
        "numerically_reproducible": bool(
            np.allclose(
                first,
                second,
                atol=1e-6,
                rtol=1e-5,
            )
        ),
        "maximum_difference": float(
            np.max(np.abs(first - second))
        ),
    }

    for key, value in results.items():
        print(f"{key:<30} {value}")

    return results


# ============================================================
# 6. Capitalization and position diagnostics
# ============================================================


def evaluate_capitalization() -> dict:

    print("\n=== 2. CAPITALIZATION DIAGNOSTICS ===")

    experiments = {
        "first_title": [
            f"{word.capitalize()} increased significantly."
            for word in WORDS
        ],

        "first_lowercase": [
            f"{word} increased significantly."
            for word in WORDS
        ],

        "second_title": [
            f"The {word.capitalize()} increased significantly."
            for word in WORDS
        ],

        "second_lowercase": [
            f"The {word} increased significantly."
            for word in WORDS
        ],

        "first_uppercase": [
            f"{word.upper()} increased significantly."
            for word in WORDS
        ],

        "second_uppercase": [
            f"The {word.upper()} increased significantly."
            for word in WORDS
        ],

        "business_uppercase": [
            f"{metric} increased significantly."
            for metric in BUSINESS_METRICS
        ],

        "business_lowercase": [
            f"{metric.lower()} increased significantly."
            for metric in BUSINESS_METRICS
        ],
    }

    results = {}

    print(
        f"\n{'Experiment':<25}"
        f"{'Total':>10}"
        f"{'Unique':>10}"
        f"{'Duplicates':>13}"
        f"{'Status':>12}"
    )

    print("-" * 70)

    for name, texts in experiments.items():

        vectors = embed(texts)

        total = len(texts)
        unique = count_unique(vectors)
        duplicates = total - unique

        passed = duplicates == 0

        results[name] = {
            "texts": texts,
            "total": total,
            "unique": unique,
            "duplicates": duplicates,
            "passed": passed,
            "similarities": similarity_scores(
                vectors
            ).tolist(),
        }

        status = "PASS" if passed else "FAIL"

        print(
            f"{name:<25}"
            f"{total:>10}"
            f"{unique:>10}"
            f"{duplicates:>13}"
            f"{status:>12}"
        )

    return results


# ============================================================
# 7. Semantic discrimination
# ============================================================


def calculate_margins(scores: dict) -> dict:

    synonym = scores["synonym"]

    return {
        "wrong_metric": synonym - scores["wrong_metric"],
        "opposite": synonym - scores["opposite"],
        "negation": synonym - scores["negation"],
    }


def evaluate_strategies() -> dict:

    print("\n=== 3. PREPROCESSING STRATEGIES ===")

    results = {}

    for name, strategy in STRATEGIES.items():

        texts = [
            preprocess(text, **strategy)
            for text in SEMANTIC_CASES.values()
        ]

        vectors = embed(texts)

        similarities = similarity_scores(vectors)

        scores = {
            key: float(score)
            for key, score in zip(
                SEMANTIC_CASES,
                similarities,
            )
        }

        margins = calculate_margins(scores)

        unique = count_unique(vectors)

        checks = {
            "unique_vectors": unique == len(texts),

            "synonym_above_wrong_metric": (
                margins["wrong_metric"] > 0
            ),

            "synonym_above_opposite": (
                margins["opposite"] > 0
            ),

            "synonym_above_negation": (
                margins["negation"] > 0
            ),
        }

        results[name] = {
            "configuration": strategy,
            "texts": texts,
            "scores": scores,
            "unique_vectors": unique,
            "margins": margins,
            "mean_margin": float(
                np.mean(list(margins.values()))
            ),
            "minimum_margin": min(margins.values()),
            "checks": checks,
            "checks_passed": sum(checks.values()),
            "total_checks": len(checks),
        }

    return results


# ============================================================
# 8. Display results
# ============================================================


def display_strategies(results: dict) -> None:

    print()

    print(
        f"{'Case':<20}"
        f"{'Raw':>13}"
        f"{'Lowercase':>13}"
        f"{'Prefix':>13}"
        f"{'Both':>13}"
    )

    print("-" * 72)

    for case in SEMANTIC_CASES:

        print(
            f"{case:<20}"
            + "".join(
                f"{result['scores'][case]:>13.6f}"
                for result in results.values()
            )
        )

    print("\n=== 4. SEPARATION MARGINS ===")

    print(
        f"\n{'Strategy':<22}"
        f"{'Metric':>12}"
        f"{'Opposite':>12}"
        f"{'Negation':>12}"
        f"{'Mean':>12}"
        f"{'Minimum':>12}"
    )

    print("-" * 82)

    for name, result in results.items():

        margins = result["margins"]

        print(
            f"{name:<22}"
            f"{margins['wrong_metric']:>+12.6f}"
            f"{margins['opposite']:>+12.6f}"
            f"{margins['negation']:>+12.6f}"
            f"{result['mean_margin']:>+12.6f}"
            f"{result['minimum_margin']:>+12.6f}"
        )

    print("\n=== 5. DIAGNOSTIC CHECKS ===")

    for name, result in results.items():

        print(f"\nStrategy: {name}")

        for check, passed in result["checks"].items():

            status = "PASS" if passed else "FAIL"

            print(f"  {check:<35} {status}")

        print(
            "  Checks passed:",
            f"{result['checks_passed']}/"
            f"{result['total_checks']}",
        )


# ============================================================
# 9. Experiment tracking
# ============================================================


def save_report(report: dict) -> Path:

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = (
        OUTPUT_DIRECTORY
        / f"embedding_diagnostics_{report['experiment_id']}.json"
    )

    path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return path


def get_environment() -> dict:

    version_response = requests.get(
        f"{BASE_URL}/api/version",
        timeout=TIMEOUT,
    )

    version_response.raise_for_status()

    models_response = requests.get(
        f"{BASE_URL}/api/tags",
        timeout=TIMEOUT,
    )

    models_response.raise_for_status()

    model_name = (
        MODEL if ":" in MODEL else f"{MODEL}:latest"
    )

    installed = models_response.json()["models"]

    model_info = next(
        (
            item
            for item in installed
            if item["name"] == model_name
        ),
        None,
    )

    return {
        "model": MODEL,
        "model_digest": (
            model_info["digest"] if model_info else None
        ),
        "ollama_version": version_response.json()["version"],
        "numpy_version": np.__version__,
    }


# ============================================================
# 10. Main
# ============================================================


def main() -> None:

    start = time.perf_counter()

    experiment_id = str(uuid4())

    environment = get_environment()

    print("=== EXPERIMENT METADATA ===")

    print("Experiment ID:", experiment_id)

    for key, value in environment.items():
        print(f"{key}: {value}")

    properties = evaluate_properties()

    capitalization = evaluate_capitalization()

    strategies = evaluate_strategies()

    display_strategies(strategies)

    duration = time.perf_counter() - start

    report = {
        "experiment_id": experiment_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "environment": environment,
        "properties": properties,
        "capitalization": capitalization,
        "strategies": strategies,
        "duration_seconds": duration,
    }

    path = save_report(report)

    print("\n=== EXPERIMENT COMPLETE ===")

    print(f"Duration: {duration:.3f}s")
    print("Report saved to:", path)


if __name__ == "__main__":
    main()