"""Simulate and evaluate a multi-stage AI application."""

import numpy as np
import pandas as pd


# ============================================================
# Experiment configuration
# ============================================================

SEED = 42

N_REQUESTS = 10_000

COMPONENTS = {
    "intent": 0.98,
    "retrieval": 0.97,
    "sql_generation": 0.95,
    "execution": 0.99,
    "explanation": 0.98,
}


# ============================================================
# 1. Generate synthetic evaluation data
# ============================================================


def generate_dataset() -> pd.DataFrame:
    """Generate independent component evaluation outcomes."""

    rng = np.random.default_rng(SEED)

    data = {
        "request_id": [
            f"Q{i:05d}"
            for i in range(1, N_REQUESTS + 1)
        ]
    }

    for component, probability in COMPONENTS.items():

        random_values = rng.random(N_REQUESTS)

        outcomes = random_values < probability

        data[component] = outcomes.astype(int)

    return pd.DataFrame(data)


# ============================================================
# 2. Evaluate individual components
# ============================================================


def evaluate_components(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate unconditional component success rates."""

    results = []

    for component, expected in COMPONENTS.items():

        successful = int(df[component].sum())

        failed = len(df) - successful

        observed = df[component].mean()

        results.append(
            {
                "component": component,
                "successful": successful,
                "failed": failed,
                "expected_pct": expected * 100,
                "observed_pct": observed * 100,
            }
        )

    return pd.DataFrame(results)


# ============================================================
# 3. Evaluate end-to-end performance
# ============================================================


def evaluate_end_to_end(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate total failures and overall request success."""

    df = df.copy()

    columns = list(COMPONENTS)

    df["failure_count"] = (
        len(columns) - df[columns].sum(axis=1)
    )

    df["end_to_end_success"] = (
        df[columns].all(axis=1).astype(int)
    )

    return df


# ============================================================
# 4. Calculate funnel performance
# ============================================================


def evaluate_funnel(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate conditional success at each pipeline stage."""

    surviving = pd.Series(
        True,
        index=df.index,
    )

    results = []

    for component in COMPONENTS:

        incoming = int(surviving.sum())

        surviving = (
            surviving & df[component].eq(1)
        )

        successful = int(surviving.sum())

        failed = incoming - successful

        conditional_rate = (
            successful / incoming
            if incoming > 0
            else np.nan
        )

        cumulative_rate = successful / len(df)

        results.append(
            {
                "component": component,
                "incoming": incoming,
                "successful": successful,
                "failed": failed,
                "conditional_pct": conditional_rate * 100,
                "cumulative_pct": cumulative_rate * 100,
            }
        )

    return pd.DataFrame(results)


# ============================================================
# 5. Identify the first point of failure
# ============================================================


def identify_first_failure(df: pd.DataFrame) -> pd.DataFrame:
    """Assign each request to its first failed component."""

    df = df.copy()

    df["first_failure"] = "success"

    for component in COMPONENTS:

        condition = (
            df["first_failure"].eq("success")
            & df[component].eq(0)
        )

        df.loc[condition, "first_failure"] = component

    return df


# ============================================================
# 6. Summarize failure attribution
# ============================================================


def summarize_failures(df: pd.DataFrame) -> pd.DataFrame:

    failed_requests = df[
        df["end_to_end_success"] == 0
    ]

    counts = (
        failed_requests["first_failure"]
        .value_counts()
        .reindex(list(COMPONENTS), fill_value=0)
    )

    result = counts.rename("failures").reset_index()

    result.columns = ["component", "failures"]

    if len(failed_requests) > 0:

        result["share_of_failures_pct"] = (
            result["failures"]
            / len(failed_requests)
            * 100
        )

    else:

        result["share_of_failures_pct"] = 0.0

    return result


# ============================================================
# 7. Run experiment
# ============================================================


def main() -> None:

    pd.set_option("display.width", 150)

    pd.set_option("display.max_columns", None)

    pd.set_option(
        "display.float_format",
        lambda value: f"{value:,.2f}",
    )

    print("\n=== EXPERIMENT CONFIGURATION ===")

    print("Requests:", N_REQUESTS)
    print("Seed:", SEED)

    df = generate_dataset()

    print("\n=== 1. SAMPLE DATASET ===")

    print(df.head(15).to_string(index=False))

    component_results = evaluate_components(df)

    print("\n=== 2. COMPONENT PERFORMANCE ===")

    print(component_results.to_string(index=False))

    df = evaluate_end_to_end(df)

    print("\n=== 3. END-TO-END PERFORMANCE ===")

    expected_accuracy = np.prod(
        list(COMPONENTS.values())
    )

    observed_accuracy = df["end_to_end_success"].mean()

    successful_requests = int(
        df["end_to_end_success"].sum()
    )

    failed_requests = len(df) - successful_requests

    total_component_failures = int(
        df["failure_count"].sum()
    )

    print(f"Total requests: {len(df):,}")

    print(f"Successful requests: {successful_requests:,}")

    print(f"Failed requests: {failed_requests:,}")

    print(
        f"Total component failures: "
        f"{total_component_failures:,}"
    )

    print(
        f"Expected accuracy: {expected_accuracy:.2%}"
    )

    print(
        f"Observed accuracy: {observed_accuracy:.2%}"
    )

    print("\n=== 4. FAILURE OVERLAP ===")

    failure_distribution = (
        df["failure_count"]
        .value_counts()
        .sort_index()
    )

    print(failure_distribution)

    funnel = evaluate_funnel(df)

    print("\n=== 5. CONDITIONAL FUNNEL ===")

    print(funnel.to_string(index=False))

    df = identify_first_failure(df)

    print("\n=== 6. SAMPLE FAILED REQUESTS ===")

    failed = df[
        df["end_to_end_success"] == 0
    ]

    print(failed.head(10).to_string(index=False))

    attribution = summarize_failures(df)

    print("\n=== 7. FAILURE ATTRIBUTION ===")

    print(attribution.to_string(index=False))

    print("\n=== 8. RECONCILIATION ===")

    funnel_failures = int(funnel["failed"].sum())

    attributed_failures = int(
        attribution["failures"].sum()
    )

    print("Failed requests:", failed_requests)

    print("Funnel failures:", funnel_failures)

    print("Attributed failures:", attributed_failures)

    assert failed_requests == funnel_failures

    assert failed_requests == attributed_failures

    assert int(
        funnel.iloc[-1]["successful"]
    ) == successful_requests

    assert (
        total_component_failures >= failed_requests
    )

    print("All reconciliation checks passed.")


if __name__ == "__main__":

    main()