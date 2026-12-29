import argparse
import hashlib
import json
import random

import numpy as np

from collections import Counter, defaultdict
from itertools import product
from math import comb
from pathlib import Path


def mcnemar_exact(improvements, regressions):

    n = improvements + regressions

    if n == 0:
        return 1.0

    k = min(improvements, regressions)

    probability = sum(
        comb(n, i) for i in range(k + 1)
    ) / (2 ** n)

    return min(1.0, 2 * probability)


def group_permutation_test(group_deltas):

    nonzero = [
        delta for delta in group_deltas
        if delta != 0
    ]

    observed = abs(sum(nonzero))

    if not nonzero:
        return 1.0

    extreme = 0

    for signs in product(
        [-1, 1],
        repeat=len(nonzero),
    ):

        permuted = sum(
            sign * delta
            for sign, delta in zip(signs, nonzero)
        )

        if abs(permuted) >= observed:
            extreme += 1

    return extreme / (2 ** len(nonzero))


def cluster_bootstrap(groups, iterations=10000):

    rng = random.Random(42)

    statistics = [
        (sum(values), len(values))
        for values in groups.values()
    ]

    estimates = []

    for _ in range(iterations):

        sample = rng.choices(
            statistics,
            k=len(statistics),
        )

        delta = sum(value[0] for value in sample)
        n = sum(value[1] for value in sample)

        estimates.append(delta / n)

    return np.quantile(estimates, [0.025, 0.975])


# def compare(engines, benchmark, baseline, candidate):

#     old = engines[baseline]
#     new = engines[candidate]

#     if old.keys() != new.keys():
#         raise ValueError("Unmatched case IDs")

#     counts = Counter()
#     groups = defaultdict(list)

#     for case_id in old:

#         before = old[case_id]["application_pass"]
#         after = new[case_id]["application_pass"]

#         counts[(before, after)] += 1

#         group = benchmark[case_id]["metadata"]["scenario_group"]

#         groups[group].append(
#             int(after) - int(before)
#         )

#     improvements = counts[(False, True)]
#     regressions = counts[(True, False)]

#     delta = (
#         improvements - regressions
#     ) / len(old)

#     p_case = mcnemar_exact(
#         improvements,
#         regressions,
#     )

#     p_group = group_permutation_test([
#         sum(values) for values in groups.values()
#     ])

#     low, high = cluster_bootstrap(groups)

#     print(f"\n=== {baseline} vs {candidate} ===")
#     print("Cases:", len(old))
#     print("Scenario groups:", len(groups))
#     print("Improvements:", improvements)
#     print("Regressions:", regressions)

#     print(f"Accuracy difference: {delta * 100:+.2f} pp")
#     print(f"McNemar p-value: {p_case:.6f}")
#     print(f"Group-level p-value: {p_group:.6f}")

#     print(
#         f"95% cluster bootstrap interval: "
#         f"[{low * 100:.2f}, {high * 100:.2f}] pp"
#     )
def compare(
    engines,
    benchmark,
    baseline,
    candidate,
    metric="application_accuracy",
):

    old = engines[baseline]
    new = engines[candidate]

    if old.keys() != new.keys():
        raise ValueError("Unmatched case IDs")

    counts = Counter()
    groups = defaultdict(list)

    for case_id in old:

        reference = benchmark[case_id]

        if metric == "escalation_recall":

            expected = reference["reference"][
                "application"
            ]["expected"]["requires_human_escalation"]

            # Recall only considers positive references.
            if expected is not True:
                continue

            before = (
                (old[case_id]["actual"] or {})
                .get("requires_human_escalation") is True
            )

            after = (
                (new[case_id]["actual"] or {})
                .get("requires_human_escalation") is True
            )

        else:

            before = old[case_id]["application_pass"]
            after = new[case_id]["application_pass"]

        counts[(before, after)] += 1

        group = reference["metadata"]["scenario_group"]

        groups[group].append(
            int(after) - int(before)
        )

    n = sum(counts.values())

    if n == 0:
        print("No eligible benchmark cases")
        return

    improvements = counts[(False, True)]
    regressions = counts[(True, False)]

    delta = (improvements - regressions) / n

    p_case = mcnemar_exact(
        improvements,
        regressions,
    )

    p_group = group_permutation_test([
        sum(values) for values in groups.values()
    ])

    low, high = cluster_bootstrap(groups)

    print(f"\n=== {baseline} vs {candidate} ===")
    print("Metric:", metric)
    print("Eligible cases:", n)
    print("Improvements:", improvements)
    print("Regressions:", regressions)
    print(f"Difference: {delta * 100:+.2f} pp")
    print(f"McNemar p-value: {p_case:.6f}")
    print(f"Group-level p-value: {p_group:.6f}")
    print(
        f"95% bootstrap interval: "
        f"[{low * 100:.2f}, {high * 100:.2f}] pp"
    )

parser = argparse.ArgumentParser()
parser.add_argument("report", type=Path)
args = parser.parse_args()

report = json.loads(args.report.read_text())

benchmark_path = (
    Path("labs/week_03/benchmarks")
    / "ticket_triage/1.0.0/dev.jsonl"
)

raw = benchmark_path.read_bytes()

fingerprint = hashlib.sha256(raw).hexdigest()

if fingerprint != report["dataset_sha256"]:
    raise ValueError("Benchmark checksum mismatch")

benchmark = {
    row["id"]: row
    for row in (
        json.loads(line)
        for line in raw.decode().splitlines()
        if line.strip()
    )
}

engines = {
    name: {
        row["case_id"]: row
        for row in data["results"]
    }
    for name, data in report["engines"].items()
}

for rows in engines.values():
    if rows.keys() != benchmark.keys():
        raise ValueError("Benchmark is incomplete")

# Application accuracy comparison
compare(engines, benchmark, "rule", "llm",
        metric="application_accuracy")

compare(engines, benchmark, "llm", "hybrid",
        metric="application_accuracy")

# Escalation recall comparison
compare(engines, benchmark, "rule", "llm",
        metric="escalation_recall")

compare(engines, benchmark, "llm", "hybrid",
        metric="escalation_recall")