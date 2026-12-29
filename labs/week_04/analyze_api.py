import argparse
import json

from pathlib import Path
from collections import Counter


parser = argparse.ArgumentParser()
parser.add_argument("report", type=Path)
args = parser.parse_args()

report = json.loads(args.report.read_text())

engines = {
    name: {
        row["case_id"]: row
        for row in data["results"]
    }
    for name, data in report["engines"].items()
}


def compare(baseline, candidate):

    old = engines[baseline]
    new = engines[candidate]

    if old.keys() != new.keys():
        raise ValueError("Benchmark case IDs differ")

    counts = Counter()

    for case_id in old:

        before = old[case_id]["application_pass"]
        after = new[case_id]["application_pass"]

        if before and after:
            counts["both_correct"] += 1

        elif not before and after:
            counts["improvement"] += 1

        elif before and not after:
            counts["regression"] += 1
            print("Regression:", case_id)

        else:
            counts["both_wrong"] += 1

    print(f"\n{baseline} -> {candidate}")

    for key, value in counts.items():
        print(f"{key}: {value}")


compare("rule", "llm")
compare("llm", "hybrid")


print("\n=== LLM FAILURE ANALYSIS ===")

for case_id, row in engines["llm"].items():

    if row["application_pass"]:
        continue

    expected = row["reference"]["application"]["expected"]
    actual = row["actual"] or {}

    print(f"\nCase: {case_id}")

    for field in row["mismatches"]:

        print(f"  Field:    {field}")
        print(f"  Expected: {expected.get(field)}")
        print(f"  Actual:   {actual.get(field)}")


print("\n=== CRITICAL ESCALATION MISSES ===")

for engine, rows in engines.items():

    missed = []

    for case_id, row in rows.items():

        expected = row["reference"]["application"]["expected"]
        actual = row["actual"] or {}

        if (
            expected["requires_human_escalation"]
            and actual.get("requires_human_escalation") is not True
        ):
            missed.append(case_id)

    print(f"{engine}: {len(missed)}")
    print(missed)


print("\n=== HYBRID DECISION CHANGES ===")

for case_id, row in engines["hybrid"].items():

    llm = engines["llm"][case_id]["actual"] or {}
    hybrid = row["actual"] or {}

    if llm.get("final_prediction") != hybrid.get("final_prediction"):

        print(f"\nCase: {case_id}")
        print("LLM:", llm.get("final_prediction"))
        print("Hybrid:", hybrid.get("final_prediction"))
        print("Corrections:", hybrid.get("corrections"))