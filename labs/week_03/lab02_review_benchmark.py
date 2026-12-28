"""Week 3, Lab 2: independently review proposed synthetic reference labels.

Usage:
    uv run python labs/week_03/lab02_review_benchmark.py review --limit 3
    uv run python labs/week_03/lab02_review_benchmark.py report

No LLM is called. The original dataset is never modified.
"""

import argparse
import hashlib
import json
import os
import random
import tempfile
from collections import Counter
from pathlib import Path

BENCHMARK_ROOT = Path(__file__).resolve().parent / "benchmarks" / "ticket_triage"
DEFAULT_DATASET = BENCHMARK_ROOT / "1.0.0"
RUBRIC_VERSION = "1.0.0"
STYLES = ("english", "formal_indonesian", "informal_indonesian", "code_switching")
CATEGORIES = {"t": "technical", "b": "billing", "a": "account", "o": "other"}
PRIORITIES = {"l": "low", "m": "medium", "h": "high"}
BOOLEANS = {"y": True, "n": False}
ACTIONS = {"r": "route", "d": "defer"}


def load_dataset(dataset):
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    fingerprint = {
        "version": manifest["version"],
        "manifest_sha256": hashlib.sha256((dataset / "manifest.json").read_bytes()).hexdigest(),
        "splits": {},
    }

    groups = {}
    seen_ids = set()
    for split in ("dev", "validation", "test"):
        path = dataset / f"{split}.jsonl"
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        info = manifest["splits"][split]
        if digest != info["sha256"]:
            raise ValueError(f"Checksum mismatch: {path}")
        fingerprint["splits"][split] = digest
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        if len(rows) != info["records"]:
            raise ValueError(f"Incorrect record count: {split}")

        for row in rows:
            if row["id"] in seen_ids:
                raise ValueError(f"Duplicate case: {row['id']}")
            seen_ids.add(row["id"])
            name = row["metadata"]["scenario_group"]
            group = groups.setdefault(name, {"split": split, "rows": []})
            if group["split"] != split:
                raise ValueError(f"Scenario overlaps splits: {name}")
            group["rows"].append(row)

    for name, group in groups.items():
        rows = group["rows"]
        if len(rows) != 4 or {r["metadata"]["language_style"] for r in rows} != set(STYLES):
            raise ValueError(f"Invalid four-style group: {name}")
        if any(r["context"] != rows[0]["context"] for r in rows):
            raise ValueError(f"Different context in one group: {name}")
        if any(r["reference"] != rows[0]["reference"] for r in rows):
            raise ValueError(f"Different proposed references in one group: {name}")

    # Stable opaque review IDs and order, without showing scenario/split labels.
    names = sorted(groups)
    random.Random(2027).shuffle(names)
    queue = {f"R{idx:02d}": groups[name] for idx, name in enumerate(names, 1)}
    return queue, fingerprint


def load_review(path, fingerprint, reviewer):
    if not path.exists():
        return {
            "source": fingerprint,
            "rubric_version": RUBRIC_VERSION,
            "reviewer": reviewer,
            "annotations": {},
        }
    review = json.loads(path.read_text(encoding="utf-8"))
    if review["source"] != fingerprint or review["rubric_version"] != RUBRIC_VERSION:
        raise ValueError("Review file belongs to a different dataset or rubric.")
    if review["reviewer"] != reviewer:
        raise ValueError("Reviewer differs; use a separate review file.")
    return review


def save_review(path, review):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write a complete temporary file before replacing the review log.
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        tmp = Path(stream.name)
        json.dump(review, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def prompt_labels(prompt, first, second, third):
    while True:
        value = input(prompt).lower().strip()
        if value == "q":
            return None
        parts = value.split()
        if len(parts) == 3:
            a, b, c = parts
            if a in first and b in second and c in third:
                return first[a], second[b], third[c]
        print("Invalid response. Enter three codes separated by spaces, or q to quit.")


def review_group(review_id, group):
    rows = group["rows"]
    descriptions = {row["metadata"]["language_style"]: row["input"]["description"] for row in rows}
    print(f"\n=== {review_id} ===")
    for style in STYLES:
        print(f"  {style}: {descriptions[style]}")

    # Do not display trusted context until the text-only judgment is recorded.
    while True:
        equivalent = input("Same intent, urgency and escalation evidence in all four? [y/n/s=skip/q=quit]: ").strip().lower()
        if equivalent in {"y", "n", "s", "q"}:
            break
    if equivalent in {"s", "q"}:
        return equivalent, None
    if equivalent == "n":
        while True:
            note = input("Describe the semantic difference (required): ").strip()
            if note:
                break
        return "save", {
            "status": "needs_review",
            "equivalent": False,
            "note": note,
        }

    print("Text only: category t/b/a/o; priority l/m/h; escalation y/n.")
    text_labels = prompt_labels("Text annotation (e.g. t m n): ", CATEGORIES, PRIORITIES, BOOLEANS)
    if text_labels is None:
        return "q", None
    category, priority, escalation = text_labels
    prediction = {
        "category": category,
        "priority": priority,
        "requires_human_escalation": escalation,
    }

    print("\nTrusted context:")
    context = rows[0]["context"]
    print(f"  security_flag: {context['security_flag']}")
    print(f"  affected_users: {context['affected_users']}")
    print("Application: action r/d; operational priority l/m/h; human escalation y/n.")
    app_labels = prompt_labels("Application annotation (e.g. r m n): ", ACTIONS, PRIORITIES, BOOLEANS)
    if app_labels is None:
        return "q", None
    action, operational_priority, human_escalation = app_labels
    note = input("Rationale or possible ambiguity (optional): ").strip()

    return "save", {
        "status": "reviewed",
        "equivalent": True,
        "model_prediction": prediction,
        "application": {
            "action": action,
            "operational_priority": operational_priority,
            "requires_human_escalation": human_escalation,
        },
        "note": note,
    }


def run_review(queue, review, path, limit):
    saved = 0
    for review_id, group in queue.items():
        if review_id in review["annotations"]:
            continue
        if limit is not None and saved >= limit:
            break
        command, annotation = review_group(review_id, group)
        if command == "q":
            break
        if command == "s":
            continue
        review["annotations"][review_id] = annotation
        save_review(path, review)
        saved += 1
        print(f"Saved {review_id}. Progress: {len(review['annotations'])}/{len(queue)} groups.")
    print(f"\nReview log: {path}")
    print(f"Newly saved: {saved}; remaining: {len(queue) - len(review['annotations'])}")
    print("Use report to compare completed judgments with provisional references.")


def compare(queue, review):
    annotations = review["annotations"]
    unexpected = set(annotations) - set(queue)
    if unexpected:
        raise ValueError(f"Unknown review IDs: {sorted(unexpected)}")

    counts = Counter()
    field_mismatches = Counter()
    disagreements = []
    for review_id, group in queue.items():
        annotation = annotations.get(review_id)
        if annotation is None:
            counts["pending"] += 1
            continue
        if annotation["status"] == "needs_review":
            counts["needs_review"] += 1
            disagreements.append((review_id, ["Language variants need review"], annotation.get("note", "")))
            continue
        if annotation["status"] != "reviewed" or annotation["equivalent"] is not True:
            raise ValueError(f"Invalid annotation status: {review_id}")

        expected = group["rows"][0]["reference"]
        mistakes = []
        for field, target in expected["model_prediction"].items():
            observed = annotation["model_prediction"][field]
            if observed != target:
                key = "model." + field
                field_mismatches[key] += 1
                mistakes.append(f"{key}: reviewer={observed!r}, provisional={target!r}")

        expected_app = expected["application"]
        targets = {
            "action": expected_app["action"],
            "operational_priority": expected_app["expected"]["operational_priority"],
            "requires_human_escalation": expected_app["expected"]["requires_human_escalation"],
        }
        for field, target in targets.items():
            observed = annotation["application"][field]
            if observed != target:
                key = "application." + field
                field_mismatches[key] += 1
                mistakes.append(f"{key}: reviewer={observed!r}, provisional={target!r}")

        counts["compared"] += 1
        if mistakes:
            counts["disagreed"] += 1
            disagreements.append((review_id, mistakes, annotation.get("note", "")))
        else:
            counts["agreed"] += 1

    print(f"\n=== Reference review report ({review['source']['version']}) ===")
    print(f"Total scenario groups:      {len(queue)}")
    print(f"Completed comparisons:      {counts['compared']}")
    print(f"Exact group agreement:      {counts['agreed']}")
    print(f"Groups with disagreements: {counts['disagreed']}")
    print(f"Language issues flagged:   {counts['needs_review']}")
    print(f"Pending groups:             {counts['pending']}")
    print(f"Annotation coverage:        {100 * (counts['compared'] + counts['needs_review']) / len(queue):.1f}%")
    print(f"Comparison coverage:        {100 * counts['compared'] / len(queue):.1f}%")
    if counts["compared"]:
        print(f"Exact agreement among compared groups: {100 * counts['agreed'] / counts['compared']:.1f}%")
    else:
        print("Exact agreement among compared groups: N/A")

    if field_mismatches:
        print("\nField disagreements:")
        for field, count in field_mismatches.most_common():
            print(f"  {field}: {count}")
    for review_id, details, note in disagreements:
        print(f"\n{review_id}:")
        for detail in details:
            print(f"  {detail}")
        if note:
            print(f"  Note: {note}")

    if counts["agreed"] == len(queue):
        print("\nAll group judgments match the provisional references.")
        print("Ready for a separate freeze/approval decision; no benchmark files changed.")
    else:
        print("\nDo not declare the full benchmark approved. Resolve pending or disputed cases.")
    print("Agreement with proposed labels is not independent proof of ground-truth correctness.")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("review", "report"))
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--review-file", type=Path)
    parser.add_argument("--reviewer", default="local_reviewer")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be greater than zero")

    queue, fingerprint = load_dataset(args.dataset)
    path = args.review_file or args.dataset.parent / "reviews" / f"review_{fingerprint['version']}.json"
    review = load_review(path, fingerprint, args.reviewer)
    if args.mode == "review":
        try:
            run_review(queue, review, path, args.limit)
        except (KeyboardInterrupt, EOFError):
            print("\nStopped. Completed annotations were saved; unfinished group was not saved.")
    else:
        compare(queue, review)


if __name__ == "__main__":
    main()
