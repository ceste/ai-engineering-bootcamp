"""Week 3, Lab 4: single-attempt comparison of structured-output methods.

From the repository root:
    PYTHONPATH=projects/ticket_triage/src uv run python \
        labs/week_03/lab04_structured_generation.py --model qwen3:8b --format schema --limit 4

No retry, repair, fallback, or business-policy override is applied here.
Only expected-route cases are included in the standalone prediction benchmark.
"""

import argparse
import hashlib
import json
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import requests
from pydantic import ValidationError

from ticket_triage.config_loader import load_config
from ticket_triage.ollama_client import GenerationError, OllamaClient
from ticket_triage.prompt_loader import PromptLoader
from ticket_triage.schemas import ModelPrediction

from lab03_rule_based_baseline import (
    DEFAULT_DATASET, FIELDS, is_expected_route, load_split, pct, rate
)

LAB_DIR = Path(__file__).resolve().parent
DEFAULT_REPORTS = LAB_DIR / "reports" / "lab04"


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def choose_format(mode):
    if mode == "prompt":
        return None
    if mode == "json":
        return "json"
    if mode == "schema":
        return ModelPrediction.model_json_schema()
    raise ValueError(f"Unknown generation method: {mode}")


def reject_non_json_constant(value):
    raise ValueError(f"Non-JSON numeric constant: {value}")


def evaluate_one(client, system_prompt, row, response_format, max_tokens):
    # Do not provide benchmark reference labels, scenario IDs, or annotation
    # metadata to the model. The Week 1 prompt classifies only the description.
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": row["input"]["description"]},
    ]

    reference = row["reference"]["model_prediction"]
    record = {
        "case_id": row["id"],
        "metadata": row["metadata"],
        "reference": reference,
        "raw_output": None,
        "syntax_valid": False,
        "schema_valid": False,
        "prediction": None,
        "matches": {field: False for field in (*FIELDS, "exact")},
        "generated_tokens": None,
        "error": None,
    }
    started = time.perf_counter()
    try:
        reply = client.chat(
            messages,
            response_format=response_format,
            max_tokens=max_tokens,
            temperature=0.0,
            top_p=0.95,
        )
        record["raw_output"] = reply.text
        record["generated_tokens"] = reply.generated_tokens
    except GenerationError as exc:
        record["status"] = "generation_error"
        record["error"] = str(exc)
    except requests.RequestException as exc:
        record["status"] = "request_error"
        record["error"] = f"{type(exc).__name__}: {exc}"
    else:
        # 1. Syntax validation. A parsed value may still be the wrong type.
        try:
            parsed = json.loads(reply.text, parse_constant=reject_non_json_constant)
        except json.JSONDecodeError as exc:
            record["status"] = "syntax_error"
            record["error"] = f"{exc.msg} (position {exc.pos})"
        except ValueError as exc:
            record["status"] = "syntax_error"
            record["error"] = str(exc)
        else:
            record["syntax_valid"] = True

            # 2. Schema validation. The existing ModelPrediction contract
            # is strict and rejects unknown fields and invalid values.
            try:
                prediction = ModelPrediction.model_validate(parsed)
            except ValidationError as exc:
                record["status"] = "schema_error"
                record["error"] = [
                    {"field": list(issue["loc"]), "type": issue["type"], "message": issue["msg"]}
                    for issue in exc.errors()
                ]
            else:
                record["schema_valid"] = True
                record["status"] = "valid"
                record["prediction"] = prediction.model_dump(mode="json")

                # 3. Semantic correctness against provisional references.
                # Valid JSON and correct classification are separate checks.
                record["matches"] = {
                    field: record["prediction"][field] == reference[field]
                    for field in FIELDS
                }
                record["matches"]["exact"] = all(record["matches"].values())

    record["elapsed_seconds"] = time.perf_counter() - started
    return record


def summarize(records):
    total = len(records)
    syntax = sum(r["syntax_valid"] for r in records)
    schema = sum(r["schema_valid"] for r in records)
    scores = {}
    for field in (*FIELDS, "exact"):
        correct = sum(r["matches"][field] for r in records)
        scores[field] = {
            "correct": correct,
            "conditional_accuracy": rate(correct, schema),
            "confirmed_correct_rate": rate(correct, total),
        }

    tokens = [r["generated_tokens"] for r in records if r["generated_tokens"] is not None]
    return {
        "requests_completed_or_failed": total,
        "syntax_valid_count": syntax,
        "syntax_validity_rate": rate(syntax, total),
        "schema_valid_count": schema,
        "schema_validity_rate": rate(schema, total),
        "schema_validity_given_valid_json": rate(schema, syntax),
        "invalid_or_missing_output_rate": rate(total - schema, total),
        "statuses": dict(Counter(r["status"] for r in records)),
        "prediction_metrics": scores,
        "mean_elapsed_seconds": statistics.mean(r["elapsed_seconds"] for r in records) if records else None,
        "mean_generated_tokens": statistics.mean(tokens) if tokens else None,
        "generated_token_measurements": len(tokens),
    }


def print_summary(summary):
    print("\n--- Structured output metrics (single attempt) ---")
    print(f"Completed or failed requests: {summary['requests_completed_or_failed']}")
    print(f"Syntax validity: {pct(summary['syntax_validity_rate'])}")
    print(f"Schema validity: {pct(summary['schema_validity_rate'])}")
    print(f"Invalid or missing output: {pct(summary['invalid_or_missing_output_rate'])}")
    print(f"Statuses: {summary['statuses']}")

    print("\n--- Prediction correctness ---")
    for field, scores in summary["prediction_metrics"].items():
        print(f"{field}: {scores['correct']}/{summary['requests_completed_or_failed']} "
              f"confirmed correct ({pct(scores['confirmed_correct_rate'])}); "
              f"conditional accuracy {pct(scores['conditional_accuracy'])}")
    if summary["mean_elapsed_seconds"] is not None:
        print(f"Mean elapsed: {summary['mean_elapsed_seconds']:.3f}s")
    if summary["mean_generated_tokens"] is not None:
        print(f"Mean generated tokens: {summary['mean_generated_tokens']:.1f} "
              f"(n={summary['generated_token_measurements']})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--prompt-version", default="v2.1.0")
    parser.add_argument("--format", dest="format_mode", choices=("prompt", "json", "schema"), default="schema")
    parser.add_argument("--split", choices=("dev", "validation"), default="dev")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--reports", type=Path, default=DEFAULT_REPORTS)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=60)
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.max_tokens <= 0 or args.timeout <= 0:
        parser.error("--max-tokens and --timeout must be positive")

    rows, manifest = load_split(args.dataset, args.split)
    eligible = [row for row in rows if is_expected_route(row)]
    selected = eligible if args.limit is None else eligible[:args.limit]
    if not selected:
        raise ValueError("No expected-route records in selection")

    config = load_config("telecommunications")
    template = PromptLoader().load("classification", args.prompt_version)
    system_prompt = template.render(**config.to_prompt_variables())
    response_format = choose_format(args.format_mode)
    client = OllamaClient(
        base_url=args.base_url, model=args.model, timeout=args.timeout, max_retries=0
    )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.reports / f"{args.split}_{args.format_mode}_{run_id}"
    output.mkdir(parents=True, exist_ok=False)
    run_config = {
        "dataset_name": manifest["name"],
        "dataset_version": manifest["version"],
        "annotation_status": manifest.get("annotation_status", "unknown"),
        "split": args.split,
        "dataset_sha256": manifest["splits"][args.split]["sha256"],
        "expected_route_cases": len(eligible),
        "selected_case_ids": [row["id"] for row in selected],
        "model_tag": args.model,
        "prompt_version": args.prompt_version,
        "prompt_sha256": digest(system_prompt),
        "template_sha256": template.template_hash,
        "config_sha256": config.config_hash,
        "format": args.format_mode,
        "schema_sha256": digest(json.dumps(ModelPrediction.model_json_schema(), sort_keys=True)),
        "temperature": 0.0,
        "top_p": 0.95,
        "max_tokens": args.max_tokens,
        "num_ctx": 4096,
        "thinking": False,
        "timeout": args.timeout,
        "max_retries": 0,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (output / "run_config.json").write_text(
        json.dumps(run_config, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Model: {args.model} | format: {args.format_mode} | prompt: {args.prompt_version}")
    print(f"Eligible expected routes: {len(eligible)} | selected: {len(selected)}")
    print("Reference labels: provisional; no retry, repair or application fallback.")
    if len(selected) < len(eligible):
        print("This is a smoke-test subset, not a full benchmark.")

    records = []
    interrupted = False
    with (output / "case_results.jsonl").open("w", encoding="utf-8") as stream:
        try:
            for index, row in enumerate(selected, start=1):
                record = evaluate_one(client, system_prompt, row, response_format, args.max_tokens)
                records.append(record)
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                print(f"[{index}/{len(selected)}] {record['case_id']} "
                      f"{record['status']} | exact={record['matches']['exact']} "
                      f"| {record['elapsed_seconds']:.2f}s", flush=True)
                if record["raw_output"] is not None:
                    print("  Raw:", repr(record["raw_output"][:500]), flush=True)
                if record["error"] is not None:
                    print("  Error:", record["error"], flush=True)
        except KeyboardInterrupt:
            interrupted = True
            print("\nInterrupted. Completed records are preserved.")

    summary = summarize(records)
    summary["selected_cases"] = len(selected)
    summary["run_complete"] = len(records) == len(selected) and not interrupted
    summary["run_config"] = run_config
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print_summary(summary)
    if not summary["run_complete"]:
        print("WARNING: incomplete run; metrics describe processed requests only.")
    print(f"\nSaved run: {output}")
    print("Held-out test split was not accessed.")


if __name__ == "__main__":
    main()
