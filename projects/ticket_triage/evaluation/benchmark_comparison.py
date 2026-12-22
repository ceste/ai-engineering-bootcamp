"""Paired evaluation. Run from the repository root."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter, time_ns

from pilot import Case, load_cases
from ticket_triage.hybrid import HybridClassifier

HERE = Path(__file__).resolve().parent
REPORT = HERE / "module_06_results.md"


def holdout():
    with (HERE / "holdout.csv").open(encoding="utf8", newline="") as f:
        rows = [Case.model_validate(row) for row in csv.DictReader(f)]
    if len(rows) != 24 or len({r.id for r in rows}) != 24:
        raise ValueError("Expected 24 distinct holdout IDs")
    return rows


def score(case, result, seconds):
    actual = result.model_dump(mode="json")
    bad = [k for k, v in case.operational_target().items() if actual[k] != v]
    return dict(id=case.id, split=case.split, route=case.action == "route",
                expected=case.escalate == "1", predicted=result.requires_human_escalation,
                ok=not bad, failed=bad, seconds=seconds, result=actual)


def measure(rows):
    routed = [r for r in rows if r["route"]]
    tp = sum(r["expected"] and r["predicted"] for r in routed)
    fp = sum(not r["expected"] and r["predicted"] for r in routed)
    fn = sum(r["expected"] and not r["predicted"] for r in routed)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    success = sum(r["ok"] for r in rows) / len(rows)
    latency = mean(r["seconds"] for r in routed)
    passed = (success >= .95 and (precision or 0) >= .85 and
              (recall or 0) >= .95 and latency <= 1.5)
    def pct(x):
        return "N/A" if x is None else f"{x:.1%}"
    return (f'{len(rows)} | {success:.1%} | {pct(precision)} | {pct(recall)} | '
            f'{fp} | {fn} | {1000*latency:.3f} | {"PASS" if passed else "MISS"}')


def main():
    from ticket_triage.classifier import TicketClassifier
    from ticket_triage.ollama_client import OllamaClient
    from ticket_triage.rule_classifier import RuleBasedClassifier

    pilot, fresh = load_cases(), holdout()
    if {c.description.casefold() for c in pilot} & {c.description.casefold() for c in fresh}:
        raise ValueError("Pilot text repeated in holdout")
    client = OllamaClient(model="qwen3:4b-instruct", max_retries=0)
    base = TicketClassifier(client=client, prompt_version="v2.1.0")
    rules = RuleBasedClassifier()
    hybrid = HybridClassifier(base, rules)
    digest = hashlib.sha256(base.system_prompt.encode()).hexdigest()
    print("Warming up on a separate ticket...", flush=True)
    t, ctx = pilot[0].inputs()
    base.classify(t.model_copy(update={"description": "When does the shop close?"}), ctx)
    lines = ["# Module 6 evaluation", "",
             "Qwen3 4B Instruct, prompt v2.1.0. Rendered prompt SHA-256 " + digest,
             "", "Earlier development runs on the 40-case pilot achieved 34/40 for 4B v2.0, "
             "35/40 for 8B v2.0, 38/40 for 4B v2.1 and 37/40 for rules.",
             "", "The hybrid keeps Qwen category and priority. Either classifier can request escalation. "
             "Trusted deferrals and failure recovery remain intact. All methods use the same inputs.",
             "", "Targets are application success ≥95%, escalation precision ≥85%, recall ≥95% "
             "and mean routed latency ≤1.5 seconds. Only the full fresh set determines the candidate decision. "
             "Other rows are diagnostic. Escalation counts cover expected routes, including fallback actions. "
             "Application success includes deferrals. Latency uses sequential local calls after warmup.",
             "", "The 24 new synthetic cases are a one-time stress test with provisional labels. "
             "They do not establish production reliability, throughput or performance on actual traffic."]
    audit = {}
    for name, cases in [("Pilot", pilot), ("Fresh", fresh)]:
        groups = {"Rules": [], "Qwen": [], "Hybrid": []}
        for case in cases:
            ticket, context = case.inputs()
            start = perf_counter()
            rule = rules.classify(ticket, context)
            rule_time = perf_counter() - start
            start = perf_counter()
            original = base.classify(ticket, context)
            base_time = perf_counter() - start
            combined = hybrid.combine(ticket, original, start)
            hybrid_time = perf_counter() - start
            for key, result, duration in [
                ("Rules", rule, rule_time), ("Qwen", original, base_time),
                ("Hybrid", combined, hybrid_time)
            ]:
                groups[key].append(score(case, result, duration))
            print(name, case.id, combined.status.value, flush=True)
        audit[name] = groups
        lines += ["", "## " + name, "",
                  "| Method | Slice | N | Success | Precision | Recall | FP | FN | Mean ms | Targets |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
        for key, rows in groups.items():
            for split in ("all", "routine", "challenge"):
                subset = [r for r in rows if split == "all" or r["split"] == split]
                lines.append(f"| {key} | {split} | {measure(subset)} |")
        pairs = list(zip(groups["Qwen"], groups["Hybrid"]))
        fixed = [a["id"] for a,b in pairs if not a["ok"] and b["ok"]]
        lost = [a["id"] for a,b in pairs if a["ok"] and not b["ok"]]
        lines += ["", "Hybrid fixes versus Qwen — " + (", ".join(fixed) or "none"),
                  "", "Hybrid regressions — " + (", ".join(lost) or "none"), "",
                  "Hybrid failures", ""]
        failures = [f'- {r["id"]} — {", ".join(r["failed"])}' for r in groups["Hybrid"] if not r["ok"]]
        lines += failures or ["None"]
    verdict = "met" if measure(audit["Fresh"]["Hybrid"]).endswith("PASS") else "missed"
    lines += ["", f"The hybrid {verdict} the combined fresh-set criteria. "
              "Preserve this run before tuning. Any subsequent changes need another unseen set."]
    output = Path("outputs/evaluations/ticket_triage")
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"paired_{time_ns()}.json"
    path.write_text(json.dumps(dict(prompt=digest, runs=audit), indent=2))
    report = "\n".join(lines) + "\n"
    path.with_suffix(".md").write_text(report)
    REPORT.write_text(report)
    print(report, path)


if __name__ == "__main__":
    main()
