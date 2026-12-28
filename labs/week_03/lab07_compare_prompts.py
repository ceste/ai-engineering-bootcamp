"""Week 3 Lab 7: compare completed Lab 4 schema-constrained prompt runs.

The default compares v2.1.0 versus v2.2.0 on BOTH development benchmarks.
Use the separate Lab 4 runner to generate the candidate runs first.
No LLM inference or held-out test access is performed by this script.
"""
import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from lab06_evaluation_metrics import (
    FIELDS, inspect_run, load_benchmark, pct, read_json, read_jsonl,
    sha256, unique_index,
)

LAB_DIR = Path(__file__).resolve().parent
BASELINE_VERSION = 'v2.1.0'
CANDIDATE_VERSION = 'v2.2.0'
# Every recorded experimental setting except the prompt must match.
CONTROL_KEYS = (
    'model_tag', 'format', 'config_sha256', 'schema_sha256',
    'temperature', 'top_p', 'max_tokens', 'num_ctx', 'thinking',
    'timeout', 'max_retries', 'runner_sha256',
)
TRANSITIONS = ('both_correct', 'improvement', 'regression', 'both_wrong')


def find_run(root, version, benchmark, explicit=None):
    """Select the latest *complete*, compatible run for this prompt version."""
    if explicit is not None:
        paths = [explicit]
    elif root.is_dir():
        paths = sorted(root.glob('dev_schema_*'), reverse=True)
    else:
        paths = []
    for path in paths:
        try:
            config = read_json(path / 'run_config.json')
            if config.get('format') != 'schema' or config.get('prompt_version') != version:
                if explicit is not None:
                    raise ValueError(f'Expected schema format and prompt {version}')
                continue
            score = inspect_run(path, *benchmark)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            if explicit is not None:
                raise
            print(f'SKIP {path.name}: {exc}')
            continue
        return path, score, config
    raise ValueError(f'No complete schema run for {version} under {root}')


def check_controls(old_config, new_config):
    missing = [k for k in (*CONTROL_KEYS, 'prompt_sha256', 'template_sha256')
               if k not in old_config or k not in new_config]
    if missing:
        raise ValueError(f'Missing experimental settings: {missing}')
    different = [k for k in CONTROL_KEYS if old_config[k] != new_config[k]]
    if different:
        raise ValueError(f'Not a controlled prompt comparison; changed settings: {different}')
    if old_config['prompt_sha256'] == new_config['prompt_sha256']:
        raise ValueError('Rendered prompts are identical')
    if old_config['template_sha256'] == new_config['template_sha256']:
        raise ValueError('Prompt templates are identical')


def transition(old_correct, new_correct):
    if old_correct and new_correct:
        return 'both_correct'
    if new_correct:
        return 'improvement'
    if old_correct:
        return 'regression'
    return 'both_wrong'


def correct(record, expected, field):
    if field == 'schema':
        return record['schema_valid']
    # Invalid output is not a correct prediction, even if its raw text
    # contains one correctly spelled field.
    if not record['schema_valid']:
        return False
    value = record['prediction']
    if field == 'exact':
        return value == expected
    return value[field] == expected[field]


def comparison_metrics(cases):
    """Paired per-field metrics, including missed high severity/escalation."""
    specifications = {
        'schema': ('schema', lambda case: True),
        'category': ('category', lambda case: True),
        'priority': ('priority', lambda case: True),
        'escalation': ('requires_human_escalation', lambda case: True),
        'exact': ('exact', lambda case: True),
        'high_priority_recall': ('priority', lambda case: case['expected']['priority'] == 'high'),
        'escalation_recall': ('requires_human_escalation',
                              lambda case: case['expected']['requires_human_escalation']),
        'non_escalation_recall': ('requires_human_escalation',
                                  lambda case: not case['expected']['requires_human_escalation']),
    }
    result = {}
    for key, (field, eligible) in specifications.items():
        subset = [case for case in cases if eligible(case)]
        counts = Counter(case['transitions'][field] for case in subset)
        n = len(subset)
        old_correct = counts['both_correct'] + counts['regression']
        new_correct = counts['both_correct'] + counts['improvement']
        result[key] = {
            'n': n, 'baseline_correct': old_correct, 'candidate_correct': new_correct,
            'baseline_rate': old_correct / n if n else None,
            'candidate_rate': new_correct / n if n else None,
            'delta_percentage_points': 100 * (new_correct - old_correct) / n if n else None,
            **{status: counts[status] for status in TRANSITIONS},
        }
    return result


def pair_cases(routes, old_records, new_records):
    if set(old_records) != set(routes) or set(new_records) != set(routes):
        raise ValueError('Case-ID sets differ')
    cases = []
    for case_id, row in routes.items():
        target = row['reference']['model_prediction']
        old = old_records[case_id]
        new = new_records[case_id]
        changes = {}
        for field in ('schema', *FIELDS, 'exact'):
            changes[field] = transition(correct(old, target, field),
                                        correct(new, target, field))
        cases.append({
            'case_id': case_id,
            'metadata': row['metadata'],
            'input': row['input'],
            'expected': target,
            'baseline_prediction': old['prediction'],
            'candidate_prediction': new['prediction'],
            'baseline_status': old['status'],
            'candidate_status': new['status'],
            'transitions': changes,
        })
    return cases


def print_case(case):
    print(f"  {case['case_id']} | {case['metadata']['language_style']}")
    print(f"    Text: {case['input']['description']}")
    print(f"    Expected:  {case['expected']}")
    print(f"    Baseline:  {case['baseline_prediction']}")
    print(f"    Candidate: {case['candidate_prediction']}")
    regressions = [key for key, value in case['transitions'].items() if value == 'regression']
    improvements = [key for key, value in case['transitions'].items() if value == 'improvement']
    print(f'    Improvements: {improvements}; regressions: {regressions}')


def compare(dataset, roots, args):
    benchmark = load_benchmark(dataset)
    manifest, fingerprint, rows, routes = benchmark
    old_path, old_scores, old_cfg = find_run(roots, args.baseline_version, benchmark, args.baseline_run)
    new_path, new_scores, new_cfg = find_run(roots, args.candidate_version, benchmark, args.candidate_run)
    check_controls(old_cfg, new_cfg)
    old_records = unique_index(read_jsonl(old_path / 'case_results.jsonl'), 'case_id')
    new_records = unique_index(read_jsonl(new_path / 'case_results.jsonl'), 'case_id')
    cases = pair_cases(routes, old_records, new_records)
    metrics = comparison_metrics(cases)

    print(f"\n=== {manifest['name']} v{manifest['version']} | dev | {len(routes)} expected routes ===")
    print(f'Baseline:  {old_path}')
    print(f'Candidate: {new_path}')
    print('Recorded non-prompt settings match.')
    print(f"{'Metric':<29}{'N':>4}{'Base':>10}{'Candidate':>11}{'Delta pp':>10}{'Fixed':>7}{'Lost':>6}")
    for metric, m in metrics.items():
        delta = 'N/A' if m['delta_percentage_points'] is None else f"{m['delta_percentage_points']:+.2f}"
        print(f"{metric:<29}{m['n']:>4}{pct(m['baseline_rate']):>10}{pct(m['candidate_rate']):>11}"
              f"{delta:>10}{m['improvement']:>7}{m['regression']:>6}")

    # Precision is not a per-case success rate; compare the positive-class
    # metrics directly from Lab 6 rather than applying transitions to it.
    print('\n--- Escalation trade-off ---')
    for label, score in [('Baseline', old_scores), ('Candidate', new_scores)]:
        value = score['escalation']
        print(f"{label}: precision={pct(value['precision'])}, recall={pct(value['recall'])}, "
              f"TP={value['tp']}, FP={value['fp']}, FN={value['fn']}")
    print('\n--- Exact-match transitions ---')
    for key in TRANSITIONS:
        count = metrics['exact'][key]
        print(f'{key}: {count}')

    # A case can remain wrong overall while an individual field changes.
    # Surface *all* high-priority and positive-escalation regressions first.
    critical = [case for case in cases
                if ((case['expected']['priority'] == 'high' and case['transitions']['priority'] == 'regression')
                    or (case['expected']['requires_human_escalation']
                        and case['transitions']['requires_human_escalation'] == 'regression'))]
    regressions = [case for case in cases if any(value == 'regression'
                                                 for value in case['transitions'].values())]
    improvements = [case for case in cases if any(value == 'improvement'
                                                  for value in case['transitions'].values())]
    print(f'\n--- Critical regressions ({len(critical)}) ---')
    for case in critical:
        print_case(case)
    print(f'\n--- Other field regressions ({len(regressions)-len(critical)}) ---')
    critical_ids = {case['case_id'] for case in critical}
    for case in [case for case in regressions if case['case_id'] not in critical_ids][:args.show]:
        print_case(case)
    print(f'\n--- Examples of field improvements ({len(improvements)}) ---')
    for case in improvements[:args.show]:
        print_case(case)

    old_summary, new_summary = (read_json(path / 'summary.json') for path in (old_path, new_path))
    old_latency, new_latency = (s.get('mean_elapsed_seconds') for s in (old_summary, new_summary))
    old_tokens, new_tokens = (s.get('mean_generated_tokens') for s in (old_summary, new_summary))
    if old_latency is not None and new_latency is not None:
        print(f'\nMean request latency: {old_latency:.3f}s -> {new_latency:.3f}s')
    if old_tokens is not None and new_tokens is not None:
        print(f'Mean generated tokens: {old_tokens:.1f} -> {new_tokens:.1f}')

    output = args.reports / f"{manifest['name']}_dev_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
    output.mkdir(parents=True, exist_ok=False)
    report = {
        'dataset': {'name': manifest['name'], 'version': manifest['version'],
                    'split': 'dev', 'sha256': fingerprint,
                    'annotation_status': manifest.get('annotation_status', 'unknown')},
        'comparison': 'paired_development_prompt_comparison',
        'evaluator_sha256': sha256(Path(__file__)),
        'metric_engine_sha256': sha256(Path(__file__).with_name('lab06_evaluation_metrics.py')),
        'baseline': {'path': str(old_path), 'config': old_cfg,
                     'results_sha256': sha256(old_path / 'case_results.jsonl'),
                     'scores': old_scores},
        'candidate': {'path': str(new_path), 'config': new_cfg,
                      'results_sha256': sha256(new_path / 'case_results.jsonl'),
                      'scores': new_scores},
        'paired_metrics': metrics, 'critical_regressions': [case['case_id'] for case in critical],
        'mean_elapsed_seconds': {'baseline': old_latency, 'candidate': new_latency},
        'mean_generated_tokens': {'baseline': old_tokens, 'candidate': new_tokens},
        'limitation': 'Provisional, deliberately selected development cases; related variants are not independent. Model digest and server version were not recorded by Lab 4.',
    }
    (output / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n',
                                         encoding='utf-8')
    with (output / 'paired_cases.jsonl').open('w', encoding='utf-8') as stream:
        for case in cases:
            stream.write(json.dumps(case, ensure_ascii=False) + '\n')
    print(f'\nSaved: {output}')


def self_test():
    assert [transition(a,b) for a,b in [(True, True),(False, True),(True,False),(False,False)]] == list(TRANSITIONS)
    target = {'category':'account', 'priority':'high', 'requires_human_escalation':True}
    wrong = {**target, 'requires_human_escalation':False}
    def record(prediction):
        return {'prediction': prediction, 'schema_valid': prediction is not None,
                'status': 'valid' if prediction is not None else 'schema_error'}
    routes = {str(i): {'input': {'description':'test'}, 'metadata': {},
                       'reference':{'model_prediction':target}} for i in range(4)}
    baseline = {str(i):record(pred) for i,pred in enumerate([target, wrong, target, None])}
    candidate = {str(i):record(pred) for i,pred in enumerate([target, target, wrong, None])}
    cases = pair_cases(routes, baseline, candidate)
    metrics = comparison_metrics(cases)
    assert metrics['exact']['baseline_correct'] == metrics['exact']['candidate_correct'] == 2
    assert metrics['exact']['improvement'] == metrics['exact']['regression'] == 1
    assert metrics['escalation_recall']['baseline_rate'] == 0.5
    assert metrics['high_priority_recall']['n'] == 4
    assert metrics['non_escalation_recall']['candidate_rate'] is None
    assert metrics['schema']['both_wrong'] == 1
    print('PASS: equal accuracy can hide one improvement and one regression')
    config = dict.fromkeys(CONTROL_KEYS, 'same')
    check_controls({**config, 'prompt_sha256':'old', 'template_sha256':'old'},
                   {**config, 'prompt_sha256':'new', 'template_sha256':'new'})
    try:
        check_controls({**config, 'prompt_sha256':'old', 'template_sha256':'old'},
                       {**config, 'prompt_sha256':'new', 'template_sha256':'new', 'model_tag':'other'})
    except ValueError:
        print('PASS: changed non-prompt settings rejected')
    else:
        raise AssertionError('Failed to reject confounded comparison')
    print('PASS: invalid and zero-support conditions')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', choices=('original','challenge','both'), default='both')
    parser.add_argument('--baseline-version', default=BASELINE_VERSION)
    parser.add_argument('--candidate-version', default=CANDIDATE_VERSION)
    parser.add_argument('--baseline-run', type=Path, help='Explicit path; requires a single benchmark')
    parser.add_argument('--candidate-run', type=Path, help='Explicit path; requires a single benchmark')
    parser.add_argument('--reports', type=Path, default=LAB_DIR/'reports'/'lab07')
    parser.add_argument('--show', type=int, default=5)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.show < 0:
        parser.error('--show must be nonnegative')
    if args.benchmark == 'both' and (args.baseline_run or args.candidate_run):
        parser.error('Explicit run paths require one benchmark')
    if args.baseline_version == args.candidate_version:
        parser.error('Select different versions')
    benchmarks = ('original','challenge') if args.benchmark == 'both' else (args.benchmark,)
    for benchmark in benchmarks:
        suffix = '_challenge' if benchmark == 'challenge' else ''
        dataset = LAB_DIR/'benchmarks'/f'ticket_triage{suffix}'/'1.0.0'
        roots = LAB_DIR/'reports'/f'lab04{suffix}'
        compare(dataset, roots, args)
    print('\nDevelopment evidence only. Do not treat selected hard cases as production estimates.')
    print('Recorded settings match, but historical Lab 4 reports lack model digest and Ollama server version.')
    print('No inference calls. No held-out test split accessed.')


if __name__ == '__main__':
    main()
