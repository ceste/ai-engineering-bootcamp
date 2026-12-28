"""Week 3, Lab 8: slice analysis, error taxonomy and paraphrase consistency.

Run from the repository root after Lab 7:
    uv run python labs/week_03/lab08_slice_error_analysis.py --self-test
    uv run python labs/week_03/lab08_slice_error_analysis.py

Uses saved development predictions; no new inference or test-split access.
"""
import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from lab06_evaluation_metrics import (
    FIELDS, Observation, evaluate, inspect_run, load_benchmark, pct,
    read_json, read_jsonl, sha256, unique_index, valid_prediction,
)
from lab07_compare_prompts import check_controls, comparison_metrics, pair_cases

LAB_DIR = Path(__file__).resolve().parent
PRIORITY_RANK = {'low': 0, 'medium': 1, 'high': 2}
CRITICAL_FLAGS = frozenset({
    'critical_missing_prediction', 'high_priority_missed', 'escalation_missed',
    'critical_wrong_category', 'high_without_escalation',
})
SMALL_N = 5
SMALL_GROUP_N = 3


def group_by(cases, key):
    result = defaultdict(list)
    for case in cases:
        value = key(case)
        if value is None:
            value = '<missing>'
        if type(value) is bool:
            value = str(value).lower()
        result[str(value)].append(case)
    return dict(sorted(result.items()))


def load_comparison(dataset, report_dir):
    """Validate the exact Lab 7 comparison and regenerate its paired rows."""
    comparison = read_json(report_dir / 'summary.json')
    if comparison.get('comparison') != 'paired_development_prompt_comparison':
        raise ValueError('Expected a Lab 7 paired development report')
    benchmark = load_benchmark(dataset)
    manifest, fingerprint, rows, routes = benchmark
    saved = comparison['dataset']
    identity = (saved['name'], saved['version'], saved['split'], saved['sha256'])
    if identity != (manifest['name'], manifest['version'], 'dev', fingerprint):
        raise ValueError('Comparison dataset identity/checksum mismatch')

    records = {}
    configs = {}
    for role in ('baseline', 'candidate'):
        source = comparison[role]
        path = Path(source['path'])
        case_path = path / 'case_results.jsonl'
        if sha256(case_path) != source['results_sha256']:
            raise ValueError(f'{role}: case results changed after Lab 7')
        inspect_run(path, *benchmark)
        cfg = read_json(path / 'run_config.json')
        if cfg != source['config']:
            raise ValueError(f'{role}: configuration changed after Lab 7')
        configs[role] = cfg
        records[role] = unique_index(read_jsonl(case_path), 'case_id')
    check_controls(configs['baseline'], configs['candidate'])
    cases = pair_cases(routes, records['baseline'], records['candidate'])
    if cases != read_jsonl(report_dir / 'paired_cases.jsonl'):
        raise ValueError('Saved paired rows disagree with source runs')
    if comparison_metrics(cases) != comparison['paired_metrics']:
        raise ValueError('Saved paired metrics disagree with source runs')
    return manifest, fingerprint, comparison, cases


def classify_errors(expected, prediction):
    """Observable output mismatches, NOT inferred model reasoning.

    Multi-label taxonomy: one case may have multiple diagnostic tags.
    Missing outputs count as failures of required critical decisions but are
    not fabricated low priorities, negative escalations or category predictions.
    """
    flags = set()
    critical_ref = expected['priority'] == 'high' or expected['requires_human_escalation']
    if prediction is None:
        flags.add('invalid_or_missing_prediction')
        if critical_ref:
            flags.add('critical_missing_prediction')
        if expected['priority'] == 'high':
            flags.add('high_priority_missed')
        if expected['requires_human_escalation']:
            flags.add('escalation_missed')
        return sorted(flags)
    if not valid_prediction(prediction):
        raise ValueError('Only strictly valid predictions or None allowed')
    if prediction['category'] != expected['category']:
        flags.add('wrong_category')
        if critical_ref:
            flags.add('critical_wrong_category')
    pri_difference = PRIORITY_RANK[prediction['priority']] - PRIORITY_RANK[expected['priority']]
    if pri_difference < 0:
        flags.add('priority_underestimated')
        if expected['priority'] == 'high':
            flags.add('high_priority_missed')
    elif pri_difference > 0:
        flags.add('priority_overestimated')
    if expected['requires_human_escalation'] and not prediction['requires_human_escalation']:
        flags.add('escalation_missed')
    elif not expected['requires_human_escalation'] and prediction['requires_human_escalation']:
        flags.add('unnecessary_escalation')
    if prediction['priority'] == 'high' and not prediction['requires_human_escalation']:
        flags.add('high_without_escalation')
    return sorted(flags)


def annotate_cases(cases):
    output = []
    for case in cases:
        old = set(classify_errors(case['expected'], case['baseline_prediction']))
        new = set(classify_errors(case['expected'], case['candidate_prediction']))
        output.append({
            **case, 'baseline_errors': sorted(old), 'candidate_errors': sorted(new),
            'fixed_errors': sorted(old - new), 'new_errors': sorted(new - old),
            'persistent_errors': sorted(old & new),
            'baseline_critical_errors': sorted(old & CRITICAL_FLAGS),
            'candidate_critical_errors': sorted(new & CRITICAL_FLAGS),
            'new_critical_errors': sorted((new - old) & CRITICAL_FLAGS),
            'persistent_critical_errors': sorted(old & new & CRITICAL_FLAGS),
        })
    return output


def summarize_slice(cases):
    if not cases:
        raise ValueError('Cannot score an empty slice')
    groups = {case['metadata']['scenario_group'] for case in cases}
    paired = comparison_metrics(cases)
    scores = {
        role: evaluate([Observation(case['case_id'], case['expected'],
                                    case[f'{role}_prediction']) for case in cases])
        for role in ('baseline', 'candidate')
    }
    return {
        'n': len(cases), 'scenario_groups': len(groups),
        'small_sample': len(cases) < SMALL_N or len(groups) < SMALL_GROUP_N,
        'paired': paired,
        'baseline': scores['baseline'], 'candidate': scores['candidate'],
        'candidate_critical_case_count': sum(bool(case['candidate_critical_errors']) for case in cases),
        'new_critical_case_count': sum(bool(case['new_critical_errors']) for case in cases),
    }


def build_slices(cases):
    dimensions = {
        'language_style': lambda r: r['metadata'].get('language_style'),
        'reference_category': lambda r: r['expected']['category'],
        'reference_priority': lambda r: r['expected']['priority'],
        'reference_escalation': lambda r: r['expected']['requires_human_escalation'],
        'test_type': lambda r: r['metadata'].get('test_type'),
        'difficulty': lambda r: r['metadata'].get('difficulty'),
    }
    if any('challenge_origin' in r['metadata'] for r in cases):
        dimensions['challenge_origin'] = lambda r: r['metadata'].get('challenge_origin')
    return {
        dim: {label: summarize_slice(group) for label, group in group_by(cases, key).items()}
        for dim, key in dimensions.items()
    }


def print_slices(slices):
    for dimension, values in slices.items():
        print(f'\n--- Slice: {dimension} ---')
        print(f"{'Slice':<24}{'N':>4}{'Grp':>5}{'Base':>9}{'Cand':>9}{'Delta pp':>10}"
              f"{'Cat.acc':>10}{'Pri.acc':>10}{'High R':>10}{'Esc R':>10}{'Crit':>6}")
        for label, row in values.items():
            pair = row['paired']
            exact = pair['exact']
            high = pair['high_priority_recall']
            esc = pair['escalation_recall']
            high_text = f"{high['candidate_correct']}/{high['n']}" if high['n'] else 'N/A'
            esc_text = f"{esc['candidate_correct']}/{esc['n']}" if esc['n'] else 'N/A'
            mark = '*' if row['small_sample'] else ''
            print(f"{label+mark:<24}{row['n']:>4}{row['scenario_groups']:>5}"
                  f"{pct(exact['baseline_rate']):>9}{pct(exact['candidate_rate']):>9}"
                  f"{exact['delta_percentage_points']:>+10.2f}"
                  f"{pct(pair['category']['candidate_rate']):>10}"
                  f"{pct(pair['priority']['candidate_rate']):>10}"
                  f"{high_text:>10}{esc_text:>10}{row['candidate_critical_case_count']:>6}")
    print('\nBase/Cand = exact match on ALL cases in each slice; Cat.acc/Pri.acc = candidate accuracy.')
    print('High R / Esc R = candidate correct/required; Crit = distinct cases with a critical flag.')
    print(f'* Descriptive low-support slice (<{SMALL_N} cases OR <{SMALL_GROUP_N} groups).')
    print('N/A means zero eligible references, not zero recall. Slices overlap; never sum across dimensions.')


def consistency_result(group, role):
    predictions = [case[f'{role}_prediction'] for case in group]
    reference = group[0]['expected']
    valid = all(pred is not None for pred in predictions)
    identical = valid and all(pred == predictions[0] for pred in predictions)
    correct = sum(pred == reference for pred in predictions)
    if not valid:
        state = 'invalid_present'
    elif identical:
        state = 'consistent_correct' if correct == len(group) else 'consistent_wrong'
    else:
        state = 'mixed_predictions'
    return {
        'status': state, 'valid_and_identical': identical,
        'all_correct': correct == len(group), 'exact_correct': correct,
        'field_consistency': {
            field: valid and len({pred[field] for pred in predictions}) == 1 for field in FIELDS
        },
    }


def paraphrase_consistency(cases):
    """Analyze only group pairs with equivalent references and distinct styles."""
    groups = group_by(cases, lambda r: r['metadata']['scenario_group'])
    eligible = []
    skipped = Counter()
    for name, group in groups.items():
        styles = {case['metadata'].get('language_style') for case in group}
        if len(group) < 2 or len(styles) < 2:
            skipped['no_multiple_language_styles'] += 1
            continue
        if None in styles or len(styles) != len(group):
            skipped['missing_or_repeated_style'] += 1
            continue
        if any(case['expected'] != group[0]['expected'] for case in group[1:]):
            skipped['non_equivalent_reference'] += 1
            continue
        eligible.append({
            'scenario_group': name, 'n': len(group), 'styles': sorted(styles),
            'expected': group[0]['expected'], 'case_ids': [case['case_id'] for case in group],
            'baseline': consistency_result(group, 'baseline'),
            'candidate': consistency_result(group, 'candidate'),
        })
    summary = {
        'eligible_groups': len(eligible), 'excluded_groups': dict(skipped),
        'groups': eligible,
    }
    for role in ('baseline', 'candidate'):
        counts = Counter(group[role]['status'] for group in eligible)
        summary[role] = {status: counts[status] for status in
                         ('consistent_correct', 'consistent_wrong', 'mixed_predictions', 'invalid_present')}
    return summary


def print_consistency(summary):
    count = summary['eligible_groups']
    print(f'\n--- Paraphrase consistency: {count} eligible scenario groups ---')
    print('Only groups with >=2 distinct language styles and identical expected outputs are evaluated.')
    if summary['excluded_groups']:
        print('Excluded:', summary['excluded_groups'])
    if not count:
        print('N/A: no comparable multi-language groups.')
        return
    print(f"{'Scenario group':<30}{'N':>3}{'Baseline':>23}{'Candidate':>23}{'Cand correct':>15}")
    for group in summary['groups']:
        print(f"{group['scenario_group']:<30}{group['n']:>3}{group['baseline']['status']:>23}"
              f"{group['candidate']['status']:>23}{group['candidate']['exact_correct']:>9}/{group['n']}")
    print('Baseline:', summary['baseline'])
    print('Candidate:', summary['candidate'])
    print('Consistent wrong means all variants produce the same incorrect answer.')


def error_summary(cases):
    baseline = Counter(flag for case in cases for flag in case['baseline_errors'])
    candidate = Counter(flag for case in cases for flag in case['candidate_errors'])
    added = Counter(flag for case in cases for flag in case['new_errors'])
    fixed = Counter(flag for case in cases for flag in case['fixed_errors'])
    flags = sorted(set(baseline) | set(candidate))
    return {
        'table': [{'error': flag, 'baseline': baseline[flag], 'candidate': candidate[flag],
                   'fixed': fixed[flag], 'introduced': added[flag]} for flag in flags],
        'baseline_error_cases': sum(bool(case['baseline_errors']) for case in cases),
        'candidate_error_cases': sum(bool(case['candidate_errors']) for case in cases),
        'baseline_critical_cases': sum(bool(case['baseline_critical_errors']) for case in cases),
        'candidate_critical_cases': sum(bool(case['candidate_critical_errors']) for case in cases),
        'new_critical_case_ids': [case['case_id'] for case in cases if case['new_critical_errors']],
        'persistent_critical_case_ids': [case['case_id'] for case in cases if case['persistent_critical_errors']],
    }


def print_errors(summary, cases, show):
    print('\n--- Error taxonomy (multi-label; counts can overlap) ---')
    print(f"{'Observable error':<33}{'Base':>6}{'Cand':>6}{'Fixed':>7}{'New':>6}")
    for row in summary['table']:
        print(f"{row['error']:<33}{row['baseline']:>6}{row['candidate']:>6}"
              f"{row['fixed']:>7}{row['introduced']:>6}")
    print(f"Distinct cases with any error: {summary['baseline_error_cases']} -> {summary['candidate_error_cases']}")
    print(f"Distinct cases with critical error: {summary['baseline_critical_cases']} -> {summary['candidate_critical_cases']}")
    print('New critical flag case IDs:', summary['new_critical_case_ids'])
    print('Persistent critical flag case IDs:', summary['persistent_critical_case_ids'])
    print('\n--- Candidate critical failures (all cases, including persistent) ---')
    for case in cases:
        if not case['candidate_critical_errors']:
            continue
        print(f"  {case['case_id']} | {case['metadata']['language_style']}")
        print(f"    Text: {case['input']['description']}")
        print(f"    Expected: {case['expected']}")
        print(f"    Baseline: {case['baseline_prediction']}")
        print(f"    Candidate: {case['candidate_prediction']}")
        print(f"    Critical flags: {case['candidate_critical_errors']}")
        if case['new_critical_errors']:
            print(f"    NEW critical flags: {case['new_critical_errors']}")
    noncritical = [case for case in cases if case['candidate_errors'] and not case['candidate_critical_errors']]
    print(f'\n--- Examples of other candidate failures ({len(noncritical)} cases) ---')
    for case in noncritical[:show]:
        print(f"  {case['case_id']} | {case['metadata']['language_style']} | {case['candidate_errors']}")
        print(f"    Text: {case['input']['description']}")
        print(f"    Expected: {case['expected']}; candidate: {case['candidate_prediction']}")


def analyze(dataset, source_dir, reports, show):
    manifest, fingerprint, comparison, raw_cases = load_comparison(dataset, source_dir)
    cases = annotate_cases(raw_cases)
    slices = build_slices(cases)
    consistency = paraphrase_consistency(cases)
    errors = error_summary(cases)
    print(f"\n=== {manifest['name']} v{manifest['version']} | dev | {len(cases)} expected routes ===")
    print('Lab 7 report:', source_dir)
    print('Prompts:', comparison['baseline']['config']['prompt_version'],
          '->', comparison['candidate']['config']['prompt_version'])
    print('Reference status:', manifest.get('annotation_status', 'unknown'))
    print_slices(slices)
    print_consistency(consistency)
    print_errors(errors, cases, show)
    output = reports / f"{manifest['name']}_dev_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
    output.mkdir(parents=True, exist_ok=False)
    report = {
        'dataset': {'name': manifest['name'], 'version': manifest['version'], 'split': 'dev',
                    'sha256': fingerprint, 'annotation_status': manifest.get('annotation_status', 'unknown')},
        'source_comparison': str(source_dir),
        'source_comparison_sha256': sha256(source_dir / 'summary.json'),
        'source_paired_cases_sha256': sha256(source_dir / 'paired_cases.jsonl'),
        'baseline': comparison['baseline']['config'],
        'candidate': comparison['candidate']['config'],
        'evaluator_sha256': sha256(Path(__file__)),
        'metrics_engine_sha256': sha256(Path(__file__).with_name('lab06_evaluation_metrics.py')),
        'paired_engine_sha256': sha256(Path(__file__).with_name('lab07_compare_prompts.py')),
        'overall': summarize_slice(cases),
        'slices': slices,
        'paraphrase_consistency': consistency,
        'error_summary': errors,
        'critical_flags': sorted(CRITICAL_FLAGS),
        'small_sample_rule': {'n_below': SMALL_N, 'scenario_groups_below': SMALL_GROUP_N},
        'limitations': [
            'Development references remain provisional. Errors are reference disagreements, not independently confirmed mistakes.',
            'Groups contain related variants; case-level observations are not independent.',
            'Challenge cases overlap the original benchmark; datasets are analyzed separately.',
            'Taxonomy describes outputs, not causal model reasoning. All results are descriptive.',
            'Model digest and Ollama server version absent from historical Lab 4 reports.',
        ],
    }
    (output / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    with (output / 'case_errors.jsonl').open('w', encoding='utf-8') as stream:
        for case in cases:
            stream.write(json.dumps(case, ensure_ascii=False) + '\n')
    print(f'\nSaved: {output}')
    return report


def self_test():
    high = {'category': 'billing', 'priority': 'high', 'requires_human_escalation': True}
    low = {'category': 'billing', 'priority': 'low', 'requires_human_escalation': False}
    assert set(classify_errors(high, None)) == {
        'invalid_or_missing_prediction', 'critical_missing_prediction',
        'high_priority_missed', 'escalation_missed'}
    assert set(classify_errors(high, low)) == {'priority_underestimated', 'high_priority_missed', 'escalation_missed'}
    assert set(classify_errors(high, {**high, 'category': 'technical'})) == {'wrong_category', 'critical_wrong_category'}
    assert classify_errors(low, low) == []
    print('PASS: missing predictions, severity and critical routing taxonomy')

    wrong = {**high, 'category': 'technical'}
    routes = {}
    baseline, candidate = {}, {}
    def record(pred):
        return {'prediction': pred, 'schema_valid': pred is not None,
                'status': 'valid' if pred is not None else 'schema_error'}
    for i, (target, old, new, group) in enumerate([
        (high, high, wrong, 'g1'), (high, high, wrong, 'g1'),
        (low, high, low, 'g2'), (low, None, low, 'g2'),
        (low, low, low, 'singleton')]):
        case_id = str(i)
        routes[case_id] = {'reference': {'model_prediction': target}, 'input': {'description': 'test'},
                           'metadata': {'scenario_group': group, 'language_style': f'style{i}',
                                        'test_type': 'normal', 'difficulty': 'easy'}}
        baseline[case_id] = record(old)
        candidate[case_id] = record(new)
    cases = annotate_cases(pair_cases(routes, baseline, candidate))
    summary = error_summary(cases)
    assert summary['new_critical_case_ids'] == ['0','1']
    assert summary['candidate_critical_cases'] == 2
    slices = build_slices(cases)
    assert slices['reference_priority']['low']['paired']['high_priority_recall']['candidate_rate'] is None
    assert slices['reference_priority']['high']['paired']['exact']['candidate_rate'] == 0
    assert slices['reference_priority']['low']['paired']['exact']['candidate_rate'] == 1
    assert slices['reference_priority']['low']['small_sample']
    group_result = paraphrase_consistency(cases)
    assert group_result['eligible_groups'] == 2
    assert group_result['candidate']['consistent_wrong'] == 1
    assert group_result['candidate']['consistent_correct'] == 1
    assert group_result['baseline']['invalid_present'] == 1
    print('PASS: slice support, zero-positive recall, and new critical regressions')
    print('PASS: consistent-but-wrong distinguished from consistent-and-correct')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', choices=('original','challenge','both'), default='both')
    parser.add_argument('--comparison', type=Path, help='Explicit Lab 7 report directory; single benchmark only')
    parser.add_argument('--reports', type=Path, default=LAB_DIR/'reports'/'lab08')
    parser.add_argument('--show', type=int, default=4)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.show < 0:
        parser.error('--show must be nonnegative')
    if args.comparison and args.benchmark == 'both':
        parser.error('--comparison requires one benchmark')
    benchmarks = ('original','challenge') if args.benchmark == 'both' else (args.benchmark,)
    for benchmark in benchmarks:
        name = 'ticket_triage_challenge' if benchmark == 'challenge' else 'ticket_triage'
        dataset = LAB_DIR/'benchmarks'/name/'1.0.0'
        if args.comparison:
            source = args.comparison
        else:
            paths = sorted((LAB_DIR/'reports'/'lab07').glob(f'{name}_dev_*'), reverse=True)
            paths = [path for path in paths if (path/'summary.json').is_file() and (path/'paired_cases.jsonl').is_file()]
            if not paths:
                parser.error(f'No Lab 7 report found for {name}; run Lab 7 first')
            source = paths[0]
        analyze(dataset, source, args.reports, args.show)
    print('\nDescriptive development diagnostics only. No inference or held-out test access.')


if __name__ == '__main__':
    main()
