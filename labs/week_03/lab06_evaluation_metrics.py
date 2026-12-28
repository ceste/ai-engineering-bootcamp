"""Week 3, Lab 6: evaluate saved single-attempt predictions without inference.

From the repo root:
    uv run python labs/week_03/lab06_evaluation_metrics.py
    uv run python labs/week_03/lab06_evaluation_metrics.py --challenge
    uv run python labs/week_03/lab06_evaluation_metrics.py --self-test

Only complete development runs matching the selected benchmark checksum and
case IDs are compared. No model calls, no held-out test data, no dependencies.
"""

import argparse
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


LAB_DIR = Path(__file__).resolve().parent
INVALID = '<invalid>'
LABELS = {
    'category': ('account', 'billing', 'other', 'technical'),
    'priority': ('low', 'medium', 'high'),
    'requires_human_escalation': (False, True),
}
FIELDS = tuple(LABELS)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()
            if line.strip()]


def unique_index(rows, field):
    output = {row[field]: row for row in rows}
    if len(output) != len(rows):
        raise ValueError(f'Duplicate {field}')
    return output


def divide(numerator, denominator):
    return numerator / denominator if denominator else None


def zero_divide(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def pct(value):
    return 'N/A' if value is None else f'{100 * value:.2f}%'


def label_name(value):
    return str(value).lower() if type(value) is bool else value


def valid_prediction(prediction):
    if not isinstance(prediction, dict) or set(prediction) != set(FIELDS):
        return False
    return all(type(prediction[field]) is type(labels[0]) and prediction[field] in labels
               for field, labels in LABELS.items())


@dataclass(frozen=True)
class Observation:
    case_id: str
    expected: dict
    # None explicitly represents a missing/unusable prediction, not a negative label.
    predicted: dict | None


def classification_metrics(expected, predicted, labels):
    """A reusable single-label evaluator. None is the abstention/invalid bucket.

    Every real reference occupies one matrix row. Missing predictions are false
    negatives of their reference class but no false positive of a real class.
    Macro includes every declared task class, with zero for undefined per-class
    precision/recall/F1 (the affected support/prediction counts are reported).
    """
    if len(expected) != len(predicted) or not expected:
        raise ValueError('Need equal, nonempty expected and predicted lists')
    columns = (*labels, INVALID)
    if len(set(labels)) != len(labels) or INVALID in labels or None in labels:
        raise ValueError('Labels must be unique and exclude reserved invalid labels')
    counts = {label: {col: 0 for col in columns} for label in labels}
    for truth, answer in zip(expected, predicted):
        if truth not in labels or (answer is not None and answer not in labels):
            raise ValueError(f'Unrecognized label: {truth!r}, {answer!r}')
        counts[truth][INVALID if answer is None else answer] += 1

    per_class = []
    for label in labels:
        tp = counts[label][label]
        fp = sum(counts[other][label] for other in labels if other != label)
        fn = sum(counts[label][col] for col in columns if col != label)
        support = tp + fn
        # Do not award a true negative for a missing prediction on another class.
        tn = sum(counts[other][col] for other in labels if other != label
                 for col in labels if col != label)
        invalid_other = sum(counts[other][INVALID] for other in labels if other != label)
        precision = zero_divide(tp, tp + fp)
        recall = zero_divide(tp, support)
        # Algebraically identical to harmonic mean of precision and recall.
        f1 = zero_divide(2 * tp, 2 * tp + fp + fn)
        per_class.append(dict(label=label_name(label), support=support,
                              predicted_count=tp + fp, tp=tp, fp=fp, fn=fn, tn=tn,
                              invalid_other=invalid_other,
                              precision=precision, recall=recall, f1=f1))

    total = len(expected)
    correct = sum(row['tp'] for row in per_class)
    valid = total - sum(counts[label][INVALID] for label in labels)
    tp, fp, fn = (sum(row[key] for row in per_class) for key in ('tp', 'fp', 'fn'))
    return {
        'total': total,
        'valid_predictions': valid,
        'correct': correct,
        'confirmed_correct_rate': correct / total,
        'conditional_accuracy': divide(correct, valid),
        'matrix': {'rows_expected': [label_name(x) for x in labels],
                   'columns_predicted': [label_name(x) for x in columns],
                   'counts': [[counts[label][col] for col in columns] for label in labels]},
        'per_class': per_class,
        'macro_f1': sum(row['f1'] for row in per_class) / len(labels),
        'macro_f1_supported': (sum(row['f1'] for row in per_class if row['support'])
                               / sum(row['support'] > 0 for row in per_class)),
        'unsupported_labels': [row['label'] for row in per_class if not row['support']],
        'weighted_f1': sum(row['support'] * row['f1'] for row in per_class) / total,
        'micro': {'tp': tp, 'fp': fp, 'fn': fn, 'precision': zero_divide(tp, tp + fp),
                  'recall': zero_divide(tp, tp + fn),
                  'f1': zero_divide(2 * tp, 2 * tp + fp + fn)},
    }


def evaluate(observations):
    metrics = {}
    for field, labels in LABELS.items():
        metrics[field] = classification_metrics(
            [row.expected[field] for row in observations],
            [row.predicted[field] if row.predicted is not None else None for row in observations],
            labels,
        )
    exact = sum(row.predicted is not None and row.predicted == row.expected
                for row in observations)
    total = len(observations)
    valid = sum(row.predicted is not None for row in observations)
    escalation = metrics['requires_human_escalation']['per_class'][1]
    return {
        'total': total, 'valid_predictions': valid,
        'prediction_coverage': valid / total,
        'invalid_or_missing_rate': (total - valid) / total,
        'exact_correct': exact, 'exact_confirmed_correct_rate': exact / total,
        'exact_conditional_accuracy': divide(exact, valid),
        'fields': metrics,
        'escalation': {
            'positive_support': escalation['support'],
            'tp': escalation['tp'], 'fp': escalation['fp'],
            'fn': escalation['fn'],
            'missed_due_to_invalid': sum(row.expected['requires_human_escalation'] and
                                         row.predicted is None for row in observations),
            'precision': divide(escalation['tp'], escalation['tp'] + escalation['fp']),
            'recall': divide(escalation['tp'], escalation['support']),
        },
    }


def load_benchmark(dataset):
    manifest = read_json(dataset / 'manifest.json')
    path = dataset / 'dev.jsonl'
    fingerprint = sha256(path)
    info = manifest['splits']['dev']
    if fingerprint != info['sha256']:
        raise ValueError('Development benchmark checksum mismatch')
    rows = unique_index(read_jsonl(path), 'id')
    if len(rows) != info['records']:
        raise ValueError('Development benchmark record count mismatch')
    routes = {case_id: row for case_id, row in rows.items()
              if row['reference']['application']['action'] == 'route'}
    if not routes or any(not valid_prediction(row['reference']['model_prediction'])
                         for row in routes.values()):
        raise ValueError('Invalid or empty routing references')
    return manifest, fingerprint, rows, routes


def inspect_run(path, manifest, fingerprint, rows, routes):
    """Fail closed for incomplete, mismatched, or duplicate records."""
    summary = read_json(path / 'summary.json')
    is_llm = (path / 'run_config.json').is_file()
    if is_llm:
        config = read_json(path / 'run_config.json')
        identity = (config['dataset_name'], config['dataset_version'], config['split'],
                    config['dataset_sha256'])
        if summary.get('run_config') != config or summary.get('run_complete') is not True:
            raise ValueError('Incomplete run or inconsistent run configuration')
        selected = config['selected_case_ids']
        if (len(selected) != len(set(selected)) or set(selected) != set(routes)
                or config['expected_route_cases'] != len(routes)
                or summary['selected_cases'] != len(routes)
                or summary['requests_completed_or_failed'] != len(routes)):
            raise ValueError('Not a complete expected-route run (e.g. smoke test)')
        expected_ids = routes
        method = config['format']
        if method not in ('prompt', 'json', 'schema'):
            raise ValueError(f'Unexpected generation mode: {method}')
        name = f"{config['model_tag']} | {method} | {config['prompt_version']}"
    else:
        config = summary['dataset']
        identity = (config['name'], config['version'], config['split'], config['sha256'])
        if summary['records'] != len(rows):
            raise ValueError('Incomplete baseline run')
        expected_ids = rows
        method = 'rule'
        name = 'rule-based'
    if identity != (manifest['name'], manifest['version'], 'dev', fingerprint):
        raise ValueError('Dataset identity or checksum does not match selected dev benchmark')
    result_path = path / 'case_results.jsonl'
    results = unique_index(read_jsonl(result_path), 'case_id')
    if set(results) != set(expected_ids):
        raise ValueError('Run case IDs do not match the required population')

    # Check embedded references against the authoritative versioned benchmark.
    observations = []
    syntax_count = 0
    for case_id, row in routes.items():
        record = results[case_id]
        target = row['reference']['model_prediction']
        if is_llm:
            if record['reference'] != target:
                raise ValueError(f'Reference mismatch: {case_id}')
            prediction = record['prediction']
            if type(record['schema_valid']) is not bool or type(record['syntax_valid']) is not bool:
                raise ValueError(f'Invalid stored validity flags: {case_id}')
            if record['schema_valid'] != (record['status'] == 'valid'):
                raise ValueError(f'Inconsistent output status: {case_id}')
            if record['schema_valid']:
                if not record['syntax_valid'] or not valid_prediction(prediction):
                    raise ValueError(f'Invalid recorded valid prediction: {case_id}')
            elif prediction is not None:
                raise ValueError(f'Rejected output must not have a prediction: {case_id}')
            syntax_count += record['syntax_valid']
        else:
            if record['reference'] != row['reference'] or record['expected_route'] is not True:
                raise ValueError(f'Reference mismatch: {case_id}')
            prediction = record['original_prediction']
            if prediction is not None and not valid_prediction(prediction):
                raise ValueError(f'Unexpected malformed baseline original prediction: {case_id}')
        observations.append(Observation(case_id, target, prediction))

    scores = evaluate(observations)
    scores.update({'name': name, 'method': method, 'source_run': str(path),
                   'case_results_sha256': sha256(result_path),
                   'source_summary_sha256': sha256(path / 'summary.json'),
                   'annotation_status': manifest.get('annotation_status', 'unknown'),
                   'syntax_validity_rate': syntax_count / len(routes) if is_llm else None,
                   'schema_validity_rate': scores['prediction_coverage'] if is_llm else None,
                   'run_config': config})
    if is_llm:
        if (summary['schema_valid_count'] != scores['valid_predictions']
                or summary['syntax_valid_count'] != syntax_count):
            raise ValueError('Recomputed validity disagrees with saved summary')
        for field in (*FIELDS, 'exact'):
            correct = scores['exact_correct'] if field == 'exact' else scores['fields'][field]['correct']
            if summary['prediction_metrics'][field]['correct'] != correct:
                raise ValueError(f'Recomputed correctness disagrees with saved summary: {field}')
    else:
        for field in (*FIELDS, 'exact'):
            correct = scores['exact_correct'] if field == 'exact' else scores['fields'][field]['correct']
            if summary['rule_classifier'][field]['correct'] != correct:
                raise ValueError(f'Recomputed correctness disagrees with baseline summary: {field}')
        # Include full application evaluation as a separately labeled population.
        scores['rule_application'] = {
            'records': summary['records'],
            'successes': summary['application_successes'],
            'success_rate': summary['application_success_rate'],
            'deferral_successes': summary['deferral_successes'],
            'expected_deferrals': summary['expected_deferrals'],
        }
        scores['majority_category_baseline'] = summary['majority_baseline']
    return scores


def auto_select(roots, *benchmark):
    selected = {}
    for root in roots:
        if not root.is_dir():
            continue
        # Run IDs generated by Labs 3 and 4 sort chronologically within each method.
        for path in sorted(root.iterdir(), reverse=True):
            if not path.is_dir() or not path.name.startswith('dev_'):
                continue
            try:
                score = inspect_run(path, *benchmark)
            except (OSError, KeyError, TypeError, ValueError) as exc:
                print(f'SKIP {path.name}: {exc}')
                continue
            method = score['method']
            if method not in selected:
                selected[method] = score
    return [selected[key] for key in ('rule', 'prompt', 'json', 'schema') if key in selected]


def print_field(field, score):
    matrix = score['matrix']
    print(f'\n{field}: confusion matrix (rows=expected, columns=predicted)')
    columns = matrix['columns_predicted']
    width = max(10, max(map(len, columns)) + 1)
    print(f"{'expected':>{width}}" + ''.join(f'{label:>{width}}' for label in columns))
    for label, counts in zip(matrix['rows_expected'], matrix['counts']):
        print(f'{label:>{width}}' + ''.join(f'{count:>{width}}' for count in counts))
    print(f"{'class':<12}{'support':>8}{'TP':>5}{'FP':>5}{'FN':>5}{'precision':>12}{'recall':>12}{'F1':>12}")
    for row in score['per_class']:
        print(f"{row['label']:<12}{row['support']:>8}{row['tp']:>5}{row['fp']:>5}{row['fn']:>5}"
              f"{pct(row['precision']):>12}{pct(row['recall']):>12}{pct(row['f1']):>12}")
    print(f"Accuracy (all): {pct(score['confirmed_correct_rate'])} | valid only: {pct(score['conditional_accuracy'])}")
    print(f"Macro F1: {pct(score['macro_f1'])} | micro F1: {pct(score['micro']['f1'])} | weighted F1: {pct(score['weighted_f1'])}")
    print(f"Micro precision: {pct(score['micro']['precision'])} | micro recall: {pct(score['micro']['recall'])}")
    if score['unsupported_labels']:
        print(f"Zero-support classes: {', '.join(score['unsupported_labels'])}; " 
              f"supported-class macro F1: {pct(score['macro_f1_supported'])} (diagnostic only)")


def print_run(score):
    print(f"\n=== {score['name']} ===")
    print('Source:', score['source_run'])
    print(f"Prediction coverage: {score['valid_predictions']}/{score['total']} ({pct(score['prediction_coverage'])})")
    print(f"Syntax validity: {pct(score['syntax_validity_rate'])} | schema validity: {pct(score['schema_validity_rate'])}")
    print(f"Invalid/missing: {pct(score['invalid_or_missing_rate'])}")
    for field, result in score['fields'].items():
        print_field(field, result)
    escalation = score['escalation']
    print(f"\nEscalation positive class: TP={escalation['tp']}, FP={escalation['fp']}, FN={escalation['fn']}")
    print(f"Precision: {pct(escalation['precision'])} | recall: {pct(escalation['recall'])} | missed due to invalid: {escalation['missed_due_to_invalid']}")
    print(f"Exact match: {score['exact_correct']}/{score['total']} ({pct(score['exact_confirmed_correct_rate'])}); valid-only: {pct(score['exact_conditional_accuracy'])}")
    if 'rule_application' in score:
        app = score['rule_application']
        print(f"Rule-only full application (different scope): {app['successes']}/{app['records']} ({pct(app['success_rate'])}); expected deferrals {app['deferral_successes']}/{app['expected_deferrals']}")
        print('Majority category baseline:', pct(score['majority_category_baseline']['category_accuracy']))


def print_comparison(scores):
    print('\n=== Same-case prediction comparison (all expected routes) ===')
    print(f"{'Method':<38}{'N':>4}{'Coverage':>10}{'Category':>10}{'Cat F1*':>10}{'Priority':>10}{'Esc.rec':>10}{'Exact':>10}")
    for score in scores:
        fields = score['fields']
        print(f"{score['name']:<38}{score['total']:>4}{pct(score['prediction_coverage']):>10}"
              f"{pct(fields['category']['confirmed_correct_rate']):>10}{pct(fields['category']['macro_f1']):>10}"
              f"{pct(fields['priority']['confirmed_correct_rate']):>10}{pct(score['escalation']['recall']):>10}"
              f"{pct(score['exact_confirmed_correct_rate']):>10}")
    print('*Macro F1. Category, priority and exact use all expected-route cases.')
    configs = [score['run_config'] for score in scores if score['method'] != 'rule']
    keys = ('model_tag', 'prompt_sha256', 'config_sha256', 'schema_sha256', 'temperature',
            'top_p', 'max_tokens', 'num_ctx', 'thinking', 'timeout', 'max_retries')
    differences = [key for key in keys if len({repr(config.get(key)) for config in configs}) > 1]
    if differences:
        print('WARNING: LLM settings differ beyond formatting:', ', '.join(differences))
    print('Missing predictions count as FN for the reference class, not as a negative prediction.')
    print('Micro F1 need not equal accuracy when invalid predictions exist. Undefined class metrics = 0 for F1 aggregation.')
    print('Development reference agreement is not a production performance estimate.')
    return differences


def self_test():
    # Four reference cases: A,A,B,B; predictions: A,B,B,invalid.
    result = classification_metrics(['A', 'A', 'B', 'B'], ['A', 'B', 'B', None], ('A', 'B'))
    assert result['matrix']['counts'] == [[1, 1, 0], [0, 1, 1]]
    assert result['correct'] == 2 and result['valid_predictions'] == 3
    a, b = result['per_class']
    assert (a['tp'], a['fp'], a['fn']) == (1, 0, 1)
    assert (b['tp'], b['fp'], b['fn']) == (1, 1, 1)
    assert abs(result['macro_f1'] - (2/3 + 1/2)/2) < 1e-12
    assert abs(result['weighted_f1'] - result['macro_f1']) < 1e-12
    assert abs(result['micro']['precision'] - 2/3) < 1e-12
    assert abs(result['micro']['recall'] - 1/2) < 1e-12
    assert abs(result['micro']['f1'] - 4/7) < 1e-12
    print('PASS: hand-calculated confusion matrix, macro/micro/weighted F1 and invalid bucket')
    result = classification_metrics(['A', 'A', 'B'], ['A', 'A', 'A'], ('A', 'B'))
    assert abs(result['weighted_f1'] - (2/3)*0.8) < 1e-12
    assert result['macro_f1'] == 0.4 and result['micro']['f1'] == 2/3
    print('PASS: imbalanced classes and unavailable precision for B')
    result = classification_metrics([True, False], [None, None], (False, True))
    assert result['conditional_accuracy'] is None and result['confirmed_correct_rate'] == 0
    assert result['matrix']['counts'] == [[0, 0, 1], [0, 0, 1]]
    assert result['micro']['f1'] == 0
    assert result['per_class'][1]['tn'] == 0 and result['per_class'][1]['invalid_other'] == 1
    result = classification_metrics(['A', 'A'], ['A', 'A'], ('A', 'B'))
    assert result['macro_f1'] == 0.5 and result['macro_f1_supported'] == 1.0
    print('PASS: all invalid, no artificial true negatives; fixed taxonomy vs supported macro')
    assert not valid_prediction({'category': 'billing', 'priority': 'low', 'requires_human_escalation': 0})
    print('PASS: strict boolean contract')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--challenge', action='store_true', help='Use the separate Lab 4B challenge benchmark')
    parser.add_argument('--dataset', type=Path, help='Override dataset directory')
    parser.add_argument('--run', action='append', type=Path, help='Specify exact saved run directory; repeat to compare')
    parser.add_argument('--reports', type=Path, default=LAB_DIR / 'reports' / 'lab06')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    dataset = args.dataset or LAB_DIR / 'benchmarks' / ('ticket_triage_challenge' if args.challenge else 'ticket_triage') / '1.0.0'
    benchmark = load_benchmark(dataset)
    manifest, fingerprint, rows, routes = benchmark
    print(f"Benchmark: {manifest['name']} v{manifest['version']} | dev | references={manifest.get('annotation_status', 'unknown')}")
    print(f'Expected routes: {len(routes)}/{len(rows)}; deferrals are excluded from standalone prediction metrics.')
    print('No LLM calls. No held-out test access.')
    if args.run:
        scores = [inspect_run(path, *benchmark) for path in args.run]
    else:
        roots = [LAB_DIR / 'reports' / 'lab04_challenge'] if args.challenge else [LAB_DIR / 'reports' / 'lab03', LAB_DIR / 'reports' / 'lab04']
        scores = auto_select(roots, *benchmark)
    if not scores:
        parser.error('No matching complete dev runs found. Run Lab 3/4 without --limit or provide --run PATH.')
    if len(scores) == 1:
        print('Only one eligible run found; no paired method comparison is available.')
    for score in scores:
        print_run(score)
    differences = print_comparison(scores)
    output = args.reports / f"{manifest['name']}_dev_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
    output.mkdir(parents=True, exist_ok=False)
    report = {'dataset': {'name': manifest['name'], 'version': manifest['version'],
                          'split': 'dev', 'sha256': fingerprint,
                          'annotation_status': manifest.get('annotation_status', 'unknown')},
              'expected_route_cases': len(routes), 'total_cases': len(rows),
              'method': 'missing_as_reference_fn_real_labels_only',
              'comparison_settings_differ': differences,
              'evaluator_sha256': sha256(Path(__file__)), 'runs': scores}
    (output / 'summary.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('\nSaved:', output / 'summary.json')


if __name__ == '__main__':
    main()
