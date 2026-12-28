"""Week 3, Lab 9: paired end-to-end ticket application evaluation.

Run from the repo root with PYTHONPATH=projects/ticket_triage/src:
    uv run python labs/week_03/lab09_evaluation_runner.py --self-test
    uv run python labs/week_03/lab09_evaluation_runner.py

Both prompts use the actual Week 1 TicketClassifier with identical settings.
Dev and challenge are evaluated separately. Validation is explicitly selectable.
The original test split is never read. Gate failure exits 2, interruption 130.
"""
import argparse
import hashlib
import json
import math
import statistics
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import requests
from pydantic import ValidationError

from ticket_triage import classifier as classifier_module, policies, schemas, ollama_client
from ticket_triage.classifier import TicketClassifier
from ticket_triage.ollama_client import OllamaClient, Reply
from ticket_triage.schemas import ModelPrediction, TicketContext, TicketInput

from lab03_rule_based_baseline import load_split
from lab04_structured_generation import reject_non_json_constant
from lab06_evaluation_metrics import Observation, classification_metrics, evaluate, pct, sha256
from lab07_compare_prompts import transition
from lab08_slice_error_analysis import classify_errors, CRITICAL_FLAGS

LAB_DIR = Path(__file__).resolve().parent
DEFAULT_POLICY = LAB_DIR/'lab09_acceptance_policy.json'
POLICY_RATES = (
    'minimum_first_attempt_schema_validity', 'minimum_post_retry_prediction_coverage',
    'minimum_strict_application_success', 'minimum_final_route_high_priority_recall',
    'minimum_operational_escalation_recall', 'minimum_expected_deferral_success',
)
POLICY_COUNTS = ('minimum_high_priority_route_support', 'minimum_operational_escalation_support',
                 'maximum_new_critical_cases', 'maximum_execution_or_trace_errors')
CRITICAL = frozenset(CRITICAL_FLAGS) | {'expected_deferral_failed', 'critical_operational_escalation_missed'}
ROLES = ('baseline', 'candidate')


def digest_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def read_policy(path):
    policy = json.loads(path.read_text(encoding='utf-8'))
    for key in POLICY_RATES:
        if type(policy[key]) not in (int, float) or not 0 <= policy[key] <= 1:
            raise ValueError(f'Invalid rate: {key}')
    for key in POLICY_COUNTS:
        if type(policy[key]) is not int or policy[key] < 0:
            raise ValueError(f'Invalid nonnegative integer: {key}')
    for key in POLICY_COUNTS[:2]:
        if policy[key] == 0:
            raise ValueError(f'Support minimum must be positive: {key}')
    latency = policy['maximum_p95_expected_route_latency_seconds']
    if type(latency) not in (int, float) or not math.isfinite(latency) or latency <= 0:
        raise ValueError('Latency limit must be finite and positive')
    if not isinstance(policy['policy_version'], str):
        raise ValueError('Missing policy version')
    return policy


def rate(n, d):
    return n/d if d else None


def p95(values):
    # Nearest-rank empirical percentile. No interpolation or asymptotic claims.
    return sorted(values)[math.ceil(.95*len(values))-1] if values else None


def trace_reply(raw):
    """Validate syntax and the exact contract used by the live classifier."""
    try:
        json.loads(raw, parse_constant=reject_non_json_constant)
        syntax_valid = True
    except (ValueError, TypeError):
        syntax_valid = False
    try:
        pred = ModelPrediction.model_validate_json(raw).model_dump(mode='json')
    except ValidationError as exc:
        return {'syntax_valid': syntax_valid, 'schema_valid': False,
                'prediction': None, 'validation_errors': [e['type'] for e in exc.errors()]}
    return {'syntax_valid': syntax_valid, 'schema_valid': True,
            'prediction': pred, 'validation_errors': []}


class InstrumentedClient:
    """Record the actual client calls without altering replies or exceptions."""
    def __init__(self, inner):
        if inner.max_retries != 0:
            raise ValueError('Application owns retries; disable client retries')
        self.inner = inner
        self.max_retries = inner.max_retries
        self.trace = []

    def chat(self, messages, **kwargs):
        row = {'attempt': len(self.trace)+1, 'max_tokens': kwargs.get('max_tokens'),
               'schema_requested': isinstance(kwargs.get('response_format'), dict),
               'corrective_instruction': 'The previous response failed validation.' in messages[0]['content'],
               'raw_output': None, 'generated_tokens': None, 'syntax_valid': False,
               'schema_valid': False, 'prediction': None}
        self.trace.append(row)
        started = time.perf_counter()
        try:
            reply = self.inner.chat(messages, **kwargs)
        except Exception as exc:
            row['outcome'] = type(exc).__name__
            row['error'] = str(exc)
            raise
        else:
            row['outcome'] = 'response'
            row['raw_output'] = reply.text
            row['generated_tokens'] = reply.generated_tokens
            row.update(trace_reply(reply.text))
            return reply
        finally:
            row['elapsed_seconds'] = time.perf_counter()-started


def action_of(actual):
    if actual is None:
        return 'error'
    if actual.get('final_prediction') is not None:
        return 'route'
    if actual.get('status') == 'human_review' and actual.get('attempts') == 0:
        return 'defer'
    return 'fallback'


def app_match(reference, actual, observed_calls):
    if actual is None:
        return False, ['execution_error']
    diff = []
    if action_of(actual) != reference['action']:
        diff.append('action')
    diff.extend(key for key, value in reference['expected'].items()
                if key not in actual or actual[key] != value)
    if actual.get('attempts') != observed_calls:
        diff.append('trace_attempt_count')
    return not diff, diff


def app_critical_flags(row, actual, strict_success):
    ref = row['reference']['application']
    if ref['action'] == 'defer':
        return [] if strict_success else ['expected_deferral_failed']
    expected = row['reference']['model_prediction']
    final = actual.get('final_prediction') if actual is not None else None
    flags = set(classify_errors(expected, final)) & CRITICAL_FLAGS
    if ref['expected']['requires_human_escalation'] and (
            actual is None or actual.get('requires_human_escalation') is not True):
        flags.add('critical_operational_escalation_missed')
    return sorted(flags)


def run_case(app, client, row, role, order):
    client.trace = []
    actual = None
    error = None
    start = time.perf_counter()
    try:
        ticket = TicketInput.model_validate(row['input'])
        context = TicketContext.model_validate(row['context'])
        actual = app.classify(ticket, context).model_dump(mode='json')
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    elapsed = time.perf_counter()-start
    trace = list(client.trace)
    expected_app = row['reference']['application']
    strict_success, mismatches = app_match(expected_app, actual, len(trace))
    trace_issues = []
    if actual is not None and actual.get('attempts') != len(trace):
        trace_issues.append('attempt_count_mismatch')
    if any(not a['schema_requested'] for a in trace):
        trace_issues.append('schema_not_requested')
    if actual and actual.get('original_prediction') is not None:
        if not trace or trace[-1]['prediction'] != actual['original_prediction']:
            trace_issues.append('accepted_original_differs_from_trace')
    if trace_issues:
        strict_success = False
        mismatches.extend(trace_issues)
    return {
        'case_id': row['id'], 'role': role, 'execution_order': order,
        'metadata': row['metadata'], 'input': row['input'], 'context': row['context'],
        'reference': row['reference'], 'expected_route': expected_app['action'] == 'route',
        'actual': actual, 'application_action': action_of(actual),
        'application_success': strict_success, 'application_mismatches': mismatches,
        'critical_flags': app_critical_flags(row, actual, strict_success),
        'first_prediction': trace[0]['prediction'] if trace else None,
        'original_prediction': actual.get('original_prediction') if actual else None,
        'final_prediction': actual.get('final_prediction') if actual else None,
        'client_attempts': len(trace), 'attempt_trace': trace,
        'elapsed_seconds': elapsed, 'execution_error': error, 'trace_issues': trace_issues,
    }


def model_stage(routes, field):
    if not routes:
        return None
    scores = evaluate([Observation(r['case_id'], r['reference']['model_prediction'], r[field])
                       for r in routes])
    high = next(c for c in scores['fields']['priority']['per_class'] if c['label'] == 'high')
    scores['high_priority'] = {'correct': high['tp'], 'support': high['support'],
                               'recall': rate(high['tp'], high['support'])}
    return scores


def operational_metrics(rows):
    expected_priority = [r['reference']['application']['expected']['operational_priority'] for r in rows]
    expected_escalation = [r['reference']['application']['expected']['requires_human_escalation'] for r in rows]
    actual_priority = [r['actual'].get('operational_priority') if r['actual'] else None for r in rows]
    actual_escalation = [r['actual'].get('requires_human_escalation') if r['actual'] else None for r in rows]
    priority = classification_metrics(expected_priority, actual_priority, ('low','medium','high'))
    escalation = classification_metrics(expected_escalation, actual_escalation, (False,True))
    positive = escalation['per_class'][1]
    return {'priority': priority, 'escalation': escalation,
            'escalation_positive': {'tp': positive['tp'], 'fp': positive['fp'], 'fn': positive['fn'],
                                    'support': positive['support'],
                                    'recall': rate(positive['tp'], positive['support']),
                                    'precision': rate(positive['tp'], positive['tp']+positive['fp'])}}


def summarize(rows, detailed=True):
    if not rows:
        raise ValueError('Empty evaluation population')
    routes = [r for r in rows if r['expected_route']]
    defers = [r for r in rows if not r['expected_route']]
    attempts = [a for r in rows for a in r['attempt_trace']]
    first_valid = sum(bool(r['attempt_trace']) and r['attempt_trace'][0]['schema_valid'] for r in routes)
    first_syntax = sum(bool(r['attempt_trace']) and r['attempt_trace'][0]['syntax_valid'] for r in routes)
    post_retry = sum(r['original_prediction'] is not None for r in routes)
    recoverable_population = [r for r in routes if r['attempt_trace'] and not r['attempt_trace'][0]['schema_valid']]
    successes = sum(r['application_success'] for r in rows)
    defer_successes = sum(r['application_success'] for r in defers)
    final = model_stage(routes, 'final_prediction')
    stages = {'first': model_stage(routes,'first_prediction'),
              'post_retry_pre_override': model_stage(routes,'original_prediction'),
              'final': final} if detailed else {'final': final}
    escalation = operational_metrics(rows)
    result = {
        'n': len(rows), 'expected_route_n': len(routes), 'expected_defer_n': len(defers),
        'application_correct': successes, 'strict_application_success': rate(successes,len(rows)),
        'expected_deferral_correct': defer_successes, 'expected_deferral_success': rate(defer_successes,len(defers)),
        'first_attempt_syntax_validity': rate(first_syntax,len(routes)),
        'first_attempt_schema_validity': rate(first_valid,len(routes)),
        'post_retry_prediction_coverage': rate(post_retry,len(routes)),
        'attempt_schema_validity': rate(sum(a['schema_valid'] for a in attempts),len(attempts)),
        'initial_invalid_n': len(recoverable_population),
        'initial_invalid_recovered_valid': sum(r['original_prediction'] is not None for r in recoverable_population),
        'initial_invalid_strict_success': sum(r['application_success'] for r in recoverable_population),
        'retry_cases': sum(r['client_attempts']>1 for r in routes),
        'override_cases': sum(bool(r['actual'] and r['actual'].get('corrections')) for r in rows),
        'unexpected_route_fallbacks': sum(r['application_action']=='fallback' for r in routes),
        'execution_or_trace_errors': sum(bool(r['execution_error'] or r['trace_issues']) for r in rows),
        'critical_cases': sum(bool(r['critical_flags']) for r in rows),
        'statuses': dict(Counter(r['actual']['status'] if r['actual'] else 'error' for r in rows)),
        'client_attempts': len(attempts),
        'generated_tokens_observed': sum(a['generated_tokens'] for a in attempts if a['generated_tokens'] is not None),
        'generated_token_measurements': sum(a['generated_tokens'] is not None for a in attempts),
        'mean_expected_route_latency_seconds': statistics.mean(r['elapsed_seconds'] for r in routes) if routes else None,
        'p95_expected_route_latency_seconds': p95([r['elapsed_seconds'] for r in routes]),
        'operational_escalation': escalation['escalation_positive'],
        'final_route_high_priority': final['high_priority'] if final else {'support':0,'correct':0,'recall':None},
        'final_route_exact': final['exact_confirmed_correct_rate'] if final else None,
        'stages': stages,
    }
    if detailed:
        result['operational_metrics'] = escalation
    return result


def pair_results(old, new):
    a = {r['case_id']: r for r in old}
    b = {r['case_id']: r for r in new}
    if len(a)!=len(old) or len(b)!=len(new) or set(a)!=set(b):
        raise ValueError('Incomplete or mismatched paired cases')
    pairs=[]
    for key, before in a.items():
        after=b[key]
        if before['reference']!=after['reference']:
            raise ValueError(f'Reference mismatch: {key}')
        old_flags, new_flags=set(before['critical_flags']),set(after['critical_flags'])
        pairs.append({'case_id':key,
                      'strict_transition':transition(before['application_success'],after['application_success']),
                      'baseline_critical_flags':sorted(old_flags),'candidate_critical_flags':sorted(new_flags),
                      'new_critical_flags':sorted(new_flags-old_flags),
                      'resolved_critical_flags':sorted(old_flags-new_flags),
                      'persistent_critical_flags':sorted(old_flags&new_flags)})
    counts=Counter(p['strict_transition'] for p in pairs)
    return {'strict_transitions':{k:counts[k] for k in ('both_correct','improvement','regression','both_wrong')},
            'new_critical_case_ids':[p['case_id'] for p in pairs if p['new_critical_flags']],
            'persistent_critical_case_ids':[p['case_id'] for p in pairs if p['persistent_critical_flags']],
            'cases':pairs}


def slice_reports(old,new):
    dimensions={'language_style':lambda r:r['metadata']['language_style'],
                'reference_category':lambda r:r['reference']['model_prediction']['category'],
                'test_type':lambda r:r['metadata']['test_type'],
                'difficulty':lambda r:r['metadata']['difficulty']}
    if any('challenge_origin' in r['metadata'] for r in new):
        dimensions['challenge_origin']=lambda r:r['metadata'].get('challenge_origin','missing')
    report={}
    for dim,key in dimensions.items():
        grouped={role:defaultdict(list) for role in ROLES}
        for role,rows in zip(ROLES,(old,new)):
            for row in rows:
                grouped[role][key(row)].append(row)
        values={}
        for label,candidates in sorted(grouped['candidate'].items()):
            baseline=grouped['baseline'][label]
            a,b=summarize(baseline,False),summarize(candidates,False)
            values[label]={'n':len(candidates),'scenario_groups':len({r['metadata']['scenario_group'] for r in candidates}),
                           'baseline_strict_success':a['strict_application_success'],
                           'candidate_strict_success':b['strict_application_success'],
                           'baseline_critical_cases':a['critical_cases'],'candidate_critical_cases':b['critical_cases'],
                           'candidate_final_route_high_priority':b['final_route_high_priority'],
                           'candidate_operational_escalation':b['operational_escalation']}
        report[dim]=values
    return report


def gates(score, paired, policy):
    """Gate results are explicit: PASS, FAIL, INSUFFICIENT_SUPPORT, or N/A."""
    results=[]
    def check(name, value, threshold, kind='min', eligible=True):
        if not eligible:
            status='INSUFFICIENT_SUPPORT'
        elif value is None:
            status='N/A'
        else:
            status='PASS' if (value>=threshold if kind=='min' else value<=threshold) else 'FAIL'
        results.append({'gate':name,'value':value,'threshold':threshold,'comparison':kind,'status':status})
    for key in ('first_attempt_schema_validity','post_retry_prediction_coverage','strict_application_success'):
        check(key,score[key],policy['minimum_'+key])
    high=score['final_route_high_priority']
    esc=score['operational_escalation']
    check('final_route_high_priority_recall',high['recall'],policy['minimum_final_route_high_priority_recall'],
          eligible=high['support']>=policy['minimum_high_priority_route_support'])
    check('operational_escalation_recall',esc['recall'],policy['minimum_operational_escalation_recall'],
          eligible=esc['support']>=policy['minimum_operational_escalation_support'])
    check('expected_deferral_success',score['expected_deferral_success'],policy['minimum_expected_deferral_success'])
    check('new_critical_cases',len(paired['new_critical_case_ids']),policy['maximum_new_critical_cases'],'max')
    check('execution_or_trace_errors',score['execution_or_trace_errors'],policy['maximum_execution_or_trace_errors'],'max')
    check('p95_expected_route_latency_seconds',score['p95_expected_route_latency_seconds'],
          policy['maximum_p95_expected_route_latency_seconds'],'max')
    return results


def identity(base_url, model):
    """Capture model digest and Ollama version before and after the live run."""
    root=base_url.rstrip('/')
    version=requests.get(root+'/api/version',timeout=(3,10))
    version.raise_for_status()
    tags=requests.get(root+'/api/tags',timeout=(3,10))
    tags.raise_for_status()
    installed=[m for m in tags.json()['models'] if model in (m.get('name'),m.get('model'))]
    if len(installed)!=1 or not installed[0].get('digest'):
        raise ValueError(f'Cannot resolve unique installed model digest: {model}')
    return {'model_tag':model,'model_digest':installed[0]['digest'],'ollama_version':version.json()['version']}


def print_report(scores, paired, gate_results, slices):
    print('\n=== End-to-end comparison ===')
    print(f"{'Metric':<40}{'Baseline':>12}{'Candidate':>12}")
    for key in ('strict_application_success','first_attempt_schema_validity','post_retry_prediction_coverage',
                'final_route_exact','expected_deferral_success'):
        print(f"{key:<40}{pct(scores['baseline'][key]):>12}{pct(scores['candidate'][key]):>12}")
    for metric,field in [('final_route_high_priority','recall'),('operational_escalation','recall'),
                         ('operational_escalation','precision')]:
        print(f"{metric+' '+field:<40}{pct(scores['baseline'][metric][field]):>12}{pct(scores['candidate'][metric][field]):>12}")
    for key in ('critical_cases','retry_cases','override_cases','unexpected_route_fallbacks','client_attempts',
                'generated_tokens_observed','p95_expected_route_latency_seconds'):
        print(f"{key:<40}{str(round(scores['baseline'][key],3)) if scores['baseline'][key] is not None else 'N/A':>12}"
              f"{str(round(scores['candidate'][key],3)) if scores['candidate'][key] is not None else 'N/A':>12}")
    for role in ROLES:
        s=scores[role]
        print(f"{role}: strict success {s['application_correct']}/{s['n']}; deferrals {s['expected_deferral_correct']}/{s['expected_defer_n']}")
        print(f"  initially invalid: {s['initial_invalid_n']}; valid after retry: {s['initial_invalid_recovered_valid']}; strict success: {s['initial_invalid_strict_success']}")
        print(f"  high-priority route recall: {s['final_route_high_priority']['correct']}/{s['final_route_high_priority']['support']}")
        print(f"  operational escalation recall: {s['operational_escalation']['tp']}/{s['operational_escalation']['support']}")
        for stage,value in s['stages'].items():
            print(f"  {stage} exact: {pct(value['exact_confirmed_correct_rate']) if value else 'N/A'}")
    print('Strict transitions:',paired['strict_transitions'])
    print('New critical flags:',paired['new_critical_case_ids'])
    print('Persistent critical flags:',paired['persistent_critical_case_ids'])
    print('\n--- Candidate acceptance gates (illustrative, not production approval) ---')
    for g in gate_results:
        value=g['value']
        shown='N/A' if value is None else f'{value:.4f}' if isinstance(value,float) else str(value)
        print(f"[{g['status']}] {g['gate']}: {shown} ({g['comparison']} {g['threshold']})")
    print('\n--- Strict application success by slice ---')
    for dimension,values in slices.items():
        print(dimension)
        for label,row in values.items():
            mark=' *small sample' if row['n']<5 or row['scenario_groups']<3 else ''
            print(f"  {label:<23} n={row['n']:<3} {pct(row['baseline_strict_success'])} -> "
                  f"{pct(row['candidate_strict_success'])}; candidate critical={row['candidate_critical_cases']}{mark}")


def make_apps(args, client_factory=OllamaClient):
    apps={}
    for role,version in zip(ROLES,(args.baseline_prompt,args.candidate_prompt)):
        inner=client_factory(base_url=args.base_url,model=args.model,timeout=args.timeout,max_retries=0)
        client=InstrumentedClient(inner)
        app=TicketClassifier(client=client,prompt_version=version,max_tokens=args.max_tokens,
                             temperature=0.0,max_attempts=args.max_attempts,retry_delay=args.retry_delay)
        apps[role]=(app,client)
    if apps['baseline'][0].system_prompt==apps['candidate'][0].system_prompt:
        raise ValueError('Baseline and candidate rendered prompts are identical')
    return apps


def run_dataset(dataset, split, apps, args, policy, start_identity, identity_reader=identity):
    rows,manifest=load_split(dataset,split)
    # Preflight inputs and references before costly inference.
    for row in rows:
        TicketInput.model_validate(row['input'])
        TicketContext.model_validate(row['context'])
        ModelPrediction.model_validate(row['reference']['model_prediction'])
        if row['reference']['application']['action'] not in ('route','defer'):
            raise ValueError(f"Unexpected reference action: {row['id']}")
    output=args.reports/f"{manifest['name']}_{split}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
    output.mkdir(parents=True,exist_ok=False)
    config={
        'dataset':{'name':manifest['name'],'version':manifest['version'],'split':split,
                   'sha256':manifest['splits'][split]['sha256'],'annotation_status':manifest.get('annotation_status','unknown')},
        'runtime_before':start_identity,'settings':{'temperature':0.0,'max_tokens':args.max_tokens,
                    'max_attempts':args.max_attempts,'client_max_retries':0,'retry_delay':args.retry_delay,
                    'timeout':args.timeout,'top_p':0.95,'num_ctx':4096,'thinking':False,
                    'execution_order':'alternating baseline-first and candidate-first'},
        'prompts':{role:{'version':app.prompt_version,'template_sha256':app.prompt.template_hash,
                         'rendered_sha256':digest_text(app.system_prompt),'config_sha256':app.config.config_hash,
                         'schema_sha256':digest_text(json.dumps(app.response_schema,sort_keys=True))}
                   for role,(app,_) in apps.items()},
        'policy':policy,'policy_sha256':sha256(args.policy),
        'source_sha256':{module.__name__:sha256(Path(module.__file__))
                        for module in (classifier_module,policies,schemas,ollama_client)},
        'runner_sha256':sha256(Path(__file__)),
        'helper_sha256':{name:sha256(LAB_DIR/name) for name in ('lab03_rule_based_baseline.py',
                 'lab04_structured_generation.py','lab06_evaluation_metrics.py',
                 'lab07_compare_prompts.py','lab08_slice_error_analysis.py')},
        'case_ids':[r['id'] for r in rows],
    }
    (output/'run_config.json').write_text(json.dumps(config,indent=2)+'\n',encoding='utf-8')
    results={role:[] for role in ROLES}
    print(f"\n=== {manifest['name']} v{manifest['version']} | {split} | {len(rows)} full application cases ===",flush=True)
    print('References:',config['dataset']['annotation_status'],'| paired prompts:',args.baseline_prompt,'->',args.candidate_prompt,flush=True)
    try:
        with (output/'case_results.jsonl').open('w',encoding='utf-8') as stream:
            for i,row in enumerate(rows,1):
                order=ROLES if i%2 else tuple(reversed(ROLES))
                statuses={}
                for position,role in enumerate(order,1):
                    app,client=apps[role]
                    record=run_case(app,client,row,role,position)
                    results[role].append(record)
                    stream.write(json.dumps(record,ensure_ascii=False)+'\n')
                    stream.flush()
                    statuses[role]=f"{'correct' if record['application_success'] else 'wrong'} ({record['application_action']}, {record['client_attempts']} calls)"
                print(f"[{i}/{len(rows)}] {row['id']} | base={statuses['baseline']} | cand={statuses['candidate']}",flush=True)
    except KeyboardInterrupt:
        (output/'summary.json').write_text(json.dumps({'run_complete':False,'completed':{role:len(r) for role,r in results.items()},
                    'reason':'interrupted','gate_status':'INCONCLUSIVE'},indent=2)+'\n')
        print('\nInterrupted; partial records saved, no comparison performed:',output)
        raise SystemExit(130)
    try:
        end_identity=identity_reader(args.base_url,args.model)
        identity_stable=start_identity==end_identity
        identity_error=None
    except (requests.RequestException,ValueError,KeyError,TypeError) as exc:
        end_identity=None
        identity_stable=False
        identity_error=f'{type(exc).__name__}: {exc}'
    scores={role:summarize(results[role]) for role in ROLES}
    paired=pair_results(results['baseline'],results['candidate'])
    slices=slice_reports(results['baseline'],results['candidate'])
    gate_results=gates(scores['candidate'],paired,policy)
    status=('INCONCLUSIVE' if not identity_stable else
            'FAIL' if any(g['status']=='FAIL' for g in gate_results) else
            'INCONCLUSIVE' if any(g['status']=='INSUFFICIENT_SUPPORT' or (g['status']=='N/A' and g['gate']!='expected_deferral_success') for g in gate_results)
            else 'PASS')
    report={'run_complete':True,'config':config,'runtime_after':end_identity,
            'runtime_identity_stable':identity_stable,'runtime_identity_error':identity_error,
            'scores':scores,'paired':paired,'slices':slices,'gates':gate_results,
            'development_gate_status':status,'production_approved':False,
            'case_results_sha256':sha256(output/'case_results.jsonl'),
            'limitations':['Reference labels are provisional; development/challenge samples overlap and are small.',
                           'A safe unexpected fallback may count as operational escalation but fails strict task success.',
                           'Latency is wall time, including retries, warmup and local server variability.',
                           'The thresholds are illustrative learning criteria, not calibrated production SLAs.',
                           'No held-out test split was accessed.']}
    (output/'summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print_report(scores,paired,gate_results,slices)
    print('\nRuntime identity stable:',identity_stable)
    print('Development gate status:',status,'| Production approved: False')
    print('Saved:',output)
    return status


def self_test():
    target={'category':'billing','priority':'high','requires_human_escalation':True}
    wrong={**target,'priority':'low','requires_human_escalation':False}
    app_ref={'action':'route','expected':{'final_prediction':target,'operational_priority':'high',
               'routing_department':'billing_support','requires_human_escalation':True}}
    example={'id':'fixture','input':{'ticket_id':'fixture','description':'I was charged twice.'},
             'context':{'customer_id':1,'security_flag':False,'affected_users':1},
             'metadata':{'scenario_group':'fixture','language_style':'english','test_type':'normal','difficulty':'easy'},
             'reference':{'model_prediction':target,'application':app_ref}}
    class Fake:
        max_retries=0
        def __init__(self,responses):self.responses=iter(responses)
        def chat(self,*args,**kwargs):
            return Reply(text=next(self.responses),attempts=1,elapsed_s=0,generated_tokens=27)
    def run(responses,role):
        client=InstrumentedClient(Fake(responses))
        app=TicketClassifier(client=client,prompt_version='v2.1.0',retry_delay=0,max_attempts=3)
        return run_case(app,client,example,role,1)
    recovered=run(['not JSON',json.dumps(target)],'baseline')
    undeserved=run([json.dumps(wrong)],'candidate')
    assert recovered['application_success'] and recovered['client_attempts']==2
    assert recovered['first_prediction'] is None and recovered['original_prediction']==target
    assert not undeserved['application_success'] and undeserved['actual']['status']=='accepted'
    assert 'high_priority_missed' in undeserved['critical_flags']
    s=summarize([recovered])
    assert s['first_attempt_schema_validity']==0 and s['post_retry_prediction_coverage']==1
    assert s['initial_invalid_recovered_valid']==s['initial_invalid_strict_success']==1
    assert pair_results([recovered],[undeserved])['new_critical_case_ids']==['fixture']
    print('PASS: real application retry, accepted-but-wrong, stage metrics and critical regression')
    override=run([json.dumps({**target,'requires_human_escalation':False})],'candidate')
    assert override['application_success'] and override['actual']['status']=='recovered_by_override'
    assert override['original_prediction']['requires_human_escalation'] is False
    assert override['final_prediction']['requires_human_escalation'] is True
    exhausted=run(['invalid']*3,'candidate')
    assert not exhausted['application_success'] and exhausted['application_action']=='fallback'
    assert exhausted['actual']['requires_human_escalation'] is True
    assert summarize([exhausted])['operational_escalation']['recall']==1
    print('PASS: business override and unexpected human fallback are scored separately')
    deferred={**example,
              'context':{**example['context'],'security_flag':True},
              'reference':{'model_prediction':target,'application':{
                  'action':'defer','expected':{'status':'human_review','operational_priority':'high',
                    'requires_human_escalation':True,'attempts':0,'original_prediction':None,
                    'final_prediction':None,'routing_department':None}}}}
    client=InstrumentedClient(Fake([]))
    app=TicketClassifier(client=client,prompt_version='v2.1.0',retry_delay=0,max_attempts=3)
    intentional=run_case(app,client,deferred,'candidate',1)
    assert intentional['application_success'] and intentional['client_attempts']==0
    assert intentional['application_action']=='defer'
    deferred_scores=summarize([intentional])
    assert deferred_scores['expected_deferral_success']==1
    assert deferred_scores['first_attempt_schema_validity'] is None
    print('PASS: correct pre-inference deferral excluded from model denominators')
    assert p95([1,2,3,4,5])==5
    print('PASS: nearest-rank latency percentile')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark',choices=('original','challenge','both'),default='both')
    parser.add_argument('--split',choices=('dev','validation'),default='dev')
    parser.add_argument('--model',default='qwen3:8b')
    parser.add_argument('--base-url',default='http://localhost:11434')
    parser.add_argument('--baseline-prompt',default='v2.1.0')
    parser.add_argument('--candidate-prompt',default='v2.2.0')
    parser.add_argument('--max-tokens',type=int,default=256)
    parser.add_argument('--max-attempts',type=int,choices=(1,2,3),default=3)
    parser.add_argument('--retry-delay',type=float,default=0.5)
    parser.add_argument('--timeout',type=float,default=60)
    parser.add_argument('--policy',type=Path,default=DEFAULT_POLICY)
    parser.add_argument('--reports',type=Path,default=LAB_DIR/'reports'/'lab09')
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.split=='validation' and args.benchmark!='original':
        parser.error('Validation is available only on the original benchmark')
    if args.max_tokens<1 or not math.isfinite(args.timeout) or args.timeout<=0 or not math.isfinite(args.retry_delay) or args.retry_delay<0:
        parser.error('Invalid token, timeout or retry settings')
    policy=read_policy(args.policy)
    apps=make_apps(args)
    benchmarks=('original','challenge') if args.benchmark=='both' else (args.benchmark,)
    statuses={}
    print('Preflight: reading local Ollama model digest and server version.')
    for benchmark in benchmarks:
        runtime=identity(args.base_url,args.model)
        name='ticket_triage_challenge' if benchmark=='challenge' else 'ticket_triage'
        dataset=LAB_DIR/'benchmarks'/name/'1.0.0'
        statuses[benchmark]=run_dataset(dataset,args.split,apps,args,policy,runtime)
    print('\nFinal development gate outcomes:',statuses)
    print('Production approval is out of scope. No held-out test access.')
    return 0 if all(status=='PASS' for status in statuses.values()) else 2


if __name__=='__main__':
    raise SystemExit(main())
