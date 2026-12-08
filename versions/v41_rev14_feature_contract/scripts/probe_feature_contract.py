"""Bounded rev14 validation wrapper; preparation never calls API or trains.

The pinned rev13 recorder delegates to the original production SDK method once.
Only saved input cases are supplied here; model/admission methods are unchanged.
"""
import argparse
import copy
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'versions/v41_rev13_parent_contract/scripts'
PINS = {
    'probe_parent_contract.py': 'b99b9d6ffe0889eec2fe903719e68c3d0afe3a2a091570e7d327cef7ae53e7f4',
    'probe_numeric_feedback.py': '7f7c7283f4cc706551b3ca0135a2fad1252b67e5756b9bcc49dbd54cb9cabd6e',
}
PARENT = ROOT / 'submissions/frankenml_solution_v41_rev13_parent_contract_candidate_flat.zip'
PARENT_SHA = '6513fe4e2b78b95da0e7140be57b6092a535e871a7093eb5628eb6d8d91fe179'
PRIOR = ROOT / 'experiments/v41_rev8_three_hour_20261025'
CASE_SPECS = [
    ('regression_failed_parent_context', 'v41_rev8_three_hour_20261025', 'original_regression', 2),
    ('classification_late_planner_context', 'v41_rev6_three_hour_20261025', 'original_classification_shift', 9),
]


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def pin(path): return {'path': str(Path(path).resolve()), 'sha256': sha(path)}
def read(path): return json.loads(Path(path).read_text())
def checked(record):
    path = Path(record['path']).resolve()
    if sha(path) != record['sha256']: raise ValueError('Pinned validation input changed: ' + str(path))
    return path
def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False); stream.write('\n')
def load_recorder(name):
    path = BASE / name
    if sha(path) != PINS[name]: raise ValueError('Historical recorder changed')
    spec = importlib.util.spec_from_file_location('_rev14_' + path.stem, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module
def host():
    return {'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            'namespace': os.readlink('/proc/self/ns/pid')}
def actor_identity():
    pid = os.getpid(); raw = Path('/proc', str(pid), 'stat').read_text()
    fields = raw[raw.rfind(')') + 2:].split()
    return {'pid': pid, 'start_ticks': fields[19], 'state': fields[0], **host()}
def same(row):
    if row.get('boot_id') != host()['boot_id'] or row.get('namespace') != host()['namespace']: return False
    try:
        raw = Path('/proc', str(row['pid']), 'stat').read_text()
        return raw[raw.rfind(')') + 2:].split()[19] == str(row['start_ticks'])
    except FileNotFoundError: return False


def cases():
    """Exact captured inputs; no model constructor or data file is opened."""
    result = []
    for label, series, task, call in CASE_SPECS:
        logs = list((ROOT / 'experiments' / series / 'comparison_three_hour/runs/s20261028/v41' /
                     task / 'task/frankenml_runs').glob('*/llm_events.jsonl'))
        if len(logs) != 1: raise ValueError('Ambiguous saved context')
        log = logs[0]; rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
        captures = [row for row in rows if row.get('event') == 'request_context' and row.get('call') == call]
        if len(captures) != 1: raise ValueError('Missing exact request context')
        capture = captures[0]; payload = capture['payload']
        digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        if digest != capture['payload_sha256']: raise ValueError('Saved context digest mismatch')
        events, trials = log.parent / 'events.jsonl', log.parent / 'trials.json'
        finished = {row['trial_id']: row['wall_time'] for row in map(json.loads, events.read_text().splitlines())
                    if row.get('event') in ('trial_complete', 'trial_failed')}
        history = [row for row in read(trials) if row.get('trial_id') in finished and finished[row['trial_id']] < capture['time']]
        if not history: raise ValueError('No measured pre-request history')
        parents = [copy.deepcopy(row) for row in history if row['trial_id'] in payload.get('parent_ids', [])
                   and (row.get('candidate') or {}).get('family') != 'llm_ensemble']
        context = copy.deepcopy(payload['budget']); context['llm_budget'] = copy.deepcopy(payload.get('llm_budget', {}))
        restored = None
        if not isinstance(context.get('remaining_builtin_recipes'), list):
            pending = payload.get('response_constraints', {}).get('already_scheduled', [])
            if pending:
                context['remaining_builtin_recipes'] = copy.deepcopy(pending)
                context.get('context_omissions', {}).pop('remaining_builtin_recipes', None)
                restored = {'source': 'captured_response_constraints.already_scheduled', 'entries': copy.deepcopy(pending),
                            'scope': 'Exact recorded configurations and fingerprints, not a reconstructed queue timeline'}
        context['research_results'] = copy.deepcopy(payload.get('research_results', []))
        if 'search_state' in payload: context['search_state'] = copy.deepcopy(payload['search_state'])
        result.append({'id': label, 'task': payload['task'], 'profile': read(log.parent / 'profile.json'),
            'history': history, 'parents': parents, 'context': context,
            'recent_proposal_rejections': copy.deepcopy(payload.get('recent_proposal_rejections', [])),
            'allowance': float(payload.get('llm_time_allowance_seconds', 9000)),
            'source': {'logs': pin(log), 'events': pin(events), 'trials': pin(trials), 'profile': pin(log.parent / 'profile.json'),
                'call': call, 'captured_time': capture['time'], 'all_history_completed_before_request': True,
                'captured_payload_sha256': digest, 'restored_pending': restored}})
    return result


def inventory(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != 58 or len(set(names)) != 58 or any(Path(n).name != n or not n.endswith('.py') for n in names):
            raise ValueError('Expected 58 flat Python files')
        return {n: hashlib.sha256(archive.read(n)).hexdigest() for n in names}


def prepare(args):
    candidate = Path(args.candidate).resolve()
    if sha(candidate) != args.candidate_sha256 or sha(PARENT) != PARENT_SHA: raise ValueError('Archive changed')
    current, old = inventory(candidate), inventory(PARENT)
    if set(current) != set(old) or [n for n in sorted(old) if current[n] != old[n]] != ['frankenml_llm.py']:
        raise ValueError('Only frankenml_llm.py may differ from rev13')
    for name in PINS: load_recorder(name)
    auth_path = PRIOR / 'user_extension_authorization.json'; auth = read(auth_path)
    retired_path = PRIOR / 'live_tracing/fail_stop_retired.json'; retired = read(retired_path)
    watcher_path = PRIOR / 'live_tracing/registration.json'; watcher = read(watcher_path)
    identities = retired['owned_processes'] + [watcher['process']]
    if not retired['all_owned_processes_retired'] or retired['remaining'] or any(same(row) for row in identities):
        raise ValueError('Previous owned processes remain')
    case_inputs = cases()
    output_root = Path(args.output_root).resolve()
    if not output_root.is_relative_to(ROOT / 'versions/v41_rev14_feature_contract/validation'):
        raise ValueError('Bounded validation output must remain inside rev14 validation')
    plan = {'schema': 'v41_rev14_bounded_repair_call_plan_v1', 'status': 'PREPARED_NOT_EXECUTED',
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'candidate_archive': pin(candidate),
        'source_sha256': current, 'parent_archive': pin(PARENT), 'host': host(),
        'helper': pin(__file__), 'execution_helper': pin(Path(__file__).with_name('validate_execution.py')),
        'historical_recorders': [pin(BASE / name) for name in PINS], 'case_sources': [c['source'] for c in case_inputs],
        'previous_retirement': pin(retired_path), 'previous_watcher': pin(watcher_path),
        'existing_authorization': pin(auth_path), 'fixed_deadline_utc': auth['extension_deadline_utc'],
        'new_full_wave_authorized': False, 'clock_extended': False,
        'outputs': {'proposals': str(output_root / 'live_feature_contract_001'),
                    'training': str(output_root / 'actual_feature_contract_001'),
                    'feedback': str(output_root / 'live_numeric_feedback_001')},
        'planned_stages': ['At most two fresh production decisions, one per fixed context; stop on first error or duplicate.',
            'Only after independent review and two trainable accepted recipes: six bounded worker fits, including both regression windows and two full TRAIN refits.',
            'Only after successful training and exact process retirement: two fresh replies to measured numeric feedback.'],
        'resource_limits': {'api_calls_per_stage': 2, 'sdk_retries': 0, 'absolute_request_seconds': 120,
            'worker_seconds': 180, 'suite_seconds': 600, 'cpu_pool': [15], 'threads': 1, 'rss_mib': 8192},
        'fits': 0, 'api_calls': 0, 'external_data_read': False, 'quality_claim': False,
        'recorder_scope': 'Pinned historical transparent SDK recorder calls original production SDK once; no request, response, parser, admission or model substitutions.',
        'limitations': 'Classification context is historical rev6 call9; cancelled rev8 classification had zero LLM calls. Regression uses exact saved rev8 call2. Tool choice is free; nontraining actions cause no substituted fit. Functional checks do not establish full-run quality.'}
    write(args.output, plan); print(json.dumps({'plan': pin(args.output), 'status': plan['status']}))


def verify_plan(path, reserve):
    plan = read(path)
    if plan['schema'] != 'v41_rev14_bounded_repair_call_plan_v1' or plan['host'] != host(): raise ValueError('Wrong plan/host')
    for key in ['candidate_archive', 'parent_archive', 'helper', 'execution_helper', 'previous_retirement', 'previous_watcher', 'existing_authorization']:
        checked(plan[key])
    for record in plan['historical_recorders']: checked(record)
    if checked(plan['helper']) != Path(__file__).resolve(): raise ValueError('Helper identity differs')
    if [c['source'] for c in cases()] != plan['case_sources']: raise ValueError('Captured context changed')
    auth = read(checked(plan['existing_authorization']))
    if plan['fixed_deadline_utc'] != auth['extension_deadline_utc']: raise ValueError('Clock changed')
    deadline = datetime.datetime.fromisoformat(plan['fixed_deadline_utc']).timestamp()
    if datetime.datetime.now(datetime.timezone.utc).timestamp() + reserve >= deadline: raise ValueError('Insufficient existing repair time')
    retired = read(checked(plan['previous_retirement'])); watcher = read(checked(plan['previous_watcher']))
    if any(same(row) for row in retired['owned_processes'] + [watcher['process']]): raise ValueError('Previous process present')
    return plan


def feedback_cases(plan):
    output = Path(plan['outputs']['training']); summary = read(output / 'summary.json'); retirement = read(output / 'process_retired.json')
    expected = plan['candidate_archive']['sha256']
    if summary['status'] != 'PASS' or summary['candidate_sha256'] != expected: raise ValueError('Fresh fits did not pass')
    if retirement['status'] != 'PASS' or retirement['candidate_sha256'] != expected or retirement['summary_sha256'] != sha(output / 'summary.json'):
        raise ValueError('Training retirement not bound')
    if retirement['remaining'] or not retirement['no_owned_validation_workers_remaining'] or any(same(x) for x in retirement['identities']):
        raise ValueError('Validation processes remain')
    result = cases()
    for case in result:
        task = case['task']['task_type']; path = output / (task + '_numeric_feedback.json'); fresh = read(path)
        if fresh['status'] != 'ok' or fresh['training_completed'] is not True or fresh['full_run_record_claimed'] is not False:
            raise ValueError('Incomplete bounded fit')
        checked(fresh['actual_worker_check'])
        if checked(fresh['candidate_archive']) != checked(plan['candidate_archive']): raise ValueError('Feedback archive differs')
        if task == 'regression':
            quality = summary['quality_diagnostics']
            fresh['diagnostics'] = {'validation_audit': {'scope': 'Bounded real candidate fits on exact TRAIN windows; anchors are historical on identical splits. This is not full-agent admission.',
                'folds': copy.deepcopy(quality['pairs']), 'all_window_nonworse': quality['all_window_nonworse_predicate']}}
        case['history'].append(fresh); case['id'] = task + '_measured_feedback'
        case['source'].update(fresh_numeric_feedback=pin(path), training_summary=pin(output / 'summary.json'), training_retirement=pin(output / 'process_retired.json'))
    return result


def run(args):
    plan = verify_plan(args.plan, 250)
    stage = args.action; output = Path(plan['outputs'][stage]); output.mkdir(parents=True, exist_ok=False)
    candidate = checked(plan['candidate_archive']); source = output / 'source_snapshot'; source.mkdir()
    with zipfile.ZipFile(candidate) as archive: archive.extractall(source)
    sys.path.insert(0, str(source))
    env = read(args.credentials)
    if env.get('OPENAI_MODEL') != 'mimo-v2.6-flash': raise ValueError('Unexpected provider model')
    recorder = load_recorder('probe_parent_contract.py' if stage == 'proposals' else 'probe_numeric_feedback.py')
    selected = cases() if stage == 'proposals' else feedback_cases(plan)
    write(output / 'started.json', {'plan': pin(args.plan), 'candidate_archive': plan['candidate_archive'],
        'actor': actor_identity(), 'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'stage': stage, 'helper': pin(__file__), 'recorder': pin(BASE / ('probe_parent_contract.py' if stage == 'proposals' else 'probe_numeric_feedback.py')),
        'planned_cases': [c['id'] for c in selected], 'automatic_retry': False, 'fits': 0, 'external_data_read': False})
    rows = []
    for case in selected:
        verify_plan(args.plan, 125)
        row = recorder.one(env, case, output); rows.append(row)
        if not row['passed']: break
    passed = len(rows) == len(selected) and all(row['passed'] for row in rows)
    summary = {'schema': 'v41_rev14_feature_contract_live_contract_v1', 'stage': stage, 'status': 'PASS' if passed else 'FAIL',
        'candidate_sha256': plan['candidate_archive']['sha256'], 'source_sha256': inventory(candidate), 'bounded_call_plan': pin(args.plan),
        'actual_live_calls': sum(row.get('actual_live_calls', 0) for row in rows), 'all_production_accepted': passed,
        'max_batch_obeyed': all(row.get('max_batch_obeyed') for row in rows), 'raw_rejections': sum(row.get('raw_rejections', 0) for row in rows),
        'no_pending_duplicates': all(row.get('no_pending_duplicates') for row in rows),
        'median_wall_seconds': statistics.median(row['wall_seconds'] for row in rows), 'sum_wall_seconds': sum(row['wall_seconds'] for row in rows),
        'records': [pin(output / row['case'] / 'receipt.json') for row in rows], 'fits': 0, 'external_data_read': False,
        'quality_claim': False, 'automatic_retry': False, 'limitations': plan['limitations']}
    summary.update(live_provider_calls=summary['actual_live_calls'], schema_rejections=summary['raw_rejections'], evidence_files=summary['records'])
    write(output / 'summary.json', summary); print(json.dumps({'summary': pin(output / 'summary.json'), 'status': summary['status']}))
    return 0 if passed else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=['prepare', 'proposals', 'feedback'])
    parser.add_argument('--candidate'); parser.add_argument('--candidate-sha256'); parser.add_argument('--output-root')
    parser.add_argument('--output'); parser.add_argument('--plan'); parser.add_argument('--credentials'); args = parser.parse_args()
    if args.action == 'prepare': prepare(args)
    else: raise SystemExit(run(args))
