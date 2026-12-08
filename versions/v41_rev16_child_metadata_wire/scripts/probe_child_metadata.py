"""Bounded rev16 validation wrapper; preparation never calls API or trains.

A narrow local adaptation of the pinned rev13 recorder delegates to the original
production SDK once per decision. It adds pre-HTTP delivery gates and records the
exact supplied context; production request construction and admission are unchanged.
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
import pickle
import socket
import tempfile
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'versions/v41_rev13_parent_contract/scripts'
PINS = {
    'probe_parent_contract.py': 'b99b9d6ffe0889eec2fe903719e68c3d0afe3a2a091570e7d327cef7ae53e7f4',
    'probe_numeric_feedback.py': '7f7c7283f4cc706551b3ca0135a2fad1252b67e5756b9bcc49dbd54cb9cabd6e',
}
PARENT = ROOT / 'submissions/frankenml_solution_v41_rev15_inactive_slot_wire_candidate_flat.zip'
PARENT_SHA = '0a07bf5a677d707b16e3cf3d59fff8dd5c5911d48bc6468cc724c2c33ae3e4da'
PRIOR = ROOT / 'experiments/v41_rev10_three_hour_20261025'
EXPECTED_HOST = {'boot_id': '33efb4b9-4597-4cf8-b652-56cc149cdcc8',
                 'namespace': 'pid:[4026532218]'}
FIXED_DEADLINE = '2026-10-25T22:25:01.380106Z'
CASE_SPECS = [
    ('regression_failed_parent_context', 'v41_rev10_three_hour_20261025', 'original_regression', 5),
    ('classification_late_planner_context', 'v41_rev9_three_hour_20261025', 'original_classification_shift', 2),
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
    spec = importlib.util.spec_from_file_location('_rev16_' + path.stem, path)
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
                'captured_payload_sha256': digest, 'restored_pending': restored, 'captured_split': pin(log.parent / 'split.npz'), 'seed': 20261028}})
    return result



def inspection_fixture_metadata(case_inputs):
    prior = ROOT / 'versions/v41_rev14_feature_contract/validation/bounded_restart_001/actual_feature_contract_001/plan.json'
    value = read(prior); result = {}
    for case in case_inputs:
        task = case['task']['task_type']
        fixture = copy.deepcopy(next(r for r in value['fixtures'] if r['name'] == task + '_primary'))
        fixture.update(source_plan=pin(prior), captured_split=case['source']['captured_split'], seed=20261028,
            query_rows=fixture['validation_rows'] if task == 'regression' else 1,
            query_origin='TRAIN primary validation' if task == 'regression' else 'first one TRAIN row',
            reused_fixture=True, labels_consumed_by_inspector=False, outer_query=False,
            partition_equivalence_check_required_before_inspection=True)
        checked(fixture['input'])
        result[task] = fixture
    return result

def inventory(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != 58 or len(set(names)) != 58 or any(Path(n).name != n or not n.endswith('.py') for n in names):
            raise ValueError('Expected 58 flat Python files')
        return {n: hashlib.sha256(archive.read(n)).hexdigest() for n in names}


def verify_current_host_proofs(host_proof, runtime_proof):
    """Current incarnation evidence is separate from historical cancellation."""
    current = host()
    if current != EXPECTED_HOST:
        raise ValueError('Unexpected current host incarnation')
    proof = read(checked(host_proof)); runtime = read(checked(runtime_proof))
    documented = proof.get('current_host', {})
    projected = {'boot_id': documented.get('boot_id'), 'namespace': documented.get('pid_namespace')}
    if (proof.get('schema') != 'v41_rev16_independent_host_resume_review_v1'
            or proof.get('status') != 'HOST_INCARNATION_CHANGED_HISTORICAL_RETIREMENT_PRESERVED'
            or projected != current or documented.get('pid1_comm') != 'systemd'
            or proof.get('historical_cancellation_had_already_completed') is not True
            or proof.get('old_pid_signals_forbidden') is not True
            or proof.get('no_new_full_wave_authorization') is not True
            or not proof.get('checks') or any(r.get('same_host_incarnation_present') is not False for r in proof['checks'])):
        raise ValueError('Current host incarnation proof has not passed')
    documented_runtime = runtime.get('current_host', {})
    projected_runtime = {key: documented_runtime.get(key) for key in ('boot_id', 'namespace')}
    if (runtime.get('schema') != 'v41_rev16_resumed_runtime_verification_v1'
            or runtime.get('status') != 'PASS' or projected_runtime != current
            or documented_runtime.get('pid1_comm') != 'systemd'
            or runtime.get('runtime', {}).get('status') != 'verified'
            or runtime.get('runtime_modified') is not False):
        raise ValueError('Current host runtime verification has not passed')
    checked(proof['historical_retirement']); checked(proof['historical_incident']); checked(proof['last_used_authorization'])
    checked({k: runtime['runtime'][k] for k in ('path', 'sha256')})
    return current


def prepare(args):
    current_host = verify_current_host_proofs(pin(args.host_incarnation_proof), pin(args.runtime_verification))
    candidate = Path(args.candidate).resolve()
    if sha(candidate) != args.candidate_sha256 or sha(PARENT) != PARENT_SHA: raise ValueError('Archive changed')
    current, old = inventory(candidate), inventory(PARENT)
    if set(current) != set(old) or [n for n in sorted(old) if current[n] != old[n]] != ['frankenml_llm.py']:
        raise ValueError('Only frankenml_llm.py may differ from rev15')
    for name in PINS: load_recorder(name)
    auth_path = PRIOR / 'user_extension_authorization.json'; auth = read(auth_path)
    if datetime.datetime.fromisoformat(auth['extension_deadline_utc']) != datetime.datetime.fromisoformat(FIXED_DEADLINE):
        raise ValueError('Existing deadline differs; no clock extension permitted')
    retired_path = PRIOR / 'live_tracing/fail_stop_retired.json'; retired = read(retired_path)
    watcher_path = PRIOR / 'live_tracing/registration.json'; watcher = read(watcher_path)
    identities = retired['owned_processes'] + [watcher['process']]
    if not retired['all_owned_processes_retired'] or retired['remaining'] or any(same(row) for row in identities):
        raise ValueError('Previous owned processes remain')
    case_inputs = cases()
    output_root = Path(args.output_root).resolve()
    if not output_root.is_relative_to(ROOT / 'versions/v41_rev16_child_metadata_wire/validation'):
        raise ValueError('Bounded validation output must remain inside rev16 validation')
    plan = {'schema': 'v41_rev16_bounded_repair_call_plan_v1', 'status': 'PREPARED_NOT_EXECUTED',
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'candidate_archive': pin(candidate),
        'source_sha256': current, 'parent_archive': pin(PARENT), 'host': current_host,
        'host_incarnation_proof': pin(args.host_incarnation_proof), 'runtime_verification': pin(args.runtime_verification),
        'historical_child_metadata_incident': pin(PRIOR / 'independent_child_metadata_incident_001.json'),
        'helper': pin(__file__), 'execution_helper': pin(Path(__file__).with_name('validate_execution.py')),
        'decision_recorder': pin(Path(__file__).with_name('record_production_decision.py')),
        'feedback_classifier': pin(Path(__file__).with_name('feedback_receipt.py')),
        'independent_live_review_helper': pin(Path(__file__).with_name('review_live_contract.py')),
        'inspection_fixtures': inspection_fixture_metadata(case_inputs),
        'captured_run_protocol': pin(PRIOR / 'comparison_three_hour/comparison_plan.json'),
        'historical_recorders': [pin(BASE / name) for name in PINS], 'case_sources': [c['source'] for c in case_inputs],
        'previous_retirement': pin(retired_path), 'previous_watcher': pin(watcher_path),
        'existing_authorization': pin(auth_path), 'fixed_deadline_utc': auth['extension_deadline_utc'],
        'new_full_wave_authorized': False, 'clock_extended': False,
        'outputs': {'offline_replay': str(output_root / 'offline_child_metadata_replay_001'), 'proposals': str(output_root / 'live_feature_contract_001'),
                    'training': str(output_root / 'actual_feature_contract_001'),
                    'feedback': str(output_root / 'live_numeric_feedback_001')},
        'planned_stages': ['Exact offline saved regression call5 replay first. At most two fresh free proposal decisions per task; stop on first error/duplicate, not on valid stop.',
            'Only after independent review and two trainable accepted recipes: six bounded worker fits, including both regression windows and two full TRAIN refits.',
            'Only after successful training and exact process retirement: one fresh reply per task to measured numeric feedback. Preserve raw novelty FAIL; an otherwise valid pending duplicate is an ordinary untrained follow-up and allows the first other-task feedback call, never a retry or duplicate fit.'],
        'resource_limits': {'api_calls_proposals_max': 4, 'api_calls_feedback_max': 2, 'api_calls_total_max': 6, 'decisions_per_task_max': 2, 'sdk_retries': 0, 'absolute_request_seconds': 120,
            'worker_seconds': 180, 'suite_seconds': 600, 'cpu_pool': [15], 'threads': 1, 'rss_mib': 8192},
        'fits': 0, 'api_calls': 0, 'external_data_read': False, 'quality_claim': False,
        'recorder_scope': 'Narrow source-pinned adaptation of historical transparent SDK recorder, with fail-closed pre-HTTP disclosure and numeric delivery checks. Original production SDK/admission unchanged; each cell delegates once.',
        'context_change': 'Regression uses latest cancelled rev15/orchestration rev10 call5. Classification uses latest actual cancelled rev14/orchestration rev9 call2 because rev15 classification had zero calls. Prior bounded results and context hashes are not relabeled.',
        'limitations': 'Bounded production Planner plus, only if freely selected, raw inspect_distributions on reused TRAIN-only fixtures. This is not full Engine execution or outer-test inspection. Other tools/valid stop end that branch without a substituted model. Fresh versus saved-parent difference is not asserted as paired gain absent separate recipe/split verification. Functional checks do not establish full-run quality.'}
    write(args.output, plan); print(json.dumps({'plan': pin(args.output), 'status': plan['status']}))


def verify_plan(path, reserve):
    plan = read(path)
    if plan['schema'] != 'v41_rev16_bounded_repair_call_plan_v1' or plan['host'] != host(): raise ValueError('Wrong plan/host')
    verify_current_host_proofs(plan['host_incarnation_proof'], plan['runtime_verification'])
    for key in ['candidate_archive', 'parent_archive', 'helper', 'execution_helper', 'previous_retirement', 'previous_watcher', 'existing_authorization', 'decision_recorder', 'captured_run_protocol', 'historical_child_metadata_incident', 'feedback_classifier', 'independent_live_review_helper']:
        checked(plan[key])
    for record in plan['historical_recorders']: checked(record)
    for fixture in plan['inspection_fixtures'].values():
        for key in ('input', 'captured_split', 'source_plan'): checked(fixture[key])
    if checked(plan['helper']) != Path(__file__).resolve(): raise ValueError('Helper identity differs')
    if [c['source'] for c in cases()] != plan['case_sources']: raise ValueError('Captured context changed')
    auth = read(checked(plan['existing_authorization']))
    if plan['fixed_deadline_utc'] != auth['extension_deadline_utc']: raise ValueError('Clock changed')
    if datetime.datetime.fromisoformat(plan['fixed_deadline_utc']) != datetime.datetime.fromisoformat(FIXED_DEADLINE):
        raise ValueError('Wrong absolute deadline')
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
    proposals = read(Path(plan['outputs']['proposals']) / 'summary.json')
    if proposals['status'] != 'PASS' or not proposals['both_trainable']: raise ValueError('Both bounded branches must finish with a trainable decision')
    result = [read(checked(p)) for p in proposals['selected_case_contexts']]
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


def local_recorder():
    path = Path(__file__).with_name('record_production_decision.py')
    spec = importlib.util.spec_from_file_location('_rev16_transparent_recorder', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def inspect_raw(plan, case, proposed, cell, sequence):
    """Execute the unchanged production feature-only function, not an Engine."""
    import numpy as np
    from frankenml_skills import validate_research_action
    from frankenml_exploration import inspect_distributions
    action = validate_research_action(proposed, case['history'], task_type=case['task']['task_type'])
    if action['tool'] != 'inspect_data' or action.get('trial_id') is not None:
        raise ValueError('Bounded inspection accepts only raw inspect_data without trial_id')
    task = case['task']['task_type']; fixture = plan['inspection_fixtures'][task]
    with np.load(checked(fixture['captured_split']), allow_pickle=False) as splits:
        for key, expected in [('train_idx', 'train_index_sha256'), ('valid_idx', 'valid_index_sha256')]:
            if hashlib.sha256(np.asarray(splits[key], dtype='<i8').tobytes()).hexdigest() != fixture[expected]:
                raise ValueError('Captured request and reused TRAIN fixture partitions differ')
    # Pickle is an immutable trusted local TRAIN-only fixture; y keys are never used.
    with checked(fixture['input']).open('rb') as stream: data = pickle.load(stream)
    frames = [data[name] for name in ('X_train', 'X_valid', 'X_test')]
    if [len(frames[0]), len(frames[1])] != [fixture['training_rows'], fixture['validation_rows']]:
        raise ValueError('TRAIN fixture row count differs')
    if len(frames[2]) != fixture['query_rows']: raise ValueError('TRAIN-only query row count differs')
    tic = time.monotonic()
    inspection = inspect_distributions(*frames, action['columns'],
        text_columns=case['task'].get('task_metadata', {}).get('text_columns', []), seed=20261028)
    elapsed = time.monotonic() - tic
    write(cell / 'raw_inspection.json', inspection)
    result_id = 'bounded_raw_inspection_' + task + '_' + str(sequence)
    disclaimer = 'raw TRAIN features; inspection.test = TRAIN-only query fixture, NOT outer test data'
    result = {'trial_id': result_id, 'tool': 'inspect_data', 'status': 'ok', 'score': None, 'utility': None,
        'action': {k: v for k, v in action.items() if k not in ('reason', 'evidence_claims')},
        'scope': 'Bounded production inspect_distributions only. TRAIN fit/validation plus TRAIN-only query fixture; no Engine or actual outer-test execution.',
        'inspection': inspection, 'representation': {'representation': disclaimer,
            'model_training_performed': False, 'transformer_fitted': False, 'fitted_on': None},
        'retrieved_trial_id': None, 'new_training_performed': False, 'model_training_performed': False,
        'evidence_audit': proposed.get('evidence_audit'), 'elapsed_seconds': elapsed,
        'full_engine_execution_claimed': False, 'external_data_read': False, 'labels_used_by_inspector': False,
        'source_fixture': fixture, 'raw_inspection': pin(cell / 'raw_inspection.json'),
        'production_source_sha256': plan['source_sha256']['frankenml_exploration.py']}
    write(cell / 'bounded_inspection_result.json', result)
    case['context'].setdefault('research_results', []).append(copy.deepcopy(result))
    case.setdefault('bounded_inspection_deliveries', []).append({'trial_id': result_id, 'disclaimer': disclaimer,
        'source_result': pin(cell / 'bounded_inspection_result.json')})
    case['source'].setdefault('executed_bounded_inspections', []).append(pin(cell / 'bounded_inspection_result.json'))
    return pin(cell / 'bounded_inspection_result.json')


def replay(args):
    """Replay saved rev15 call5 under current admission, with network blocked."""
    plan = verify_plan(args.plan, 10)
    output = Path(plan['outputs']['offline_replay']); output.mkdir(parents=True, exist_ok=False)
    result = {'schema': 'v41_rev16_child_metadata_offline_replay_v1', 'status': 'FAIL',
        'plan': pin(args.plan), 'candidate_archive': plan['candidate_archive'], 'actor': actor_identity(),
        'api_calls': 0, 'fits': 0, 'external_data_read': False,
        'scope': 'Current production envelope/admission of exact saved response and saved request facts. No new provider request or full Engine execution.'}
    source = output / 'source_snapshot'; source.mkdir()
    with zipfile.ZipFile(checked(plan['candidate_archive'])) as archive: archive.extractall(source)
    sys.path.insert(0, str(source))
    try:
        import frankenml_llm as llm
        case = next(c for c in cases() if c['task']['task_type'] == 'regression')
        logs = [json.loads(line) for line in checked(case['source']['logs']).read_text().splitlines()]
        request = next(r for r in logs if r['event'] == 'request' and r['call'] == 5)
        capture = next(r for r in logs if r['event'] == 'request_context' and r['call'] == 5)
        response = next(r for r in logs if r['event'] == 'response' and r['call'] == 5)
        raw = response.get('response', response.get('response_excerpt'))
        obj = llm._extract_json(raw)
        incident = read(checked(plan['historical_child_metadata_incident']))
        assert obj['candidates'] == incident['original_raw_proposal']
        assert response['status'] == 'ok'  # Transport succeeded; the original failure was semantic.
        assert set(obj['candidates']['overrides']) == {'features', 'hypothesis', 'evidence_claims'}
        result['historical_error_preserved'] = incident['original_error']
        result['historical_transport_status'] = response['status']
        result['historical_context'] = case['source']
        result['raw_response_sha256'] = hashlib.sha256(raw.encode()).hexdigest()
        result['envelope_receipt'] = llm.planner_envelope_receipt(obj)
        with patch.object(socket.socket, 'connect', side_effect=AssertionError('offline network forbidden')), \
             patch.object(socket, 'create_connection', side_effect=AssertionError('offline network forbidden')), \
             patch.dict(os.environ, {'OPENAI_API_KEY': 'offline-placeholder', 'OPENAI_MODEL': 'mimo-v2.6-flash',
                'OPENAI_BASE_URL': 'https://opencode.ai/zen/go/v1', 'FRANKEN_LLM_WIRE_POLICY': 'fast_json',
                'FRANKEN_LLM_TOOLKIT': '1', 'FRANKEN_LLM_THINKING': 'default', 'FRANKEN_BUDGET_MODE': 'time'}, clear=True):
            planner = llm.Planner(case['task'], output / 'offline_planner', time.monotonic()+120,
                enabled=True, loop='adaptive', budget_mode='time')
            planner._recent_proposal_rejections = copy.deepcopy(case['recent_proposal_rejections'])
            prior = {r.get('record_id') for r in planner._recent_proposal_rejections}
            planner._proposal_rejection_ids = list(prior)
            with patch.object(planner, '_compact_payload', return_value=copy.deepcopy(capture['payload'])):
                gen = planner._propose_steps(case['profile'], case['history'], case['parents'], case['allowance'], case['context'])
                spec = next(gen); assert json.loads(spec.payload_json) == capture['payload']
                planner._last_successful_request = {'call': 5, 'request_sha256': request['request_sha256'],
                    'observed_facts_sha256': request['evidence_summary']['observed_facts_sha256']}
                try: extra = gen.send(obj)
                except StopIteration as done: accepted = done.value or []
                else: raise AssertionError('Unexpected extra role: ' + extra.purpose)
            actions = planner.pending_research_actions
            rejects = [r for r in planner._recent_proposal_rejections if r.get('record_id') not in prior]
            assert len(accepted) == 1 and not actions
            candidate = accepted[0]
            assert candidate['family'] == incident['counterfactual']['resolved_family']
            assert candidate['evidence_audit']['passed'] is True
            assert candidate['hypothesis'] == obj['candidates']['overrides']['hypothesis']
            assert candidate['evidence_claims'] == obj['candidates']['overrides']['evidence_claims']
            requested_history = obj['candidates']['overrides']['features']['temporal_history']
            accepted_history = candidate['features']['temporal_history']
            assert {key: accepted_history[key] for key in requested_history} == requested_history
            canonical, operations = llm.normalize_child_metadata_wire_proposal(obj['candidates'])
            assert canonical == incident['counterfactual']['canonical_proposal']
            provenance = candidate['proposal_provenance']['child_metadata_canonicalization']
            digest = lambda v: hashlib.sha256(json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
            assert provenance['raw_proposal_sha256'] == digest(obj['candidates'])
            assert provenance['canonical_proposal_sha256'] == digest(canonical)
            assert provenance['operations'] == operations
            assert not rejects and planner._terminal_admission_failure is None and planner.calls == 0
            result.update(status='PASS', accepted_candidates=accepted, accepted_actions=[],
                exact_executable_feature_patch_preserved=True, exact_hypothesis_preserved=True,
                exact_claims_preserved=True, citations_checked_against_original_request=True,
                current_admission_passed=True, old_receipts_modified=False)
    except Exception as exc:
        result.update(error_type=type(exc).__name__, safe_reason=str(exc)[:500])
    write(output / 'summary.json', result)
    print(json.dumps({'summary': pin(output / 'summary.json'), 'status': result['status']}))
    return 0 if result['status'] == 'PASS' else 1


def run(args):
    plan = verify_plan(args.plan, 250)
    replay_path = Path(plan['outputs']['offline_replay']) / 'summary.json'; prior_replay = read(replay_path)
    if prior_replay['status'] != 'PASS' or prior_replay['plan'] != pin(args.plan): raise ValueError('Exact offline repair replay has not passed')
    stage = args.action; output = Path(plan['outputs'][stage]); output.mkdir(parents=True, exist_ok=False)
    candidate = checked(plan['candidate_archive']); source = output / 'source_snapshot'; source.mkdir()
    with zipfile.ZipFile(candidate) as archive: archive.extractall(source)
    sys.path.insert(0, str(source))
    selected = cases() if stage == 'proposals' else feedback_cases(plan)
    write(output / 'started.json', {'plan': pin(args.plan), 'candidate_archive': plan['candidate_archive'],
        'actor': actor_identity(), 'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'stage': stage, 'helper': pin(__file__), 'recorder': plan['decision_recorder'], 'offline_replay': pin(replay_path),
        'planned_cases': [c['id'] for c in selected], 'automatic_retry': False, 'fits': 0, 'external_data_read': False})
    env = read(args.credentials)
    if env.get('OPENAI_MODEL') != 'mimo-v2.6-flash': raise ValueError('Unexpected provider model')
    recorder = local_recorder(); rows = []; final_records = []; contexts = []; tool_records = []; errors = []; feedback_reviews = []
    for case in selected:
        for decision in range(1, (2 if stage == 'proposals' else 1) + 1):
            verify_plan(args.plan, 125)
            decision_root = output / ('decision_' + str(decision).zfill(2)); decision_root.mkdir(exist_ok=True)
            row = recorder.one(env, case, decision_root); cell = decision_root / case['id']
            rows.append(row)
            stage_passed = row['passed']
            if stage == 'feedback':
                classifier_path = checked(plan['feedback_classifier'])
                spec = importlib.util.spec_from_file_location('_rev16_feedback_classifier', classifier_path)
                classifier = importlib.util.module_from_spec(spec); spec.loader.exec_module(classifier)
                gate_path = cell / 'pre_http_delivery_gate.json'
                gate = read(gate_path) if gate_path.exists() else {}
                assessment = classifier.classify(row, gate)
                assessment.update(raw_receipt=pin(cell / 'receipt.json'), classifier=plan['feedback_classifier'],
                    pre_http_gate=pin(gate_path) if gate_path.exists() else None,
                    scope='First reply after fresh numeric feedback only; no follow-up training or repeat request.')
                write(cell / 'feedback_stage_assessment.json', assessment)
                feedback_reviews.append(pin(cell / 'feedback_stage_assessment.json'))
                stage_passed = assessment['feedback_chain_confirmed']
            if not stage_passed:
                errors.append({'case': case['id'], 'receipt': pin(cell / 'receipt.json')}); break
            if stage != 'proposals' or row.get('accepted') or row.get('valid_stop'):
                break
            actions = row.get('actions', [])
            if len(actions) == 1 and actions[0].get('tool') == 'inspect_data' and actions[0].get('trial_id') is None:
                try:
                    tool_records.append(inspect_raw(plan, case, actions[0], cell, decision))
                except Exception as exc:
                    failure = {'status': 'FAIL', 'error_type': type(exc).__name__, 'safe_reason': str(exc)[:500],
                        'receipt': pin(cell / 'receipt.json'), 'api_calls': 0, 'fits': 0, 'external_data_read': False}
                    write(cell / 'inspection_failure.json', failure); errors.append(failure); break
                # A second chosen inspection is actually executed, then bounded branch ends.
                if decision == 2: break
            else:
                write(cell / 'tool_not_executed.json', {'status': 'BOUNDED_SCOPE_NOT_EXECUTED',
                    'selected_tools': [a.get('tool') for a in actions], 'reason': 'Only raw inspect_data is executable in this bounded helper.',
                    'substitution': False, 'fits': 0, 'api_calls': 0})
                break
        final_records.append(pin(cell / 'receipt.json'))
        contexts.append(pin(cell / 'case_context.json'))
        if errors: break
    raw_passed = all(r['passed'] for r in rows)
    passed = not errors and len(final_records) == len(selected) and (raw_passed if stage == 'proposals' else all(read(checked(p))['feedback_chain_confirmed'] for p in feedback_reviews))
    trainable = stage == 'proposals' and passed and all(len(read(checked(p)).get('accepted', [])) == 1 and not read(checked(p)).get('actions') for p in final_records)
    status = 'PASS' if passed and (stage == 'feedback' or trainable) else ('CONTRACT_PASS_NOT_TRAINABLE' if passed else 'FAIL')
    summary = {'schema': 'v41_rev16_feature_contract_live_contract_v1', 'stage': stage, 'status': status,
        'candidate_sha256': plan['candidate_archive']['sha256'], 'source_sha256': inventory(candidate), 'bounded_call_plan': pin(args.plan),
        'actual_live_calls': sum(r.get('actual_live_calls', 0) for r in rows), 'all_production_accepted': raw_passed,
        'raw_recorder_all_passed': raw_passed, 'feedback_stage_assessments': feedback_reviews,
        'all_feedback_chains_confirmed': passed if stage == 'feedback' else None,
        'raw_novelty_failures_preserved': sum(not r['passed'] for r in rows) if stage == 'feedback' else 0,
        'both_trainable': trainable, 'max_batch_obeyed': all(r.get('max_batch_obeyed') for r in rows),
        'raw_rejections': sum(r.get('raw_rejections', 0) for r in rows), 'errors': errors,
        'no_pending_duplicates': all(r.get('no_pending_duplicates') for r in rows),
        'median_wall_seconds': statistics.median(r['wall_seconds'] for r in rows), 'sum_wall_seconds': sum(r['wall_seconds'] for r in rows),
        'records': final_records, 'selected_case_contexts': contexts,
        'decision_records': [r['case_context'] | {'receipt': pin(Path(r['case_context']['path']).parent / 'receipt.json')} for r in rows],
        'executed_inspections': tool_records, 'fits': 0, 'external_data_read': False,
        'quality_claim': False, 'automatic_retry': False, 'limitations': plan['limitations']}
    summary.update(live_provider_calls=summary['actual_live_calls'], schema_rejections=summary['raw_rejections'], evidence_files=summary['records'])
    write(output / 'summary.json', summary); print(json.dumps({'summary': pin(output / 'summary.json'), 'status': status}))
    return 0 if status == 'PASS' else (2 if status == 'CONTRACT_PASS_NOT_TRAINABLE' else 1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=['prepare', 'offline-replay', 'proposals', 'feedback'])
    parser.add_argument('--candidate'); parser.add_argument('--candidate-sha256'); parser.add_argument('--output-root')
    parser.add_argument('--host-incarnation-proof'); parser.add_argument('--runtime-verification')
    parser.add_argument('--output'); parser.add_argument('--plan'); parser.add_argument('--credentials'); args = parser.parse_args()
    if args.action == 'prepare': prepare(args)
    elif args.action == 'offline-replay': raise SystemExit(replay(args))
    else: raise SystemExit(run(args))
