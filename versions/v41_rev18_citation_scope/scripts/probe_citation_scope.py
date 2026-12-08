"""One fresh rev18 decision and one numeric reply per task; max four HTTP calls.
Preparation is metadata-only. No-action/tools/ordinary duplicate decisions are
contract-valid but not trainable; no replacement, retry or follow-up fit occurs.
"""
import argparse, copy, datetime, hashlib, importlib.util, json, os, statistics, sys, time, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'versions/v41_rev13_parent_contract/scripts'
PINS = {'probe_parent_contract.py':'b99b9d6ffe0889eec2fe903719e68c3d0afe3a2a091570e7d327cef7ae53e7f4',
        'probe_numeric_feedback.py':'7f7c7283f4cc706551b3ca0135a2fad1252b67e5756b9bcc49dbd54cb9cabd6e'}
PARENT = ROOT / 'submissions/frankenml_solution_v41_rev17_empty_decision_wire_candidate_flat.zip'
PARENT_SHA = '1976ce96782f9aaa23268a1ecf65fabbd81a8e381e050e84159806035b93ed16'
CANDIDATE = ROOT / 'submissions/frankenml_solution_v41_rev18_citation_scope_candidate_flat.zip'
CANDIDATE_SHA = 'eab3991f212c0cf759975c23f1dcaae6c7996002022baddb94d40b303502035e'
PRIOR = ROOT / 'experiments/v41_rev12_three_hour_20261025'
VALIDATION = ROOT / 'versions/v41_rev18_citation_scope/validation'
EXPECTED_HOST = {'boot_id':'33efb4b9-4597-4cf8-b652-56cc149cdcc8','namespace':'pid:[4026532218]'}
FIXED_DEADLINE = '2026-10-26T00:53:43.616599+00:00'
CASE_SPECS = [('regression_latest_measured_context','v41_rev12_three_hour_20261025','original_regression',23),
              ('classification_citation_failure_context','v41_rev12_three_hour_20261025','original_classification_shift',10)]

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
    spec = importlib.util.spec_from_file_location('_rev18_' + path.stem, path)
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
    spec = importlib.util.spec_from_file_location('_rev18_transparent_recorder', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def verify_authorization(record):
    value = read(checked(record)); phase = value.get('bounded_phase', {})
    assert value['schema'] == 'v41_rev18_user_workflow_authorization_v1'
    assert value['authorization_origin'] == 'latest_direct_user_message' and value['user_explicitly_authorized'] is True
    assert value['user_quote'] == 'Проверить и затем запустить на 3 часа'
    assert value['candidate'] == pin(CANDIDATE)
    assert phase['authorized'] and phase['maximum_live_calls'] == 4
    assert phase['maximum_model_training_operations'] == 6 and phase['maximum_full_train_refits'] == 2
    assert phase['automatic_retry'] is False and phase['resume'] is False and phase['outer_data_read'] is False
    assert phase['source_cases'] == {'original_regression': 23, 'original_classification_shift': 10}
    assert phase['source_series'] == PRIOR.name
    assert datetime.datetime.fromisoformat(phase['fixed_deadline_utc']) == datetime.datetime.fromisoformat(FIXED_DEADLINE)
    assert value['new_full_wave_clock_started'] is False and value['new_full_wave_deadline_created'] is False
    checked(value['historical_authorization'])
    return value


def verify_host_and_runtime(host_record, runtime_record):
    current = host(); assert current == EXPECTED_HOST and Path('/proc/1/comm').read_text().strip() == 'systemd'
    proof = read(checked(host_record)); runtime = read(checked(runtime_record))
    assert proof['schema'] == 'v41_rev18_independent_prevalidation_host_identity_review_v1'
    assert proof['status'] == 'PASS_HOST_AND_PRIOR_RETIREMENT'
    assert {k: proof['host'][k] for k in current} == current and proof['host']['pid1_name'] == 'systemd'
    assert proof['candidate'] == pin(CANDIDATE) and proof['exact_archive_matches58_source_files']
    assert proof['old_owned_identities'] == 87 and proof['old_watcher_identities'] == 1 and proof['total_checked'] == 88
    assert proof['all_prior_identities_retired'] and len(proof['identity_checks']) == 88
    for row in proof['identity_checks']:
        assert row['same_identity_exists'] is False and not same(row['identity'])
    for key in ('candidate', 'qualifier', 'source_review', 'qualifier_review', 'prior_cancellation'): checked(proof[key])
    assert runtime['schema'] == 'v41_rev18_fresh_runtime_verification_v1' and runtime['status'] == 'PASS'
    assert {k:runtime['current_host'][k] for k in current} == current and runtime['current_host']['pid1_comm'] == 'systemd'
    assert runtime['full_runtime_inventory_verified'] is True and runtime['runtime_unchanged'] is True
    assert all(runtime[k] == 0 for k in ('api_calls','fits','constructors')) and runtime['outer_data_read'] is False
    checked(runtime['runtime_seal']); checked(runtime['verifier'])
    assert {k:runtime['runtime_identity'][k] for k in ('path','sha256')} == runtime['runtime_seal']
    assert runtime['runtime_identity']['base_venv'] == '/home/lockr/.cache/frankenml_v29_validation_runtime_20261023'
    return current


def verify_previous_cancellation(record, protocol_record):
    review = read(checked(record)); protocol = read(checked(protocol_record))
    assert review['schema'] == 'v41_rev12_independent_cancellation_identity_review_v1'
    assert review['status'] == 'PASS_OWNED_RETIREMENT_VERIFIED' and review['protocol_sha256'] == protocol_record['sha256']
    assert {k:review['host'][k] for k in EXPECTED_HOST} == EXPECTED_HOST
    assert protocol['host_namespace']['boot_id'] == EXPECTED_HOST['boot_id']
    assert protocol['host_namespace']['pid_namespace'] == EXPECTED_HOST['namespace']
    assert review['owned_count'] == 87 and review['watcher_count'] == 1 and review['total_checked'] == 88
    assert review['all_owned_processes_retired'] and review['watcher_retired']
    return review


def prepare(args):
    authorization = pin(args.authorization); auth = verify_authorization(authorization)
    current = verify_host_and_runtime(pin(args.host_review), pin(args.runtime_verification))
    assert sha(CANDIDATE) == CANDIDATE_SHA and sha(PARENT) == PARENT_SHA
    inventory_now, inventory_prior = inventory(CANDIDATE), inventory(PARENT)
    assert set(inventory_now) == set(inventory_prior)
    assert [n for n in sorted(inventory_now) if inventory_now[n] != inventory_prior[n]] == ['frankenml_llm.py']
    prior_protocol = pin(PRIOR/'comparison_three_hour/comparison_plan.json')
    prior_review = pin(PRIOR/'independent_cancellation_identity_verified_001.json')
    verify_previous_cancellation(prior_review, prior_protocol)
    retired_path, watcher_path = PRIOR/'live_tracing/fail_stop_retired.json', PRIOR/'live_tracing/registration.json'
    retired, watcher = read(retired_path), read(watcher_path)
    assert retired['all_owned_processes_retired'] and not retired['remaining']
    assert not any(same(i) for i in retired['owned_processes'] + [watcher['process']])
    for name in PINS: load_recorder(name)
    case_inputs = cases(); out = Path(args.output_root).resolve()
    assert out.is_relative_to(VALIDATION) and not out.exists() and not Path(args.output).exists()
    plan = {'schema':'v41_rev18_bounded_repair_call_plan_v1', 'status':'PREPARED_NOT_EXECUTED',
        'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'candidate_archive':pin(CANDIDATE), 'source_sha256':inventory_now, 'parent_archive':pin(PARENT),
        'host':current, 'host_review':pin(args.host_review), 'runtime_verification':pin(args.runtime_verification),
        'workflow_authorization':authorization, 'fixed_deadline_utc':auth['bounded_phase']['fixed_deadline_utc'],
        'helper':pin(__file__), 'execution_helper':pin(Path(__file__).with_name('validate_execution.py')),
        'decision_recorder':pin(Path(__file__).with_name('record_production_decision.py')),
        'feedback_classifier':pin(Path(__file__).with_name('feedback_receipt.py')),
        'independent_live_review_helper':pin(Path(__file__).with_name('review_live_contract.py')),
        'historical_recorders':[pin(BASE/name) for name in PINS],
        'captured_run_protocol':prior_protocol, 'independent_previous_retirement':prior_review,
        'previous_retirement':pin(retired_path), 'previous_watcher':pin(watcher_path),
        'case_sources':[c['source'] for c in case_inputs], 'inspection_fixtures':inspection_fixture_metadata(case_inputs),
        'outputs':{'proposals':str(out/'live_feature_contract_001'),'training':str(out/'actual_feature_contract_001'),
                   'feedback':str(out/'live_numeric_feedback_001')},
        'resource_limits':{'api_calls_proposals_max':2,'api_calls_feedback_max':2,'api_calls_total_max':4,
            'decisions_per_task_max':1,'sdk_retries':0,'absolute_request_seconds':120,
            'worker_seconds':180,'suite_seconds':600,'cpu_pool':[15],'threads':1,'rss_mib':8192},
        'new_full_wave_started':False,'new_full_wave_clock_started':False,'clock_extended':False,
        'fits':0,'api_calls':0,'external_data_read':False,'quality_claim':False,
        'context_change':'One fresh free decision from each exact saved context: latest regression23 and failing classification10. Current production builds its own final facts/citation scope; old responses are not altered or retried.',
        'planned_stages':['One first proposal/task, no second proposal or code-generation role.',
            'Only both independently accepted trainable novel recipes permit6TRAIN fits including2windows/2refits/6reloads.',
            'After exact retirement and independent training review, one first numeric feedback reply/task. No follow-up training.'],
        'limitations':'Valid no-action, tool choice or ordinary measured/pending duplicate is CONTRACT_PASS_NOT_TRAINABLE. No automatic recipe replacement/retry. Any separately authorized recorded-component plan must preserve this result and share the same4call/6operation caps. TRAIN-only development checks, not fullwave or outer quality.'}
    write(args.output, plan); print(json.dumps({'plan':pin(args.output),'status':plan['status']}))


def verify_plan(path, reserve):
    plan = read(path); assert plan['schema'] == 'v41_rev18_bounded_repair_call_plan_v1'
    auth = verify_authorization(plan['workflow_authorization'])
    assert plan['fixed_deadline_utc'] == auth['bounded_phase']['fixed_deadline_utc']
    deadline = datetime.datetime.fromisoformat(plan['fixed_deadline_utc']).timestamp()
    assert time.time() + reserve < deadline, 'Insufficient authorized bounded time'
    assert plan['host'] == verify_host_and_runtime(plan['host_review'], plan['runtime_verification'])
    verify_previous_cancellation(plan['independent_previous_retirement'], plan['captured_run_protocol'])
    for key in ('candidate_archive','parent_archive','helper','execution_helper','decision_recorder','feedback_classifier',
                'independent_live_review_helper','previous_retirement','previous_watcher'): checked(plan[key])
    assert checked(plan['helper']) == Path(__file__).resolve()
    assert plan['candidate_archive'] == pin(CANDIDATE) and sha(CANDIDATE) == CANDIDATE_SHA
    assert plan['parent_archive'] == pin(PARENT) and sha(PARENT) == PARENT_SHA
    assert inventory(CANDIDATE) == plan['source_sha256']
    for record in plan['historical_recorders']: checked(record)
    for fixture in plan['inspection_fixtures'].values():
        for key in ('input','captured_split','source_plan'): checked(fixture[key])
    assert [c['source'] for c in cases()] == plan['case_sources']
    assert plan['resource_limits'] == {'api_calls_proposals_max':2,'api_calls_feedback_max':2,'api_calls_total_max':4,
        'decisions_per_task_max':1,'sdk_retries':0,'absolute_request_seconds':120,
        'worker_seconds':180,'suite_seconds':600,'cpu_pool':[15],'threads':1,'rss_mib':8192}
    retired, watcher = read(checked(plan['previous_retirement'])), read(checked(plan['previous_watcher']))
    assert retired['all_owned_processes_retired'] and not retired['remaining']
    assert not any(same(i) for i in retired['owned_processes']+[watcher['process']])
    return plan


def proposal_assessment(row, classifier):
    # Reuse the strict semantic/novelty classification without pretending this
    # first proposal is a numeric-feedback response. No delivery gate fabricated.
    base = classifier.classify(row, {})
    valid = base['production_semantic_admission_passed'] and (
        row.get('passed') is True or base['ordinary_novelty_duplicate_only'])
    trainable = (valid and row.get('passed') is True and base['bounded_novelty_passed']
        and len(row.get('accepted',[])) == 1 and not row.get('actions') and not row.get('valid_stop'))
    return {'contract_valid':valid,'trainable':trainable,'valid_no_action':row.get('valid_stop') is True,
        'ordinary_duplicate_only':base['ordinary_novelty_duplicate_only'],'raw_recorder_passed':row.get('passed'),
        'raw_receipt_modified':False,'recipe_substituted':False,'retry_performed':False,
        'research_action_unexecuted':bool(row.get('actions'))}


def verify_stage_review(path, plan_path, stage):
    value = read(path)
    if stage == 'proposals':
        assert value['status'] == 'PASS_BOUNDED_STAGE_SOURCE_REVIEW'
        assert value['bounded_call_plan'] == pin(plan_path)
    else:
        assert value['status'] == 'PASS_BOUNDED_TRAINING_REVIEW'
        plan = read(plan_path); training = Path(plan['outputs']['training'])
        assert value['bounded_call_plan'] == pin(plan_path) and value['training_summary'] == pin(training/'summary.json')
        assert value['training_retirement'] == pin(training/'process_retired.json')
    assert value['evidence_files']
    for record in value['evidence_files']: checked(record)
    return value


def run(args):
    plan = verify_plan(args.plan, 250); stage=args.action
    verify_stage_review(args.independent_stage_review, args.plan, stage)
    output = Path(plan['outputs'][stage]); output.mkdir(parents=True, exist_ok=False)
    write(output/'started.json', {'plan':pin(args.plan),'candidate_archive':plan['candidate_archive'],
        'actor':actor_identity(),'stage':stage,'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'helper':pin(__file__),'recorder':plan['decision_recorder'],'independent_stage_review':pin(args.independent_stage_review),
        'automatic_retry':False,'maximum_first_calls':2,'fits':0,'external_data_read':False})
    source=output/'source_snapshot';source.mkdir()
    with zipfile.ZipFile(checked(plan['candidate_archive'])) as archive:archive.extractall(source)
    sys.path.insert(0,str(source))
    selected=cases() if stage=='proposals' else feedback_cases(plan)
    if stage=='feedback':
        prior=read(Path(plan['outputs']['proposals'])/'summary.json')
        assert prior['actual_live_calls']==2 and prior['both_trainable'] and prior['status']=='PASS'
        assert not same(read(Path(plan['outputs']['proposals'])/'started.json')['actor'])
    recorder=local_recorder(); classifier_path=checked(plan['feedback_classifier'])
    spec=importlib.util.spec_from_file_location('_rev18_feedback_receipt',classifier_path)
    classifier=importlib.util.module_from_spec(spec);spec.loader.exec_module(classifier)
    env=read(args.credentials); assert env.get('OPENAI_MODEL')=='mimo-v2.6-flash'
    rows=[];assessments=[];contexts=[];errors=[]
    for case in selected:
        verify_plan(args.plan,125)
        decision_root=output/'decision_01';decision_root.mkdir(exist_ok=True)
        row=recorder.one(env,case,decision_root);cell=decision_root/case['id'];rows.append(row)
        gate_path=cell/'pre_http_delivery_gate.json';gate=read(gate_path) if gate_path.exists() else {}
        assessment=(proposal_assessment(row,classifier) if stage=='proposals' else classifier.classify(row,gate))
        assessment.update(raw_receipt=pin(cell/'receipt.json'),classifier=plan['feedback_classifier'],
            scope='One first response for this task/stage. No extra request, substituted recipe or follow-up training.')
        write(cell/'stage_assessment.json',assessment);assessments.append(pin(cell/'stage_assessment.json'))
        contexts.append(pin(cell/'case_context.json'))
        passed=assessment['contract_valid'] if stage=='proposals' else assessment['feedback_chain_confirmed']
        if not passed:errors.append({'case':case['id'],'receipt':pin(cell/'receipt.json')});break
    raw_passed=all(r.get('passed') is True for r in rows)
    passed=not errors and len(rows)==2
    trainable=stage=='proposals' and passed and all(read(checked(p))['trainable'] for p in assessments)
    status='PASS' if passed and (stage=='feedback' or trainable) else ('CONTRACT_PASS_NOT_TRAINABLE' if passed else 'FAIL')
    records=[pin(output/'decision_01'/r['case']/'receipt.json') for r in rows]
    summary={'schema':'v41_rev18_feature_contract_live_contract_v1','stage':stage,'status':status,
        'candidate_sha256':plan['candidate_archive']['sha256'],'source_sha256':inventory(CANDIDATE),'bounded_call_plan':pin(args.plan),
        'actual_live_calls':sum(r.get('actual_live_calls',0) for r in rows),'all_production_accepted':raw_passed,
        'raw_recorder_all_passed':raw_passed,'all_stage_contracts_passed':passed,
        'stage_assessments':assessments,'both_trainable':trainable,
        'max_batch_obeyed':all(r.get('max_batch_obeyed') for r in rows),'raw_rejections':sum(r.get('raw_rejections',0) for r in rows),
        'raw_novelty_failures_preserved':sum(not r.get('passed') for r in rows),'errors':errors,
        'no_pending_duplicates':all(r.get('no_pending_duplicates') for r in rows),
        'median_wall_seconds':statistics.median(r['wall_seconds'] for r in rows),'sum_wall_seconds':sum(r['wall_seconds'] for r in rows),
        'records':records,'selected_case_contexts':contexts,
        'decision_records':[r['case_context']|{'receipt':records[i]} for i,r in enumerate(rows)],
        'fits':0,'external_data_read':False,'quality_claim':False,'automatic_retry':False,
        'new_full_wave_started':False,'limitations':plan['limitations']}
    summary.update(live_provider_calls=summary['actual_live_calls'],schema_rejections=summary['raw_rejections'],evidence_files=records)
    assert summary['actual_live_calls'] <=2
    summary['cumulative_validation_live_calls']=summary['actual_live_calls']+(2 if stage=='feedback' else 0)
    assert summary['cumulative_validation_live_calls']<=4
    write(output/'summary.json',summary);print(json.dumps({'summary':pin(output/'summary.json'),'status':status}))
    return 0 if status=='PASS' else 2 if status=='CONTRACT_PASS_NOT_TRAINABLE' else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','proposals','feedback'])
    parser.add_argument('--authorization');parser.add_argument('--host-review');parser.add_argument('--runtime-verification')
    parser.add_argument('--output-root');parser.add_argument('--output');parser.add_argument('--plan')
    parser.add_argument('--credentials');parser.add_argument('--independent-stage-review')
    args=parser.parse_args()
    if args.action=='prepare':prepare(args)
    else:raise SystemExit(run(args))
