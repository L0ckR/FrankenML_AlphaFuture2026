"""Fresh regression plus deterministic latest completed historical classification.
All original no-action receipts remain unchanged. Metadata preparation and saved
response replay are separate from six TRAIN operations and two numeric replies.
"""
from pathlib import Path
import argparse, copy, datetime, hashlib, importlib.util, json, os, socket, sys, time, zipfile
from unittest.mock import patch
ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'versions/v41_rev18_citation_scope'
FIXED_DEADLINE = '2026-10-26T00:53:43.616599+00:00'

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def pin(path): return {'path': str(Path(path).resolve()), 'sha256': sha(path)}

def read(path): return json.loads(Path(path).read_text())

def checked(record):
    path = Path(record['path']).resolve()
    if sha(path) != record['sha256']: raise ValueError('Pinned evidence changed: ' + str(path))
    return path

def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False); stream.write('\n')

def source_records(cell, archive, mode):
    receipt = read(cell / 'receipt.json')
    assert receipt['passed'] and receipt['production_admission_passed']
    assert receipt['actual_live_calls'] == receipt['sdk_delegate_invocations'] == 1
    assert len(receipt['accepted']) == 1 and not receipt['actions']
    assert receipt['citations_bound'] and receipt['parent_capabilities_source_bound'] and not receipt['raw_rejections']
    assert receipt['terminal_admission_failure'] is None
    return {'mode': mode, 'original_candidate_archive': pin(archive),
        'receipt': pin(cell / 'receipt.json'), 'case_context': pin(cell / 'case_context.json'),
        'payload': pin(cell / 'payload.json'), 'native_body': pin(cell / 'native_body.json'),
        'events': pin(cell / 'planner/llm_events.jsonl'), 'pre_http_gate': pin(cell / 'pre_http_delivery_gate.json')}


def original(): return load(Path(__file__).with_name('probe_citation_scope.py'), '_rev18_original_bounded')


def latest_historical(case):
    finished = {r['trial_id']: r['wall_time'] for r in map(json.loads, checked(case['source']['events']).read_text().splitlines())
                if r.get('event') == 'trial_complete'}
    eligible = [r for r in case['history'] if r.get('origin') == 'llm' and r.get('status') == 'ok'
                and r['trial_id'] in finished and finished[r['trial_id']] < case['source']['captured_time']]
    assert eligible, 'No prior completed LLM classification component'
    winner = max(eligible, key=lambda r: (finished[r['trial_id']], r['trial_id']))
    return copy.deepcopy(winner), finished[winner['trial_id']]


def recorded_planner_candidate(case, historic):
    call = historic['candidate']['proposal_provenance']['call']
    matches = [c for row in map(json.loads, checked(case['source']['logs']).read_text().splitlines())
               if row.get('event') == 'proposals' for c in row.get('accepted', [])
               if c.get('proposal_provenance', {}).get('call') == call]
    assert len(matches) == 1
    saved = copy.deepcopy(matches[0]); saved.pop('effective_config', None)
    assert saved == historic['candidate'], 'Measured trial differs from original admitted recipe'
    return matches[0]


def require_original_outcome(summary, review):
    assert summary['status'] == review['status'] == 'CONTRACT_PASS_NOT_TRAINABLE'
    assert summary['actual_live_calls'] == 2 and summary['both_trainable'] is False
    assert review['actor_retired'] is True
    receipts = {read(checked(p))['case']: read(checked(p)) for p in summary['records']}
    reg = receipts['regression_latest_measured_context']; cls = receipts['classification_citation_failure_context']
    assert reg['passed'] and len(reg['accepted']) == 1 and reg['actions'] == []
    assert cls['valid_stop'] and cls['passed'] and cls['accepted'] == [] and cls['actions'] == []
    assert sum(r['actual_live_calls'] for r in receipts.values()) == 2


def component_provenance(sources):
    assert set(sources) == {'regression', 'classification'}
    assert sources['regression']['mode'] == 'fresh_current_revision_decision'
    assert sources['classification']['mode'] == 'recorded_prior_revision_response_replay'
    return {t: {'mode': s['mode'], 'original_candidate_archive': s['original_candidate_archive'],
                'fresh_current_proposal': t == 'regression',
                'source_response_replayed_without_http': True,
                'source_receipt': s.get('receipt'), 'historical_trial_id': s.get('historical_trial_id'),
                'historical_call': s.get('historical_call')}
            for t, s in sources.items()}


def prepare(args):
    old = original(); prior = old.verify_plan(args.bounded_plan, 900)
    summary_path = Path(prior['outputs']['proposals']) / 'summary.json'; summary = read(summary_path)
    review_path = Path(args.noaction_review).resolve(); review = read(review_path)
    require_original_outcome(summary, review)
    assert review['candidate_sha256'] == prior['candidate_archive']['sha256'] and review['live_summary'] == pin(summary_path)
    for r in review['evidence_files']: checked(r)
    reg_cell = Path(prior['outputs']['proposals']) / 'decision_01/regression_latest_measured_context'
    cls_cell = Path(prior['outputs']['proposals']) / 'decision_01/classification_citation_failure_context'
    current_case = read(cls_cell / 'case_context.json'); historic, finished = latest_historical(current_case)
    call = historic['candidate']['proposal_provenance']['call']
    assert historic['trial_id'] == 't012_dd676002' and call == 9
    old.CASE_SPECS = [('classification_recorded_component_context', old.PRIOR.name, 'original_classification_shift', call)]
    recorded_case = old.cases()[0]
    assert historic not in recorded_case['history']
    sources = {'regression': source_records(reg_cell, checked(prior['candidate_archive']), 'fresh_current_revision_decision'),
        'classification': {'mode': 'recorded_prior_revision_response_replay', 'original_candidate_archive': prior['parent_archive'],
            'historical_trial_id': historic['trial_id'], 'historical_call': call, 'historical_completed_utc_timestamp': finished,
            'selection_rule': 'Latest completed successful LLM-origin trial in the exact captured call10 history; completion timestamp, never score.',
            'selected_historical_trial': historic, 'recorded_planner_candidate': recorded_planner_candidate(current_case, historic),
            'case_context_value': recorded_case,
            'original_noaction_receipt': pin(cls_cell/'receipt.json'), 'original_noaction_case_context': pin(cls_cell/'case_context.json'),
            'source': current_case['source']}}
    out = Path(args.output).resolve(); root = Path(args.output_root).resolve()
    assert out.is_relative_to(BASE/'validation') and root.is_relative_to(BASE/'validation')
    assert not out.exists() and not root.exists()
    plan = {'schema': 'v41_rev18_separate_component_plan_v1', 'status': 'PREPARED_NOT_EXECUTED',
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'original_bounded_plan': pin(args.bounded_plan), 'original_not_trainable_summary': pin(summary_path),
        'independent_noaction_review': pin(review_path), 'candidate_archive': prior['candidate_archive'],
        'source_sha256': prior['source_sha256'], 'component_sources': sources, 'component_provenance': component_provenance(sources),
        'helper': pin(__file__), 'execution_helper': pin(Path(__file__).with_name('validate_component_execution.py')),
        'host': prior['host'], 'fixed_deadline_utc': prior['fixed_deadline_utc'], 'inspection_fixtures': prior['inspection_fixtures'],
        'outputs': {'admission': str(root/'offline_admission'), 'training': str(root/'actual_training'), 'feedback': str(root/'numeric_feedback')},
        'bounds': {'fresh_current_calls_already_used': 2, 'new_proposal_calls': 0, 'optional_first_feedback_calls': 2,
            'cumulative_call_cap': 4, 'planned_cumulative_calls': 4, 'physical_training_operations': 6, 'full_refits': 2, 'exact_reloads': 6},
        'new_full_wave_started': False, 'clock_extended': False, 'external_data_read': False,
        'original_no_action_preserved': True, 'quality_claim': False,
        'scope': 'Fresh regression component plus recorded classification recipe replay. No fresh classification proposal or complete fresh classification idea chain is manufactured.'}
    write(out, plan); print(json.dumps({'plan': pin(out), 'status': plan['status']}))


def verify_plan(path, reserve):
    plan = read(path); old = original(); prior = old.verify_plan(checked(plan['original_bounded_plan']), reserve)
    assert plan['schema'] == 'v41_rev18_separate_component_plan_v1' and plan['host'] == prior['host'] == old.host()
    assert plan['fixed_deadline_utc'] == prior['fixed_deadline_utc']
    assert datetime.datetime.fromisoformat(plan['fixed_deadline_utc']) == datetime.datetime.fromisoformat(FIXED_DEADLINE)
    assert plan['candidate_archive'] == prior['candidate_archive'] and plan['source_sha256'] == prior['source_sha256']
    assert plan['inspection_fixtures'] == prior['inspection_fixtures']
    assert checked(plan['helper']) == Path(__file__).resolve(); checked(plan['execution_helper'])
    summary = read(checked(plan['original_not_trainable_summary'])); review = read(checked(plan['independent_noaction_review']))
    require_original_outcome(summary, review)
    assert review['live_summary'] == plan['original_not_trainable_summary'] and review['candidate_sha256'] == plan['candidate_archive']['sha256']
    assert plan['component_provenance'] == component_provenance(plan['component_sources'])
    reg, cls = plan['component_sources']['regression'], plan['component_sources']['classification']
    assert reg['original_candidate_archive'] == prior['candidate_archive'] and cls['original_candidate_archive'] == prior['parent_archive']
    for key, record in reg.items():
        if key != 'mode': checked(record)
    current = read(checked(cls['original_noaction_case_context'])); latest, finished = latest_historical(current)
    assert latest == cls['selected_historical_trial'] and finished == cls['historical_completed_utc_timestamp']
    assert recorded_planner_candidate(current, latest) == cls['recorded_planner_candidate']
    assert cls['historical_trial_id'] == latest['trial_id'] == 't012_dd676002'
    assert cls['historical_call'] == latest['candidate']['proposal_provenance']['call'] == 9
    old.CASE_SPECS = [('classification_recorded_component_context', old.PRIOR.name, 'original_classification_shift', 9)]
    assert old.cases()[0] == cls['case_context_value']
    checked(cls['original_candidate_archive']); checked(cls['original_noaction_receipt'])
    assert plan['bounds'] == {'fresh_current_calls_already_used': 2, 'new_proposal_calls': 0, 'optional_first_feedback_calls': 2,
        'cumulative_call_cap': 4, 'planned_cumulative_calls': 4, 'physical_training_operations': 6, 'full_refits': 2, 'exact_reloads': 6}
    assert not plan['clock_extended'] and not plan['new_full_wave_started'] and plan['original_no_action_preserved']
    for r in review['evidence_files']: checked(r)
    assert not old.same(read(Path(prior['outputs']['proposals'])/'started.json')['actor'])
    return plan


def offline_admission(args):
    plan = verify_plan(args.plan, 120); old = original()
    out = Path(plan['outputs']['admission']); out.mkdir(parents=True, exist_ok=False)
    result = {'schema': 'v41_rev18_separate_component_admission_v1', 'status': 'FAIL', 'plan': pin(args.plan),
        'candidate_archive': plan['candidate_archive'], 'source_sha256': plan['source_sha256'], 'actor': old.actor_identity(),
        'regression_mode': plan['component_sources']['regression']['mode'], 'classification_mode': plan['component_sources']['classification']['mode'],
        'source_receipts': {'regression': plan['component_sources']['regression']['receipt'],
            'classification': plan['component_sources']['classification']['source']['logs']},
        'api_calls': 0, 'fits': 0, 'external_data_read': False, 'fresh_classification_proposal_claimed': False,
        'accepted_components': {}, 'checks': []}
    write(out/'started.json', {'actor': result['actor'], 'plan': pin(args.plan),
        'candidate_archive': plan['candidate_archive'], 'api_calls': 0, 'fits': 0,
        'external_data_read': False, 'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()})
    source = out/'exact_zip'; source.mkdir()
    with zipfile.ZipFile(checked(plan['candidate_archive'])) as z: z.extractall(source)
    sys.path.insert(0, str(source))
    try:
        import numpy as np
        import frankenml_llm as llm
        for task, info in plan['component_sources'].items():
            if task == 'regression':
                receipt = read(checked(info['receipt'])); case = read(checked(info['case_context']))
                logs = list(map(json.loads, checked(info['events']).read_text().splitlines()))
                req = next(r for r in logs if r['event']=='request'); response = next(r for r in logs if r['event']=='response')
                payload = read(checked(info['payload'])); expected = receipt['accepted'][0]
                assert response['response'] == receipt['visible_response'] and req['call'] == response['call'] == 1
                from frankenml_providers import canonical_wire_sha256
                native = read(checked(info['native_body']))
                assert canonical_wire_sha256(native) == receipt['native_body_sha256'] == req['wire_body_sha256']
                assert json.loads(native['messages'][1]['content']) == payload
            else:
                case = copy.deepcopy(info['case_context_value']); logs = list(map(json.loads, checked(info['source']['logs']).read_text().splitlines()))
                req = next(r for r in logs if r['event']=='request' and r.get('call')==info['historical_call'])
                response = next(r for r in logs if r['event']=='response' and r.get('call')==info['historical_call'])
                payload = next(r for r in logs if r['event']=='request_context' and r.get('call')==info['historical_call'])['payload']
                expected = info['recorded_planner_candidate']
                assert req['request_sha256'] == expected['proposal_provenance']['request_sha256']
            assert response['status'] == 'ok'
            assert hashlib.sha256(json.dumps(payload, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()).hexdigest() == req['payload_sha256']
            assert llm.request_evidence_summary(payload)['observed_facts_sha256'] == req['evidence_summary']['observed_facts_sha256']
            obj = llm._extract_json(response['response']); fixture = plan['inspection_fixtures'][task]
            with np.load(checked(case['source']['captured_split']), allow_pickle=False) as split:
                for array, field in [('train_idx','train_index_sha256'),('valid_idx','valid_index_sha256')]:
                    assert hashlib.sha256(np.asarray(split[array], dtype='<i8').tobytes()).hexdigest() == fixture[field]
            with patch.object(socket.socket, 'connect', side_effect=AssertionError('offline network forbidden')), \
                 patch.object(socket, 'create_connection', side_effect=AssertionError('offline network forbidden')), \
                 patch.dict(os.environ, {'OPENAI_API_KEY':'offline-placeholder','OPENAI_MODEL':'mimo-v2.6-flash',
                     'OPENAI_BASE_URL':'https://opencode.ai/zen/go/v1','FRANKEN_LLM_WIRE_POLICY':'fast_json',
                     'FRANKEN_LLM_TOOLKIT':'1','FRANKEN_LLM_THINKING':'default','FRANKEN_BUDGET_MODE':'time'}, clear=True):
                planner = llm.Planner(case['task'], out/(task+'_planner'), time.monotonic()+120,
                    enabled=True, loop='adaptive', budget_mode='time')
                planner._recent_proposal_rejections = copy.deepcopy(case['recent_proposal_rejections'])
                previous = {r.get('record_id') for r in planner._recent_proposal_rejections}; planner._proposal_rejection_ids = list(previous)
                with patch.object(planner, '_compact_payload', return_value=copy.deepcopy(payload)):
                    gen = planner._propose_steps(case['profile'],case['history'],case['parents'],case['allowance'],case['context'])
                    spec = next(gen); assert json.loads(spec.payload_json) == payload
                    planner._last_successful_request = {'call': req['call'],'request_sha256':req['request_sha256'],
                        'observed_facts_sha256':req['evidence_summary']['observed_facts_sha256']}
                    try: extra = gen.send(obj)
                    except StopIteration as done: accepted = done.value or []
                    else: raise AssertionError('Unexpected additional role: '+extra.purpose)
                assert len(accepted)==1 and not planner.pending_research_actions and planner.calls==0
                assert not [r for r in planner._recent_proposal_rejections if r.get('record_id') not in previous]
                assert planner._terminal_admission_failure is None and accepted[0] == expected, 'Saved recipe interpretation changed'
                assert accepted[0]['evidence_audit']['passed'] is True
            target = out/(task+'_accepted_candidate.json'); write(target,accepted[0]); result['accepted_components'][task]=pin(target)
            result['checks'].append({'task':task,'mode':info['mode'],'saved_candidate_exact_equal':True,'production_admission':True,
                'citations_bound':True,'partitions_match':True,'api_calls':0,'response_sha256':hashlib.sha256(response['response'].encode()).hexdigest()})
        result['status']='PASS_RECORDED_AND_FRESH_COMPONENT_ADMISSION'
    except Exception as exc: result.update(error_type=type(exc).__name__,safe_reason=str(exc)[:500])
    write(out/'summary.json',result);print(json.dumps({'summary':pin(out/'summary.json'),'status':result['status']}))
    return 0 if result['status']=='PASS_RECORDED_AND_FRESH_COMPONENT_ADMISSION' else 1



def feedback(args):
    plan = verify_plan(args.plan, 250); old = original(); prior = read(checked(plan['original_bounded_plan']))
    training = Path(plan['outputs']['training']); summary = read(training / 'summary.json'); retired = read(training / 'process_retired.json')
    assert summary['status'] == 'PASS' and summary['component_plan'] == pin(args.plan)
    assert summary['physical_worker_fits'] == 6 and summary['full_refit_workers'] == 2
    assert retired['source_summary'] == pin(training / 'summary.json') and retired['remaining'] == []
    assert retired['no_owned_validation_workers_remaining'] and all(not old.same(r) for r in retired['identities'])
    check = read(args.independent_training_review)
    assert check['status'] == 'PASS_COMPONENT_TRAINING_REVIEW'
    assert check['component_plan'] == pin(args.plan) and check['training_summary'] == pin(training / 'summary.json')
    for record in check['evidence_files']: checked(record)
    out = Path(plan['outputs']['feedback']); out.mkdir(parents=True, exist_ok=False)
    exact = out / 'exact_zip'; exact.mkdir()
    with zipfile.ZipFile(checked(plan['candidate_archive'])) as z: z.extractall(exact)
    sys.path.insert(0, str(exact))
    write(out / 'started.json', {'plan': pin(args.plan), 'actor': old.actor_identity(),
        'new_proposal_calls': 0, 'max_first_feedback_calls': 2, 'fresh_prior_calls': 2, 'cumulative_cap': 4,
        'independent_training_review': pin(args.independent_training_review), 'fits': 0, 'external_data_read': False})
    recorder = old.local_recorder(); classifier = load(checked(prior['feedback_classifier']), '_component_feedback_classifier')
    env = read(args.credentials); assert env.get('OPENAI_MODEL') == 'mimo-v2.6-flash'
    rows, assessments = [], []
    for task in ('regression', 'classification'):
        verify_plan(args.plan, 125)
        info = plan['component_sources'][task]
        case = read(checked(info['case_context'])) if task == 'regression' else copy.deepcopy(info['case_context_value'])
        fresh_path = training / (task + '_numeric_feedback.json'); fresh = read(fresh_path)
        assert fresh['candidate_archive'] == plan['candidate_archive'] and fresh['training_completed']
        checked(fresh['actual_worker_check'])
        if task == 'regression':
            quality = summary['quality_diagnostics']
            fresh['diagnostics'] = {'validation_audit': {'scope': 'New component fits of the freshly proposed regression recipe; matched historical anchors on same TRAIN windows. Not full-agent admission.',
                'folds': copy.deepcopy(quality['pairs']), 'all_window_nonworse': quality['all_window_nonworse_predicate']}}
        case['history'].append(fresh); case['id'] = task + '_measured_feedback'
        case['source'].update(component_provenance=plan['component_provenance'][task], fresh_numeric_feedback=pin(fresh_path),
            training_summary=pin(training / 'summary.json'), training_retirement=pin(training / 'process_retired.json'))
        row = recorder.one(env, case, out); rows.append(row); cell = out / case['id']
        gate_path = cell / 'pre_http_delivery_gate.json'; gate = read(gate_path) if gate_path.exists() else {}
        assessment = classifier.classify(row, gate)
        assessment.update(raw_receipt=pin(cell / 'receipt.json'), component_provenance=plan['component_provenance'][task],
            scope='One optional first numeric reply; no follow-up training, no retry, raw recorder outcome preserved.')
        write(cell / 'feedback_assessment.json', assessment); assessments.append(pin(cell / 'feedback_assessment.json'))
        if not assessment['feedback_chain_confirmed']: break
    result = {'schema': 'v41_rev18_component_numeric_feedback_v1',
        'status': 'PASS' if len(rows) == 2 and all(read(checked(p))['feedback_chain_confirmed'] for p in assessments) else 'FAIL',
        'component_plan': pin(args.plan), 'candidate_archive': plan['candidate_archive'],
        'actual_live_calls': sum(r['actual_live_calls'] for r in rows), 'previous_current_calls': 2,
        'cumulative_live_calls': 2 + sum(r['actual_live_calls'] for r in rows), 'new_proposal_calls': 0,
        'records': [pin(out / r['case'] / 'receipt.json') for r in rows], 'assessments': assessments,
        'raw_recorder_failures_preserved': sum(not r['passed'] for r in rows),
        'component_provenance': plan['component_provenance'], 'fits': 0, 'external_data_read': False,
        'fresh_classification_proposal_claimed': False, 'causal_feedback_use_claimed': False}
    assert result['actual_live_calls'] <= 2 and result['cumulative_live_calls'] <= 4
    write(out / 'summary.json', result); print(json.dumps({'summary': pin(out / 'summary.json'), 'status': result['status']}))
    return 0 if result['status'] == 'PASS' else 1

if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=['prepare','offline-admission','feedback'])
    parser.add_argument('--bounded-plan'); parser.add_argument('--noaction-review'); parser.add_argument('--output-root'); parser.add_argument('--output')
    parser.add_argument('--plan'); parser.add_argument('--independent-training-review'); parser.add_argument('--credentials')
    args=parser.parse_args()
    if args.action=='prepare': prepare(args)
    elif args.action=='offline-admission': raise SystemExit(offline_admission(args))
    else: raise SystemExit(feedback(args))
