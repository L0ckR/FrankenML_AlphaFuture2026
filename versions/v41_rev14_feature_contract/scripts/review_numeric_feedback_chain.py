"""Independent exact-archive replay of saved atomic contract calls; no API/fits."""
from __future__ import annotations
import copy
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import time
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'versions/v41_rev14_feature_contract'
CALL_PLAN = BASE / 'validation/bounded_call_plan_001.json'
CALL_PLAN_SHA = '54f226934bc3aa7680d806b652dab98c38565c5a46aa811b343cd76f9cd1ae08'
LIVE = Path(json.loads(CALL_PLAN.read_text())['outputs']['feedback'])
TRAINING = Path(json.loads(CALL_PLAN.read_text())['outputs']['training'])
ARCHIVE = ROOT / 'submissions/frankenml_solution_v41_rev14_feature_contract_candidate_flat.zip'
EXPECTED = '366cd06d1e763c619bafedd35104608f8a9a9237a620aaf760e218bfd935e150'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def record(path): return {'path': str(Path(path).resolve()), 'sha256': sha(path)}
def read(path): return json.loads(Path(path).read_text())


def main():
    assert sha(ARCHIVE) == EXPECTED and sha(CALL_PLAN) == CALL_PLAN_SHA
    call_plan = read(CALL_PLAN)
    assert call_plan['candidate_archive'] == record(ARCHIVE)
    started = read(LIVE / 'started.json')
    assert sha(started['helper']['path']) == started['helper']['sha256']
    assert started['candidate_archive'] == record(ARCHIVE) and started['plan'] == record(CALL_PLAN)
    assert all(key in started['actor'] for key in ('pid', 'start_ticks', 'boot_id', 'namespace'))
    specification = importlib.util.spec_from_file_location('_locked_atomic_live_helper', started['helper']['path'])
    helper = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(helper)
    assert sha(started['helper']['path']) == call_plan['helper']['sha256']
    assert not helper.same(started['actor']), 'Feedback API actor remains active'
    training = read(TRAINING/'summary.json'); plan = read(TRAINING/'plan.json'); retired = read(TRAINING/'process_retired.json')
    assert training['status']=='PASS' and training['candidate_sha256']==plan['candidate_sha256']==EXPECTED
    assert training['physical_worker_fits']==6 and training['full_refit_workers']==2
    assert retired['status']=='PASS' and retired['remaining']==[] and retired['no_owned_validation_workers_remaining'] is True
    assert retired['summary_sha256']==sha(TRAINING/'summary.json') and retired['candidate_sha256']==EXPECTED
    for key in ('live_contract', 'independent_live_review'):
        binding = plan[key]
        assert sha(binding['path']) == binding['sha256']
    initial_review = read(plan['independent_live_review']['path'])
    assert initial_review['schema'] == 'v41_rev14_independent_live_review_v1'
    assert initial_review['status'] == 'PASS' and initial_review['candidate_sha256'] == EXPECTED
    assert initial_review['live_contract'] == plan['live_contract']
    assert len(initial_review['cases']) == 2
    assert {r['case'] for r in initial_review['cases']} == {'regression_failed_parent_context', 'classification_late_planner_context'}
    for case in initial_review['cases']:
        assert all(case.get(k) is True for k in ('current_strict_admission_passed', 'complete_pending_restored', 'no_pending_duplicates', 'no_measured_duplicates'))
    assert plan['bounded_call_plan'] == record(CALL_PLAN)
    assert not any(helper.same(row) for row in retired['identities']), 'Validation identity remains active'
    assert training['actor'] in retired['identities']
    assert all(worker in retired['identities'] for worker in training['workers'])
    checked = {}
    for case in training['cases']:
        checkpath=TRAINING/case['name']/'check.json'; check=read(checkpath)
        assert check==case and check['status']=='PASS' and check['returncode']==0
        assert check['fit_completed'] is True and check['reload_prediction_equal'] is True and check['finite_predictions'] is True
        if check['refit']:assert check['full_refit_complete'] is True
        for field in ('request','result','saved_model'):assert sha(check[field]['path'])==check[field]['sha256']
        worker_result = read(check['result']['path']); worker_request = read(check['request']['path'])
        assert worker_request['save_model'] is True
        assert worker_result['actual_training_rows'] == check['training_rows']
        assert worker_result['actual_validation_rows'] == check['validation_rows']
        assert all(worker_result['isolation'].get(k) for k in ('sandboxed','filesystem_isolated','network_isolated'))
        worker_started = read(TRAINING/case['name']/'process_started.json')
        worker_retired = read(TRAINING/case['name']/'process_retired.json')
        assert worker_started['identity'] in worker_retired['identities']
        assert worker_retired['returncode'] == 0 and worker_retired['remaining'] == []
        assert not any(helper.same(row) for row in worker_retired['identities'])
        checked[case['name']]=check
    assert len(checked)==6
    history=training['quality_diagnostics']['historical_anchor_source']
    assert sha(history['path'])==history['sha256']; historical=read(history['path'])
    oldplan_record=next(r for r in plan['source_inputs'] if r['path'].endswith('/valid_lag_exactzip_001/plan.json'))
    assert sha(oldplan_record['path'])==oldplan_record['sha256'];oldplan=read(oldplan_record['path'])
    for i in (1,2):
        oldfold=oldplan['folds'][i-1];newfold=next(r for r in plan['fixtures'] if r['name']==f'regression_temporal_0{i}')
        assert oldfold['split_hash']==newfold['split_hash'] and oldfold['fold_id']==newfold['fold_id']
        assert oldfold['train_rows']==newfold['training_rows'] and oldfold['valid_rows']==newfold['validation_rows']
    case_map = {row['id']: row for row in helper.feedback_cases(call_plan)}
    assert set(case_map) == {'regression_measured_feedback', 'classification_measured_feedback'}
    live_summary = read(LIVE/'summary.json')
    assert live_summary['status'] == 'PASS' and live_summary['candidate_sha256'] == EXPECTED
    assert live_summary['actual_live_calls'] == 2 and live_summary['fits'] == 0
    assert live_summary['external_data_read'] is False
    for binding in live_summary['records']:
        assert sha(binding['path']) == binding['sha256']
    evidence = [record(__file__), record(ARCHIVE), record(LIVE/'started.json'), record(LIVE/'summary.json'), record(CALL_PLAN)]
    evidence.append(record(Path(oldplan_record['path'])))
    evidence.extend(record(Path(plan[k]['path'])) for k in ('live_contract', 'independent_live_review'))
    evidence.extend(record(p) for p in (TRAINING/'summary.json',TRAINING/'plan.json',TRAINING/'process_retired.json',Path(started['helper']['path']),Path(history['path'])))
    for name,check in checked.items():
        evidence += [record(TRAINING/name/'check.json'),record(Path(check['request']['path'])),record(Path(check['result']['path']))]
    outcomes = []
    with tempfile.TemporaryDirectory() as temp:
        source = Path(temp)/'source'; source.mkdir()
        with zipfile.ZipFile(ARCHIVE) as archive:
            names = archive.namelist()
            assert len(names) == len(set(names)) == 58
            assert all(Path(name).name == name and name.endswith('.py') for name in names)
            assert 'frankenml_parent_contract.py' in names
            archive.extractall(source)
            inventory = {name: hashlib.sha256(archive.read(name)).hexdigest() for name in archive.namelist()}
        assert inventory == call_plan['source_sha256'] == training['source_sha256'] == plan['source_sha256']
        sys.path.insert(0, str(source))
        import frankenml_llm as llm
        from frankenml_providers import canonical_wire_sha256, request_parts
        from frankenml_search import ExperimentGraph
        from frankenml_parent_contract import assert_parent_capabilities, build_parent_capabilities
        for name, case in case_map.items():
            cell = LIVE/name
            receipt = read(cell/'receipt.json')
            events_path = cell/'planner/llm_events.jsonl'
            events = [json.loads(line) for line in events_path.read_text().splitlines()]
            requests = [e for e in events if e['event']=='request']
            responses = [e for e in events if e['event']=='response']
            outcomes_logged = [e for e in events if e['event']=='request_outcome']
            assert len(requests) == len(responses) == len(outcomes_logged) == 1
            request, response = requests[0], responses[0]
            assert request['retry']==0 and type(request['retry']) is int and response['retry']==0
            assert response['status']==outcomes_logged[0]['status']=='ok' and response['time']>request['time']
            assert all(e.get('event')!='terminal_request_failure' and not e.get('terminal_request_failure') for e in events)
            assert not any(e.get('event') in ('proposal_rejected','semantic_admission_failure','context_integrity_rejected','context_budget_rejected') for e in events)
            assert receipt.get('terminal_admission_failure') is None
            assert receipt['raw_rejections']==0 and receipt['actual_live_calls']==1 and receipt['passed'] is True
            taskkey='regression' if case['task']['task_type']=='regression' else 'classification'
            feedback_path=TRAINING/(taskkey+'_numeric_feedback.json');feedback=read(feedback_path)
            assert feedback['actual_worker_check']['sha256']==sha(feedback['actual_worker_check']['path'])
            check=checked[taskkey+'_primary'];assert read(feedback['actual_worker_check']['path'])==check
            assert all(feedback[k] == check[k] for k in ('score','utility','metric','best_iteration'))
            assert feedback['candidate_archive']['sha256']==EXPECTED and feedback['full_run_record_claimed'] is False
            assert all(feedback[k] is True for k in ('worker_started','training_started','training_completed'))
            accepted=read(plan['accepted_candidates'][taskkey]['path']);assert sha(plan['accepted_candidates'][taskkey]['path'])==plan['accepted_candidates'][taskkey]['sha256']
            assert feedback['candidate']==accepted
            worker_request=read(check['request']['path']);assert worker_request['candidate']==accepted
            assert request['time'] > datetime.datetime.fromisoformat(retired['created_utc']).timestamp()
            assert request['time'] > max((TRAINING/'summary.json').stat().st_mtime,Path(feedback['actual_worker_check']['path']).stat().st_mtime)
            evidence.extend([record(feedback_path),record(Path(plan['accepted_candidates'][taskkey]['path']))])
            body, payload = read(cell/'native_body.json'), read(cell/'payload.json')
            assert payload == json.loads(body['messages'][1]['content'])
            assert canonical_wire_sha256(body) == request['wire_body_sha256'] == response['wire_body_sha256']
            assert hashlib.sha256(json.dumps(body,ensure_ascii=False).encode()).hexdigest() == request['request_sha256']
            assert request['payload_sha256'] == hashlib.sha256(json.dumps(payload,ensure_ascii=False,default=str,separators=(',',':')).encode()).hexdigest()
            assert payload['response_constraints']['max_candidates'] == 1
            assert payload['response_constraints']['feature_controls'] == llm._requested_feature_control_contract()
            assert payload['response_constraints']['evidence_claims'] == llm._evidence_claims_response_contract(payload)
            assert payload['response_constraints']['evidence_claims']['minItems'] == 1
            capabilities = payload['response_constraints']['parent_capabilities']
            assert capabilities == build_parent_capabilities(payload)
            assert_parent_capabilities(payload, capabilities)
            delivered=[r for r in payload['evidence'] if r.get('trial_id')==feedback['trial_id']]
            assert len(delivered)==1 and all(delivered[0][k]==feedback[k] for k in ('score','utility'))
            assert payload['task']['metric']==feedback['metric']
            facts={r['fact_id']:r['value'] for r in payload['observed_facts']};assert len(facts)==len(payload['observed_facts'])
            assert facts[feedback['trial_id']+':score']==feedback['score'] and facts[feedback['trial_id']+':utility']==feedback['utility']
            temporal=None
            if taskkey=='regression':
                temporal=delivered[0]['diagnostics']['validation_audit']
                assert temporal==case['history'][-1]['diagnostics']['validation_audit']
                assert temporal['folds']==training['quality_diagnostics']['pairs'] and len(temporal['folds'])==2
                assert 'anchors are historical' in temporal['scope'] and 'not full-agent admission' in temporal['scope']
                for i,pair in enumerate(temporal['folds'],1):
                    assert pair['window']==i and pair['candidate_rmse']==checked[f'regression_temporal_0{i}']['score']
                    assert pair['historical_anchor_rmse']==historical['metrics_raw_rmse'][f'temporal_0{i}_anchor']
                assert temporal['all_window_nonworse']==all(x['candidate_rmse']<=x['historical_anchor_rmse'] for x in temporal['folds'])
                assert temporal['all_window_nonworse'] == training['quality_diagnostics']['all_window_nonworse_predicate']
            with tempfile.TemporaryDirectory() as logs, patch.dict(os.environ, {'OPENAI_API_KEY':'offline-placeholder',
                    'OPENAI_BASE_URL':'https://opencode.ai/zen/go/v1','OPENAI_MODEL':'mimo-v2.6-flash',
                    'FRANKEN_LLM_WIRE_POLICY':'fast_json','FRANKEN_LLM_THINKING':'default',
                    'FRANKEN_LLM_TOOLKIT':'1','FRANKEN_BUDGET_MODE':'time'}, clear=True):
                p = llm.Planner(case['task'],Path(logs),time.monotonic()+10800,enabled=True,loop='adaptive',budget_mode='time')
                assert p._system('planner') == body['messages'][0]['content']
                cap_key = request['completion_limit_parameter']
                native = request_parts('chat_completions',body['model'],'unused','unused',p._system('planner'),
                    body['messages'][1]['content'],body[cap_key],output_limit_parameter=cap_key,
                    base_url='https://opencode.ai/zen/go/v1',wire_policy='fast_json')[0]
                assert native == body
                summary = llm.request_evidence_summary(payload)
                assert summary == request['evidence_summary']
                raw = response.get('response',response.get('response_excerpt'))
                parsed = llm._extract_json(raw)
                try:
                    llm.validate_planner_envelope(parsed)
                except ValueError as error:
                    assert response['status'] == 'error' and str(error) == response['error']
                    assert response['terminal_request_failure']['automatic_retry'] is False
                    assert outcomes_logged[0]['status'] == 'error'
                    result = {'case':name,'status':'FAIL','production_envelope_passed':False,
                        'exact_error':str(error),'root_types':{k:type(v).__name__ for k,v in parsed.items()},
                        'strict_failure_preserved':True,'terminal_latch_recorded':True,
                        'additional_requests_after_failure':0,'accepted_count':0}
                else:
                    p._recent_proposal_rejections = copy.deepcopy(case['recent_proposal_rejections'])
                    p._proposal_rejection_ids = [r['record_id'] for r in p._recent_proposal_rejections if r.get('record_id')]
                    with patch.object(p,'_compact_payload',return_value=copy.deepcopy(payload)):
                        gen = p._propose_steps(case['profile'],case['history'],case['parents'],case['allowance'],case['context'])
                        spec = next(gen); assert json.loads(spec.payload_json)==payload
                        p._last_successful_request = {'call':request['call'],'request_sha256':request['request_sha256'],
                            'observed_facts_sha256':request['evidence_summary']['observed_facts_sha256']}
                        p._last_successful_request_purpose = 'planner'
                        try: additional = gen.send(parsed)
                        except StopIteration as done: accepted=done.value or []
                        else: raise AssertionError('Unexpected additional role '+additional.purpose)
                    assert accepted == receipt['accepted'] and p.pending_research_actions == receipt['actions']
                    assert p.summary().get('terminal_admission_failure') is None
                    assert response['planner_envelope'] == llm.planner_envelope_receipt(parsed)
                    assert all(a['evidence_audit']['passed'] and a['evidence_audit']['request_sha256']==request['request_sha256']
                        and a['evidence_audit']['observed_facts_sha256']==request['evidence_summary']['observed_facts_sha256'] for a in accepted+p.pending_research_actions)
                    graph = ExperimentGraph(case['task']['task_type'],case['task']['metric'],'portfolio',20261028,
                        llm_loop='adaptive',task_metadata=case['task'].get('task_metadata',{}))
                    original_events = [json.loads(line) for line in Path(case['source']['logs']['path']).read_text().splitlines()]
                    old_payload = next(e['payload'] for e in original_events if e['event']=='request_context' and e.get('call')==case['source']['call'])
                    old_pending = old_payload.get('response_constraints',{}).get('already_scheduled',[])
                    full_old_pending = old_payload.get('budget',{}).get('remaining_builtin_recipes',[])
                    expected_pending = {r['semantic_fingerprint']:r['effective_config'] for r in old_pending+full_old_pending}
                    pending_fps = set(expected_pending)
                    restored = case['context'].get('remaining_builtin_recipes',[])
                    restored_map = {r['semantic_fingerprint']:r['effective_config'] for r in restored}
                    assert restored_map == expected_pending
                    delivered = payload.get('response_constraints',{}).get('already_scheduled',[]) + payload.get('budget',{}).get('remaining_builtin_recipes',[])
                    delivered_map = {r['semantic_fingerprint']:r['effective_config'] for r in delivered}
                    assert delivered_map == expected_pending
                    for fp, config in expected_pending.items():
                        assert graph.semantic_fingerprint(config) == fp
                    assert case['source'] == receipt['source']
                    for evidence_record in case['source'].values():
                        if isinstance(evidence_record,dict) and {'path','sha256'} <= evidence_record.keys():
                            assert sha(evidence_record['path']) == evidence_record['sha256']
                    measured = {graph.semantic_fingerprint(r['candidate']) for r in case['history']
                        if r.get('status')=='ok' and isinstance(r.get('candidate'),dict)}
                    accepted_fps = [graph.semantic_fingerprint(r) for r in accepted]
                    novel_pending = not any(fp in pending_fps for fp in accepted_fps)
                    novel_measured = not any(fp in measured for fp in accepted_fps)
                    assert novel_pending and novel_measured
                    result = {'case':name,'status':'PASS','production_envelope_passed':True,'current_strict_admission_passed':True,'complete_pending_restored':True,'no_pending_duplicates':novel_pending,
                        'accepted_count':len(accepted),'full_production_accepted_equal_saved_receipt':True,
                        'citations_checked_against_exact_delivered_payload':True,
                        'accepted_semantic_fingerprints':accepted_fps,
                        'original_captured_pending_identities_checked':len(pending_fps),
                        'delivered_pending_identities_checked':len(delivered_map),'delivered_pending_effective_config_identity_exact':True,
                        'no_pending_duplicates_independent_supplement':novel_pending,
                        'no_measured_duplicates':novel_measured,
                        'pending_reconstruction_scope':'The new helper explicitly restores exact captured effective configurations from the original response_constraints when the historical budget omitted the optional catalogue. No historical queue timeline is invented. Each source fingerprint, complete configuration and new delivered exclusion has been cross-checked.'}
                assert p.calls == 0
            result.update(native_body_hash_verified=True,native_body_exact_current_provider_builder=True,
                system_exact_current_source=True,physical_live_requests_observed=1,
                measured_request_elapsed_seconds=response['elapsed_seconds'],
                measured_helper_wall_seconds=receipt['wall_seconds'],
                wall_scopes='Request elapsed and helper end-to-end wall are distinct, nonadditive measurements.',
                raw_response_sha256=hashlib.sha256(raw.encode()).hexdigest(),raw_response_not_copied=True,
                native_body=record(cell/'native_body.json'),payload=record(cell/'payload.json'),
                saved_receipt=record(cell/'receipt.json'),events=record(events_path))
            accepted_decisions = receipt['accepted'] + receipt['actions']
            fresh_citations = [claim for value in accepted_decisions for claim in value.get('evidence_claims', [])
                if isinstance(claim, dict) and claim.get('fact_id') in {feedback['trial_id']+':score', feedback['trial_id']+':utility'}]
            result.update(feature_contract_exact_current_source=True, citation_minimum_matches_final_facts=True,
                parent_capabilities_exact_current_source=True,
                semantic_admission_failure_absent=True,
                fresh_score_utility_citations=fresh_citations,
                fresh_score_utility_explicitly_cited=bool(fresh_citations))
            result.update(fresh_training_check=record(Path(feedback['actual_worker_check']['path'])),
                fresh_feedback=record(feedback_path),fresh_score=feedback['score'],fresh_utility=feedback['utility'],
                fresh_numeric_fact_catalogue_equal=True,delivered_worker_score_utility_equal=True,
                fresh_feedback_record_scope='bounded validation fixture, not full-agent trial history',
                fit_completed_before_new_request=True,retirement_created_utc=retired['created_utc'],
                request_time=request['time'],response_time=response['time'],temporal_validation_audit=temporal,
                subsequent_action_kind='research_tool' if receipt['actions'] else 'candidate',
                subsequent_action_trained=False,accepted_tool_names=[a['tool'] for a in receipt['actions']])
            outcomes.append(result)
            evidence.extend(record(pth) for pth in (cell/'receipt.json',cell/'native_body.json',cell/'payload.json',events_path))
    assert [row['status'] for row in outcomes].count('PASS') == 2
    report={'schema':'v41_rev14_independent_numeric_feedback_chain_review_v1','status':'PASS',
        'review_execution_status':'PASS','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'candidate':record(ARCHIVE),'source_sha256':inventory,'cases':outcomes,
        'existing_postfit_live_calls_reviewed':2,'fresh_worker_fits_reviewed':6,'fresh_full_refits_reviewed':2,'current_source_production_accepted_cases':2,
        'current_source_production_rejected_cases':0,'new_live_provider_calls':0,'model_fits':0,
        'external_data_read':False,'raw_receipts_modified':False,'quality_claim':False,
        'bounded_call_plan':record(CALL_PLAN),'all_validation_identities_retired':True,'feedback_api_actor_retired':True,
        'reload_evidence_scope':'All six exact production model-reload checks and saved-model hashes were verified; this review does not rerun predictions or fits.',
        'full_run_launch_supported_by_this_gate':False,'limitations':['Metadata/source review only; no refit or score recomputation. Both freshly measured temporal comparisons are delivered explicitly; their actual guard outcome is preserved without assuming success or failure. Historical anchors are not simultaneous. Subsequent accepted tool/model actions are not claimed trained. No heldout metrics or final three-hour qualification.'],'training_summary':record(TRAINING/'summary.json'),'candidate_sha256':EXPECTED,'live_contract':record(LIVE/'summary.json'),'evidence_files':evidence}
    target=BASE/'validation/independent_feedback_chain_review_001.json'
    with target.open('x') as handle:json.dump(report,handle,indent=2,ensure_ascii=False)
    print(json.dumps({'status':report['status'],'review_execution_status':'PASS','report':record(target)}))


if __name__=='__main__':
    def forbidden(*args,**kwargs):raise AssertionError('Network forbidden in independent replay')
    socket.create_connection=forbidden
    socket.socket.connect=forbidden
    socket.socket.connect_ex=forbidden
    main()
