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
BASE = ROOT / 'versions/v41_rev13_parent_contract'
LIVE = BASE / 'validation/live_parent_contract_001'
ARCHIVE = ROOT / 'submissions/frankenml_solution_v41_rev13_parent_contract_candidate_flat.zip'
EXPECTED = '6513fe4e2b78b95da0e7140be57b6092a535e871a7093eb5628eb6d8d91fe179'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def record(path): return {'path': str(Path(path).resolve()), 'sha256': sha(path)}
def read(path): return json.loads(Path(path).read_text())


def main():
    assert sha(ARCHIVE) == EXPECTED
    summary_live = read(LIVE / 'summary.json')
    assert summary_live['candidate_sha256'] == EXPECTED
    assert summary_live['actual_live_calls'] == 2 and len(summary_live['records']) == 2
    assert {read(x['path'])['case'] for x in summary_live['records']} == {'regression_failed_parent_context','classification_late_planner_context'}
    for item in summary_live['records']:
        assert sha(item['path']) == item['sha256']
    started = read(LIVE / 'started.json')
    assert sha(started['helper']['path']) == started['helper']['sha256']
    assert started['candidate_sha256'] == EXPECTED
    specification = importlib.util.spec_from_file_location('_locked_atomic_live_helper', started['helper']['path'])
    helper = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(helper)
    case_map = {row['id']: row for row in helper.cases()}
    evidence = [record(__file__), record(ARCHIVE), record(LIVE/'started.json'), record(LIVE/'summary.json')]
    outcomes = []
    with tempfile.TemporaryDirectory() as temp:
        source = Path(temp)/'source'; source.mkdir()
        with zipfile.ZipFile(ARCHIVE) as archive:
            archive.extractall(source)
            inventory = {name: hashlib.sha256(archive.read(name)).hexdigest() for name in archive.namelist()}
        assert len(inventory) == 58 and all(Path(name).name == name and name.endswith('.py') for name in inventory)
        assert inventory == started['source_sha256'] == summary_live['source_sha256']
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
            body, payload = read(cell/'native_body.json'), read(cell/'payload.json')
            assert payload == json.loads(body['messages'][1]['content'])
            assert canonical_wire_sha256(body) == request['wire_body_sha256'] == response['wire_body_sha256']
            assert hashlib.sha256(json.dumps(body,ensure_ascii=False).encode()).hexdigest() == request['request_sha256']
            assert request['payload_sha256'] == hashlib.sha256(json.dumps(payload,ensure_ascii=False,default=str,separators=(',',':')).encode()).hexdigest()
            assert payload['response_constraints']['max_candidates'] == 1
            capability = payload['response_constraints']['parent_capabilities']
            assert_parent_capabilities(payload, capability)
            assert capability == build_parent_capabilities(payload)
            assert receipt['parent_capabilities_source_bound'] is True
            assert receipt['terminal_admission_failure'] is None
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
                        try: additional = gen.send(parsed)
                        except StopIteration as done: accepted=done.value or []
                        else: raise AssertionError('Unexpected additional role '+additional.purpose)
                    assert accepted == receipt['accepted'] and p.pending_research_actions == receipt['actions']
                    assert p._terminal_admission_failure is None
                    prior_rejection_ids = {r.get('record_id') for r in case['recent_proposal_rejections']}
                    assert not [r for r in p._recent_proposal_rejections if r.get('record_id') not in prior_rejection_ids]
                    assert receipt['passed'] is True and receipt['raw_rejections'] == 0
                    assert response['status'] == outcomes_logged[0]['status'] == 'ok'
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
                    result = {'parent_capabilities_source_bound':True, 'terminal_admission_failure_absent':True,
                        'visible_parent_count':len(capability['parents']), 'capability_source_bindings_sha256':capability['source_bindings_sha256'],
                        'case':name,'status':'PASS','production_envelope_passed':True,'current_strict_admission_passed':True,'complete_pending_restored':True,'no_pending_duplicates':novel_pending,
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
            outcomes.append(result)
            evidence.extend(record(pth) for pth in (cell/'receipt.json',cell/'native_body.json',cell/'payload.json',events_path))
    assert [row['status'] for row in outcomes].count('PASS') == 2
    report={'schema':'v41_rev13_independent_live_review_v1','status':'PASS',
        'review_execution_status':'PASS','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'candidate':record(ARCHIVE),'source_sha256':inventory,'cases':outcomes,
        'historical_live_calls_reviewed':2,'current_source_production_accepted_cases':2,
        'current_source_production_rejected_cases':0,'new_live_provider_calls':0,'model_fits':0,
        'external_data_read':False,'raw_receipts_modified':False,'quality_claim':False,
        'full_run_launch_supported_by_this_gate':False,'candidate_sha256':EXPECTED,'live_contract':record(LIVE/'summary.json'),'evidence_files':evidence}
    target=BASE/'validation/independent_parent_live_review_001.json'
    with target.open('x') as handle:json.dump(report,handle,indent=2,ensure_ascii=False)
    print(json.dumps({'status':report['status'],'review_execution_status':'PASS','report':record(target)}))


if __name__=='__main__':
    def forbidden(*args,**kwargs):raise AssertionError('Network forbidden in independent replay')
    socket.create_connection=forbidden
    socket.socket.connect=forbidden
    socket.socket.connect_ex=forbidden
    main()
