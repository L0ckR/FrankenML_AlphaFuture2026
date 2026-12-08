"""Independent exact-archive replay of bounded decisions; no API or model fits."""
import copy, datetime, hashlib, importlib.util, json, os, socket, sys, tempfile, time, zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'versions/v41_rev17_empty_decision_wire'
EXPECTED = None  # Candidate is bound by the prepared plan before any replay.
ARCHIVE = None
PLAN = BASE / 'validation/bounded_call_plan_001.json'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pin(p): return {'path': str(Path(p).resolve()), 'sha256': sha(p)}
def read(p): return json.loads(Path(p).read_text())
def checked(r):
    assert pin(r['path']) == r, 'Changed evidence: ' + r['path']
    return Path(r['path'])
def forbidden(*a, **k): raise AssertionError('No network or worker in independent replay')

def main():
    global ARCHIVE, EXPECTED
    plan = read(PLAN)
    ARCHIVE = checked(plan['candidate_archive']); EXPECTED = plan['candidate_archive']['sha256']
    helper_path = Path(__file__).with_name('probe_empty_decision.py')
    spec = importlib.util.spec_from_file_location('_rev17_review_plan', helper_path)
    helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
    assert helper.verify_plan(PLAN, 10) == plan
    assert sha(ARCHIVE) == EXPECTED and plan['candidate_archive'] == pin(ARCHIVE)
    live = Path(plan['outputs']['proposals']); summary = read(live / 'summary.json')
    assert summary['status'] == 'PASS' and summary['both_trainable'] is True
    assert summary['candidate_sha256'] == EXPECTED and summary['bounded_call_plan'] == pin(PLAN)
    assert 2 <= summary['actual_live_calls'] <= 4 and len(summary['records']) == 2
    started = read(live / 'started.json')
    assert started['plan'] == pin(PLAN) and started['candidate_archive'] == pin(ARCHIVE)
    for key in ('helper','recorder'): checked(started[key])
    final_paths = {str(checked(p)) for p in summary['records']}
    records = summary['decision_records']; assert len(records) == summary['actual_live_calls']
    evidence = [pin(__file__), pin(PLAN), pin(ARCHIVE), pin(live/'started.json'), pin(live/'summary.json')]
    outcomes = []; finals = []
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / 'source'; source.mkdir()
        with zipfile.ZipFile(ARCHIVE) as z:
            names = z.namelist(); assert len(names) == len(set(names)) == 58
            assert all(Path(n).name == n and n.endswith('.py') for n in names)
            z.extractall(source); inventory = {n: hashlib.sha256(z.read(n)).hexdigest() for n in names}
        assert inventory == plan['source_sha256'] == summary['source_sha256']
        sys.path.insert(0, str(source))
        import frankenml_llm as llm
        from frankenml_providers import canonical_wire_sha256, request_parts
        from frankenml_search import ExperimentGraph
        from frankenml_parent_contract import assert_parent_capabilities, build_parent_capabilities
        from frankenml_context import compact_tool_result
        for record in records:
            context_path = checked({k:record[k] for k in ('path','sha256')})
            receipt_path = checked(record['receipt']); cell = receipt_path.parent
            case, receipt = read(context_path), read(receipt_path)
            assert case['source'] == receipt['source'] and receipt['case_context'] == pin(context_path)
            events_path = cell / 'planner/llm_events.jsonl'
            events = [json.loads(s) for s in events_path.read_text().splitlines()]
            reqs = [e for e in events if e['event']=='request']; resps = [e for e in events if e['event']=='response']
            outs = [e for e in events if e['event']=='request_outcome']
            assert len(reqs) == len(resps) == len(outs) == 1
            req, resp = reqs[0], resps[0]
            body, payload = read(cell/'native_body.json'), read(cell/'payload.json')
            assert payload == json.loads(body['messages'][1]['content'])
            assert canonical_wire_sha256(body) == req['wire_body_sha256'] == resp['wire_body_sha256']
            assert hashlib.sha256(json.dumps(body,ensure_ascii=False).encode()).hexdigest() == req['request_sha256']
            assert hashlib.sha256(json.dumps(payload,ensure_ascii=False,default=str,separators=(',',':')).encode()).hexdigest() == req['payload_sha256']
            assert resp['status'] == outs[0]['status'] == 'ok' and receipt['passed'] and receipt['raw_rejections'] == 0
            assert receipt['actual_live_calls'] == 1 and receipt['terminal_admission_failure'] is None
            assert payload['response_constraints']['max_candidates'] == 1
            capability = payload['response_constraints']['parent_capabilities']
            assert_parent_capabilities(payload, capability); assert capability == build_parent_capabilities(payload)
            deliveries = []
            for expected in case.get('bounded_inspection_deliveries', []):
                original = read(checked(expected['source_result']))
                found = [r for r in payload.get('research_results',[]) if r.get('trial_id') == expected['trial_id']]
                assert len(found)==1 and found[0]['representation']['representation']==expected['disclaimer']
                assert found[0]['inspection'] == compact_tool_result(original)['inspection']
                assert found[0]['inspection'].get('features')
                assert original['external_data_read'] is False and original['labels_used_by_inspector'] is False
                deliveries.append({'trial_id':expected['trial_id'],'exact_statistics_delivered':True,'TRAIN_only_disclaimer_delivered':True})
                evidence.append(expected['source_result'])
            assert read(cell/'pre_http_delivery_gate.json')['status']=='PASS'
            with tempfile.TemporaryDirectory() as logs, patch.dict(os.environ, {'OPENAI_API_KEY':'offline-placeholder',
                'OPENAI_BASE_URL':'https://opencode.ai/zen/go/v1','OPENAI_MODEL':'mimo-v2.6-flash',
                'FRANKEN_LLM_WIRE_POLICY':'fast_json','FRANKEN_LLM_THINKING':'default','FRANKEN_LLM_TOOLKIT':'1','FRANKEN_BUDGET_MODE':'time'}, clear=True):
                assert payload['response_constraints']['feature_controls'] == llm._requested_feature_control_contract()
                assert payload['response_constraints']['evidence_claims'] == llm._evidence_claims_response_contract(payload)
                p = llm.Planner(case['task'],Path(logs),time.monotonic()+10800,enabled=True,loop='adaptive',budget_mode='time')
                assert p._system('planner') == body['messages'][0]['content']
                limit = req['completion_limit_parameter']
                rebuilt = request_parts('chat_completions',body['model'],'unused','unused',p._system('planner'),body['messages'][1]['content'],body[limit],
                    output_limit_parameter=limit,base_url='https://opencode.ai/zen/go/v1',wire_policy='fast_json')[0]
                assert rebuilt == body and llm.request_evidence_summary(payload) == req['evidence_summary']
                parsed = llm._extract_json(resp.get('response',resp.get('response_excerpt')))
                llm.validate_planner_envelope(parsed)
                assert resp['planner_envelope'] == llm.planner_envelope_receipt(parsed)
                p._recent_proposal_rejections = copy.deepcopy(case['recent_proposal_rejections'])
                prior_ids = {r.get('record_id') for r in case['recent_proposal_rejections']}
                p._proposal_rejection_ids = [r for r in prior_ids if r]
                with patch.object(p,'_compact_payload',return_value=copy.deepcopy(payload)):
                    gen = p._propose_steps(case['profile'],case['history'],case['parents'],case['allowance'],case['context'])
                    spec = next(gen); assert json.loads(spec.payload_json)==payload
                    p._last_successful_request = {'call':req['call'],'request_sha256':req['request_sha256'],'observed_facts_sha256':req['evidence_summary']['observed_facts_sha256']}
                    try: extra = gen.send(parsed)
                    except StopIteration as done: accepted = done.value or []
                    else: raise AssertionError('Unexpected extra role ' + extra.purpose)
                actions = p.pending_research_actions
                assert accepted == receipt['accepted'] and actions == receipt['actions']
                assert not [r for r in p._recent_proposal_rejections if r.get('record_id') not in prior_ids]
                assert p._terminal_admission_failure is None and p.calls == 0
                for a in accepted+actions:
                    audit = a['evidence_audit']; assert audit['passed'] and audit['request_sha256']==req['request_sha256']
                    assert audit['observed_facts_sha256']==req['evidence_summary']['observed_facts_sha256']
                graph = ExperimentGraph(case['task']['task_type'],case['task']['metric'],'portfolio',20261028,llm_loop='adaptive',task_metadata=case['task'].get('task_metadata',{}))
                old_events = [json.loads(s) for s in checked(case['source']['logs']).read_text().splitlines()]
                old = next(e['payload'] for e in old_events if e['event']=='request_context' and e['call']==case['source']['call'])
                pending = old.get('response_constraints',{}).get('already_scheduled',[])+old.get('budget',{}).get('remaining_builtin_recipes',[])
                expected_pending = {r['semantic_fingerprint']:r['effective_config'] for r in pending}
                restored = {r['semantic_fingerprint']:r['effective_config'] for r in case['context'].get('remaining_builtin_recipes',[])}
                delivered = payload.get('response_constraints',{}).get('already_scheduled',[])+payload.get('budget',{}).get('remaining_builtin_recipes',[])
                assert restored == expected_pending == {r['semantic_fingerprint']:r['effective_config'] for r in delivered}
                assert all(graph.semantic_fingerprint(config)==fp for fp,config in expected_pending.items())
                measured = {graph.semantic_fingerprint(r['candidate']) for r in case['history'] if r.get('status')=='ok' and isinstance(r.get('candidate'),dict)}
                fps = [graph.semantic_fingerprint(a) for a in accepted]
                assert not set(fps)&(set(expected_pending)|measured)
            outcome = {'case':case['id'],'status':'PASS','current_strict_admission_passed':True,'complete_pending_restored':True,
                'no_pending_duplicates':True,'no_measured_duplicates':True,'accepted_count':len(accepted),'accepted_tools':[a['tool'] for a in actions],
                'envelope_receipt_schema_version':resp['planner_envelope']['schema_version'],'production_accepted_equal_saved_receipt':True,
                'native_body_and_current_system_verified':True,'citations_exact_delivered_facts':True,'inspection_deliveries':deliveries,
                'measured_HTTP_seconds':resp['elapsed_seconds'],'receipt':pin(receipt_path),'case_context':pin(context_path)}
            outcomes.append(outcome)
            if str(receipt_path) in final_paths: finals.append(outcome)
            evidence.extend(pin(q) for q in (receipt_path,context_path,events_path,cell/'native_body.json',cell/'payload.json',cell/'pre_http_delivery_gate.json'))
    assert len(finals)==2 and {r['case'] for r in finals}=={'regression_failed_parent_context','classification_late_planner_context'}
    assert all(r['accepted_count']==1 and not r['accepted_tools'] for r in finals)
    report = {'schema':'v41_rev17_independent_live_review_v1','status':'PASS','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'candidate_sha256':EXPECTED,'candidate':pin(ARCHIVE),'source_sha256':inventory,'live_contract':pin(live/'summary.json'),'bounded_call_plan':pin(PLAN),
        'cases':finals,'all_decision_reviews':outcomes,'actual_saved_live_calls_reviewed':len(outcomes),'new_API_calls':0,'fits':0,'outer_data_read':False,
        'quality_claim':False,'full_wave_authorization':False,'evidence_files':evidence,
        'scope':'Exact saved native requests and responses replayed through current production admission with network blocked; no model training or provider request.'}
    target = BASE/'validation/independent_live_review_001.json'
    with target.open('x') as f: json.dump(report,f,indent=2,ensure_ascii=False); f.write('\n')
    print(json.dumps(pin(target)))

if __name__=='__main__':
    socket.socket.connect=forbidden; socket.socket.connect_ex=forbidden; socket.create_connection=forbidden
    main()
