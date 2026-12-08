"""Read-only exact admission and feedback review of an ordinary duplicate."""
import copy, datetime, hashlib, json, os, socket, sys, tempfile, time, zipfile
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[3]; BASE=ROOT/'versions/v41_rev15_inactive_slot_wire'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pin(p):return {'path':str(Path(p).resolve()),'sha256':sha(p)}
def read(p):return json.loads(Path(p).read_text())
def block(*a,**k):raise AssertionError('Independent offline review forbids network')
def main():
    plan_path=BASE/'validation/bounded_call_plan_001.json';plan=read(plan_path)
    output=Path(plan['outputs']['feedback']);training=Path(plan['outputs']['training'])
    cell=output/'decision_01/regression_measured_feedback'
    summary=read(output/'summary.json');receipt=read(cell/'receipt.json');case=read(cell/'case_context.json')
    hashes={str(p):sha(p) for p in (output/'summary.json',cell/'receipt.json',cell/'planner/llm_events.jsonl')}
    assert summary['status']=='FAIL' and summary['actual_live_calls']==1 and len(summary['records'])==1
    assert summary['raw_rejections']==receipt['raw_rejections']==0
    assert receipt['production_request_outcome']=='ok' and receipt['citations_bound'] is True
    assert receipt['terminal_admission_failure'] is None and receipt['no_pending_duplicates'] is False
    assert receipt['no_measured_duplicates'] is True and receipt['production_admission_passed'] is False
    events=[json.loads(s) for s in (cell/'planner/llm_events.jsonl').read_text().splitlines()]
    requests=[r for r in events if r['event']=='request'];responses=[r for r in events if r['event']=='response']
    outcomes=[r for r in events if r['event']=='request_outcome']
    assert len(requests)==len(responses)==len(outcomes)==1
    req,resp=requests[0],responses[0]
    assert resp['status']==outcomes[0]['status']=='ok' and req['retry']==resp['retry']==0
    assert not any(r.get('terminal_request_failure') or r['event'] in ('semantic_admission_failure','proposal_rejected') for r in events)
    assert not (output/'decision_01/classification_measured_feedback').exists()
    fresh_path=training/'regression_numeric_feedback.json';fresh=read(fresh_path)
    fit=read(fresh['actual_worker_check']['path']);assert pin(fresh['actual_worker_check']['path'])==fresh['actual_worker_check']
    assert all(fresh[k]==fit[k] for k in ('score','utility','metric','best_iteration'))
    body,payload=read(cell/'native_body.json'),read(cell/'payload.json')
    assert payload==json.loads(body['messages'][1]['content'])
    delivered=[r for r in payload['evidence'] if r.get('trial_id')==fresh['trial_id']]
    assert len(delivered)==1 and all(delivered[0][k]==fresh[k] for k in ('score','utility'))
    actual=read(training/'summary.json'); windows=delivered[0]['diagnostics']['validation_audit']
    assert windows==case['history'][-1]['diagnostics']['validation_audit']
    assert windows['folds']==actual['quality_diagnostics']['pairs'] and windows['all_window_nonworse'] is False
    for pair in windows['folds']:
        check=read(training/('regression_temporal_%02d'%pair['window'])/'check.json')
        assert pair['candidate_rmse']==check['score'] and pair['candidate_rmse']>pair['historical_anchor_rmse']
    facts={r['fact_id']:r['value'] for r in payload['observed_facts']}
    assert facts[fresh['trial_id']+':score']==fresh['score'] and facts[fresh['trial_id']+':utility']==fresh['utility']
    archive=Path(plan['candidate_archive']['path']);assert pin(archive)==plan['candidate_archive']
    with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{'OPENAI_API_KEY':'offline-placeholder','OPENAI_BASE_URL':'https://opencode.ai/zen/go/v1',
        'OPENAI_MODEL':'mimo-v2.6-flash','FRANKEN_LLM_WIRE_POLICY':'fast_json','FRANKEN_LLM_THINKING':'default','FRANKEN_LLM_TOOLKIT':'1','FRANKEN_BUDGET_MODE':'time'},clear=True):
        source=Path(tmp)/'source';source.mkdir()
        with zipfile.ZipFile(archive) as z:z.extractall(source)
        sys.path.insert(0,str(source));import frankenml_llm as llm
        from frankenml_providers import canonical_wire_sha256
        from frankenml_search import ExperimentGraph
        assert canonical_wire_sha256(body)==req['wire_body_sha256']==resp['wire_body_sha256']
        assert llm.request_evidence_summary(payload)==req['evidence_summary']
        raw=llm._extract_json(resp.get('response',resp.get('response_excerpt')))
        assert llm.planner_envelope_receipt(raw)==resp['planner_envelope']
        planner=llm.Planner(case['task'],Path(tmp)/'logs',time.monotonic()+10800,enabled=True,loop='adaptive',budget_mode='time')
        assert planner._system('planner')==body['messages'][0]['content']
        planner._recent_proposal_rejections=copy.deepcopy(case['recent_proposal_rejections'])
        ids={r.get('record_id') for r in case['recent_proposal_rejections']};planner._proposal_rejection_ids=[x for x in ids if x]
        with patch.object(planner,'_compact_payload',return_value=copy.deepcopy(payload)):
            gen=planner._propose_steps(case['profile'],case['history'],case['parents'],case['allowance'],case['context']);spec=next(gen)
            assert json.loads(spec.payload_json)==payload
            planner._last_successful_request={'call':req['call'],'request_sha256':req['request_sha256'],'observed_facts_sha256':req['evidence_summary']['observed_facts_sha256']}
            try:extra=gen.send(raw)
            except StopIteration as done:accepted=done.value or []
            else:raise AssertionError('Unexpected additional request')
        assert accepted==receipt['accepted'] and planner.pending_research_actions==receipt['actions']==[]
        assert planner._terminal_admission_failure is None and planner.calls==0
        assert not [r for r in planner._recent_proposal_rejections if r.get('record_id') not in ids]
        assert len(accepted)==1 and accepted[0]['evidence_audit']['passed']
        graph=ExperimentGraph(case['task']['task_type'],case['task']['metric'],'portfolio',20261028,llm_loop='adaptive',task_metadata=case['task'].get('task_metadata',{}))
        fingerprint=graph.semantic_fingerprint(accepted[0]);assert fingerprint=='9edc584f637f1595'
        pending=case['context']['remaining_builtin_recipes'];matches=[r for r in pending if r['semantic_fingerprint']==fingerprint]
        assert len(matches)==1 and graph.semantic_fingerprint(matches[0]['effective_config'])==fingerprint
        queued=payload['budget'].get('remaining_builtin_recipes',[])+payload['response_constraints'].get('already_scheduled',[])
        assert any(r['semantic_fingerprint']==fingerprint and r['effective_config']==matches[0]['effective_config'] for r in queued)
        fresh_citations=[r for a in accepted for r in a.get('evidence_claims',[]) if str(r.get('fact_id','')).startswith(fresh['trial_id']+':')]
    assert all(sha(p)==h for p,h in hashes.items())
    report={'schema':'v41_rev15_independent_feedback_duplicate_review_v1','status':'PASS_DIAGNOSIS_RAW_FAILURE_PRESERVED',
        'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'candidate_sha256':plan['candidate_archive']['sha256'],
        'historical_raw_stage_status':'FAIL','transport_parser_citations_and_production_admission_passed':True,
        'ordinary_pending_duplicate':True,'duplicate_fingerprint':fingerprint,'semantic_failures':0,'terminal_latch':None,
        'helper_label_note':'production_admission_passed combines production acceptance and independent pending/measured novelty. Its false value here is solely pending-duplicate rejection; raw value remains unchanged.',
        'fresh_score':fresh['score'],'fresh_utility':fresh['utility'],'exact_numeric_and_both_windows_delivered':True,
        'all_window_nonworse':False,'fresh_fact_citations':fresh_citations,'causal_use_of_feedback_proven':False,
        'classification_feedback_calls':0,'regression_feedback_calls':1,'response_elapsed_seconds':resp['elapsed_seconds'],
        'recommendation':{'separate_first_classification_feedback_supplement_permitted_by_original_bound':True,
            'conditions':['Keep original stage and receipts FAIL immutable.','One first classification feedback request only; no regression retry and no new fits.','Bind exact existing candidate/source/TRAIN fit/refit/reload and numeric record; retain pre-HTTP exact delivery gate.','Use original deadline and original maximum two feedback/six total calls; total would be four.','Register supplement actor and output exclusively, source-review helper before execution, stop without retry on failure.','A duplicate or valid stop is recorded as such, not falsely labeled parser/transport/semantic failure.']},
        'new_API_calls':0,'fits':0,'outer_data_read':False,'raw_receipts_modified':False,
        'evidence_files':[pin(p) for p in [Path(__file__),plan_path,archive,output/'summary.json',cell/'receipt.json',cell/'case_context.json',cell/'native_body.json',cell/'payload.json',cell/'planner/llm_events.jsonl',fresh_path,training/'summary.json',training/'process_retired.json']]}
    target=BASE/'validation/independent_feedback_duplicate_review_001.json'
    with target.open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps(pin(target)))
if __name__=='__main__':
    socket.socket.connect=block;socket.socket.connect_ex=block;socket.create_connection=block
    main()
