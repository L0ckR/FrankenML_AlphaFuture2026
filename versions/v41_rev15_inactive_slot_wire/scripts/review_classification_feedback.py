"""Independent first classification reply and six-TRAIN-fit metadata review."""
import copy, datetime, hashlib, json, os, socket, sys, tempfile, time, zipfile
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[3];BASE=ROOT/'versions/v41_rev15_inactive_slot_wire'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pin(p):return {'path':str(Path(p).resolve()),'sha256':sha(p)}
def checked(r):
    assert pin(r['path'])==r;return Path(r['path'])
def absent(i):
    if i['boot_id']!=Path('/proc/sys/kernel/random/boot_id').read_text().strip():return True
    try:
        p=Path('/proc')/str(i['pid']);raw=(p/'stat').read_text()
        return str(i['start_ticks'])!=raw[raw.rfind(')')+2:].split()[19] or i['namespace']!=os.readlink(p/'ns/pid')
    except (FileNotFoundError,ProcessLookupError):return True
def block(*a,**k):raise AssertionError('Network forbidden in independent feedback replay')
def main():
    plan_path=BASE/'validation/bounded_call_plan_001.json';plan=read(plan_path)
    output=BASE/'validation/bounded_restart_001/live_classification_feedback_supplement_001'
    summary=read(output/'summary.json');started=read(output/'started.json');supp_path=checked(summary['plan']);supp=read(supp_path)
    assert summary['status']=='PASS_FEEDBACK_REPLY' and summary['actual_live_calls']==1 and summary['total_live_calls_including_prior']==4
    assert summary['new_fits']==summary['regression_calls']==summary['api_retries']==0
    assert summary['original_FAIL_modified'] is False and summary['external_data_read'] is False
    assert supp['original_plan']==pin(plan_path) and supp['fixed_deadline_utc']==plan['fixed_deadline_utc']
    checked(supp['helper']);assert started['plan']==pin(supp_path) and absent(started['actor'])
    assert supp['selected_case']['id']=='classification_measured_feedback'
    for p in supp['previous_state']['evidence']:checked(p)
    prior=read(checked(summary['original_feedback_summary']));assert prior['status']=='FAIL' and prior['actual_live_calls']==1
    assert not (Path(plan['outputs']['feedback'])/'decision_01/classification_measured_feedback').exists()
    diagnosis_path=BASE/'validation/independent_feedback_duplicate_review_001.json'
    assert sha(diagnosis_path)=='41cecf6cdb0ade25132af815974c209734841538797953e7ffff90971c943e8d'
    diagnosis=read(diagnosis_path);assert diagnosis['classification_feedback_calls']==0 and diagnosis['ordinary_pending_duplicate'] is True
    for p in diagnosis['evidence_files']:checked(p)
    tr=Path(plan['outputs']['training']);ts=read(tr/'summary.json');tp=read(tr/'plan.json');retired=read(tr/'process_retired.json')
    archive=checked(plan['candidate_archive']);digest=sha(archive)
    assert ts['candidate_sha256']==tp['candidate_sha256']==digest and ts['status']=='PASS'
    assert tp['bounded_call_plan']==pin(plan_path)
    initial=read(checked(tp['independent_live_review']));assert initial['status']=='PASS' and initial['candidate_sha256']==digest
    assert initial['live_contract']==tp['live_contract']
    assert all(all(c[k] for k in ('current_strict_admission_passed','complete_pending_restored','no_pending_duplicates','no_measured_duplicates')) for c in initial['cases'])
    assert len(initial['cases'])==2 and ts['physical_worker_fits']==6 and ts['full_refit_workers']==2
    assert retired['status']=='PASS' and retired['summary_sha256']==sha(tr/'summary.json') and retired['remaining']==[]
    assert all(absent(i) for i in retired['identities']) and ts['actor'] in retired['identities']
    assert all(i in retired['identities'] for i in ts['workers'])
    evidence=[pin(p) for p in (Path(__file__),plan_path,supp_path,output/'summary.json',output/'started.json',diagnosis_path,tr/'summary.json',tr/'plan.json',tr/'process_retired.json')]
    fit_checks={}
    for row in ts['cases']:
        folder=tr/row['name'];check=read(folder/'check.json');assert check==row
        assert check['status']=='PASS' and check['returncode']==0 and check['fit_completed'] and check['reload_prediction_equal'] and check['finite_predictions']
        if check['refit']:assert check['full_refit_complete']
        for k in ('request','result','saved_model'):checked(check[k])
        req=read(check['request']['path']);result=read(check['result']['path'])
        assert req['save_model'] is True and result['actual_training_rows']==check['training_rows'] and result['actual_validation_rows']==check['validation_rows']
        assert all(result['isolation'][k] for k in ('sandboxed','filesystem_isolated','network_isolated'))
        ps=read(folder/'process_started.json');pe=read(folder/'process_retired.json')
        assert ps['identity'] in pe['identities'] and pe['remaining']==[] and pe['returncode']==0 and all(absent(i) for i in pe['identities'])
        fit_checks[row['name']]=check;evidence.extend(pin(p) for p in (folder/'check.json',folder/'process_started.json',folder/'process_retired.json',Path(check['request']['path']),Path(check['result']['path'])))
    assert len(fit_checks)==6
    historical=read(checked(ts['quality_diagnostics']['historical_anchor_source']))
    oldplan_record=next(r for r in tp['source_inputs'] if r['path'].endswith('/valid_lag_exactzip_001/plan.json'));oldplan=read(checked(oldplan_record))
    for i in (1,2):
        oldfold=oldplan['folds'][i-1];newfold=next(r for r in tp['fixtures'] if r['name']==f'regression_temporal_{i:02d}')
        assert oldfold['split_hash']==newfold['split_hash'] and oldfold['fold_id']==newfold['fold_id']
        assert oldfold['train_rows']==newfold['training_rows'] and oldfold['valid_rows']==newfold['validation_rows']
    cell=output/'classification_measured_feedback';receipt=read(checked(summary['records'][0]));case=read(cell/'case_context.json')
    assert case==supp['selected_case'] and receipt['actual_live_calls']==1 and receipt['production_request_outcome']=='ok'
    assert receipt['terminal_admission_failure'] is None and receipt['raw_rejections']==0 and receipt['citations_bound'] is True
    gate=read(cell/'pre_http_delivery_gate.json');assert gate['status']=='PASS' and gate['fresh_feedback_checked'] is True
    events_path=cell/'planner/llm_events.jsonl';events=[json.loads(s) for s in events_path.read_text().splitlines()]
    reqs=[r for r in events if r['event']=='request'];resps=[r for r in events if r['event']=='response'];outcomes=[r for r in events if r['event']=='request_outcome']
    assert len(reqs)==len(resps)==len(outcomes)==1;request,response=reqs[0],resps[0]
    assert response['status']==outcomes[0]['status']=='ok' and request['retry']==response['retry']==0
    assert not any(r.get('terminal_request_failure') or r['event'] in ('proposal_rejected','semantic_admission_failure') for r in events)
    fresh_path=tr/'classification_numeric_feedback.json';fresh=read(fresh_path);check=fit_checks['classification_primary']
    assert read(checked(fresh['actual_worker_check']))==check and all(fresh[k]==check[k] for k in ('score','utility','metric','best_iteration'))
    accepted_path=checked(tp['accepted_candidates']['classification']);original=read(accepted_path)
    assert fresh['candidate']==original==read(check['request']['path'])['candidate']
    assert fresh['candidate_archive']==pin(archive) and fresh['full_run_record_claimed'] is False
    assert request['time']>datetime.datetime.fromisoformat(retired['created_utc']).timestamp()
    body,payload=read(cell/'native_body.json'),read(cell/'payload.json');assert payload==json.loads(body['messages'][1]['content'])
    delivered=[r for r in payload['evidence'] if r.get('trial_id')==fresh['trial_id']]
    assert len(delivered)==1 and all(delivered[0][k]==fresh[k] for k in ('score','utility'))
    facts={r['fact_id']:r['value'] for r in payload['observed_facts']}
    assert facts[fresh['trial_id']+':score']==fresh['score'] and facts[fresh['trial_id']+':utility']==fresh['utility']
    with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{'OPENAI_API_KEY':'offline-placeholder','OPENAI_BASE_URL':'https://opencode.ai/zen/go/v1','OPENAI_MODEL':'mimo-v2.6-flash',
        'FRANKEN_LLM_WIRE_POLICY':'fast_json','FRANKEN_LLM_THINKING':'default','FRANKEN_LLM_TOOLKIT':'1','FRANKEN_BUDGET_MODE':'time'},clear=True):
        source=Path(tmp)/'source';source.mkdir()
        with zipfile.ZipFile(archive) as z:z.extractall(source)
        sys.path.insert(0,str(source));import frankenml_llm as llm
        from frankenml_providers import canonical_wire_sha256,request_parts
        from frankenml_parent_contract import assert_parent_capabilities
        assert canonical_wire_sha256(body)==request['wire_body_sha256']==response['wire_body_sha256']
        assert llm.request_evidence_summary(payload)==request['evidence_summary']
        assert_parent_capabilities(payload,payload['response_constraints']['parent_capabilities'])
        assert payload['response_constraints']['feature_controls']==llm._requested_feature_control_contract()
        assert payload['response_constraints']['evidence_claims']==llm._evidence_claims_response_contract(payload)
        planner=llm.Planner(case['task'],Path(tmp)/'logs',time.monotonic()+10800,enabled=True,loop='adaptive',budget_mode='time')
        assert planner._system('planner')==body['messages'][0]['content'];cap=request['completion_limit_parameter']
        assert request_parts('chat_completions',body['model'],'unused','unused',planner._system('planner'),body['messages'][1]['content'],body[cap],output_limit_parameter=cap,base_url='https://opencode.ai/zen/go/v1',wire_policy='fast_json')[0]==body
        parsed=llm._extract_json(response.get('response',response.get('response_excerpt')));assert llm.planner_envelope_receipt(parsed)==response['planner_envelope']
        planner._recent_proposal_rejections=copy.deepcopy(case['recent_proposal_rejections']);ids={r.get('record_id') for r in case['recent_proposal_rejections']};planner._proposal_rejection_ids=[x for x in ids if x]
        with patch.object(planner,'_compact_payload',return_value=copy.deepcopy(payload)):
            gen=planner._propose_steps(case['profile'],case['history'],case['parents'],case['allowance'],case['context']);spec=next(gen);assert json.loads(spec.payload_json)==payload
            planner._last_successful_request={'call':request['call'],'request_sha256':request['request_sha256'],'observed_facts_sha256':request['evidence_summary']['observed_facts_sha256']}
            try:extra=gen.send(parsed)
            except StopIteration as done:accepted=done.value or []
            else:raise AssertionError('Unexpected additional request')
        actions=planner.pending_research_actions;assert accepted==receipt['accepted'] and actions==receipt['actions']
        assert not [r for r in planner._recent_proposal_rejections if r.get('record_id') not in ids] and planner._terminal_admission_failure is None and planner.calls==0
        assert all(a['evidence_audit']['passed'] and a['evidence_audit']['request_sha256']==request['request_sha256'] and a['evidence_audit']['observed_facts_sha256']==request['evidence_summary']['observed_facts_sha256'] for a in accepted+actions)
        citations=[c for a in accepted+actions for c in a.get('evidence_claims',[]) if str(c.get('fact_id','')).startswith(fresh['trial_id']+':')]
    evidence.extend(pin(p) for p in (archive,fresh_path,accepted_path,cell/'receipt.json',cell/'case_context.json',cell/'pre_http_delivery_gate.json',cell/'native_body.json',cell/'payload.json',events_path))
    report={'schema':'v41_rev15_independent_classification_feedback_review_v1','status':'PASS_CLASSIFICATION_FEEDBACK','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'candidate_sha256':digest,'transport_passed':True,'production_admission_passed':True,'citations_exact_delivered_facts':True,'exact_fresh_score_utility_delivered':True,
        'original_feedback_FAIL_preserved':True,'first_classification_feedback_call':True,'classification_feedback_calls':1,'regression_retry_calls':0,'new_fits':0,'new_API_calls':0,
        'raw_receipts_modified':False,'outer_data_read':False,'fresh_macro_F1':fresh['score'],'fresh_utility':fresh['utility'],'fresh_fact_citations':citations,'causal_use_of_feedback_proven':False,
        'followup_recipe_trained':False,'accepted_followup_tools':[a['tool'] for a in actions],'pending_duplicate':receipt['no_pending_duplicates'] is False,'measured_duplicate':receipt['no_measured_duplicates'] is False,
        'actual_training_review':{'status':'PASS','physical_worker_fits':6,'full_refit_workers':2,'reload_checks':6,'training_workers_retired':True,'same_temporal_windows_verified':True,'all_window_nonworse':False,
            'scope':'Recorded exact reload equality, all saved-model hashes, source requests/results and physical worker identities verified; no new predictions or fits.'},
        'training_summary':pin(tr/'summary.json'),'classification_feedback_summary':pin(output/'summary.json'),'HTTP_seconds':response['elapsed_seconds'],
        'quality_claim':False,'full_wave_authorization':False,'evidence_files':evidence}
    target=BASE/'validation/independent_classification_feedback_review_001.json'
    with target.open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps(pin(target)))
if __name__=='__main__':
    socket.socket.connect=block;socket.socket.connect_ex=block;socket.create_connection=block
    main()
