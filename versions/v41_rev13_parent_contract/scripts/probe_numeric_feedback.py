"""Fresh live production Planner cases; no fits, outer data, retries or relaxed parser."""
import argparse, asyncio, copy, datetime, hashlib, json, os, re, statistics, sys, time, zipfile
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[3]
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):
    with Path(p).open('x') as f: json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def record(p):return {'path':str(Path(p).resolve()),'sha256':sha(p)}
def original_cases():
    configs=[('regression_failed_parent_context','v41_rev6_three_hour_20261025','v41','original_regression',12), ('classification_late_planner_context','v41_rev6_three_hour_20261025','v41','original_classification_shift',9)]
    result=[]
    for label,series,arm,task,call in configs:
        logs=list((ROOT/'experiments'/series/'comparison_three_hour/runs/s20261028'/arm/task/'task/frankenml_runs').glob('*/llm_events.jsonl'))
        assert len(logs)==1
        log=logs[0]; rows=[json.loads(s) for s in log.read_text().splitlines()]
        capture=next(r for r in rows if r.get('event')=='request_context' and r.get('call')==call)
        payload=capture['payload']; events=log.parent/'events.jsonl'; trials=log.parent/'trials.json'
        finished={r['trial_id']:r['wall_time'] for r in map(json.loads,events.read_text().splitlines()) if r.get('event') in ('trial_complete','trial_failed')}
        history=[r for r in json.loads(trials.read_text()) if r.get('trial_id') in finished and finished[r['trial_id']]<capture['time']]
        assert history
        parents=[copy.deepcopy(r) for r in history if r['trial_id'] in payload.get('parent_ids',[]) and (r.get('candidate') or {}).get('family')!='llm_ensemble']
        profile=json.loads((log.parent/'profile.json').read_text())
        context=copy.deepcopy(payload['budget']); context['llm_budget']=copy.deepcopy(payload.get('llm_budget',{}))
        restored_pending=None
        if not isinstance(context.get('remaining_builtin_recipes'),list):
            saved=payload.get('response_constraints',{}).get('already_scheduled',[])
            if saved:
                context['remaining_builtin_recipes']=copy.deepcopy(saved)
                context.get('context_omissions',{}).pop('remaining_builtin_recipes',None)
                restored_pending={'source':'captured_response_constraints.already_scheduled',
                    'entries':copy.deepcopy(saved),'scope':'exact recorded effective configurations and fingerprints; not a reconstructed historical queue timeline'}
        context['research_results']=copy.deepcopy(payload.get('research_results',[]))
        if 'search_state' in payload:context['search_state']=copy.deepcopy(payload['search_state'])
        result.append({'id':label,'task':payload['task'],'profile':profile,'history':history,'parents':parents,'context':context,'recent_proposal_rejections':copy.deepcopy(payload.get('recent_proposal_rejections',[])),
            'allowance':float(payload.get('llm_time_allowance_seconds',9000)),
            'source':{'logs':record(log),'events':record(events),'trials':record(trials),'profile':record(log.parent/'profile.json'),'call':call,'captured_time':capture['time'],
                'all_history_completed_before_request':True,'captured_payload_sha256':capture.get('payload_sha256'),'restored_pending':restored_pending}})
    return result
def cases():
    cs=original_cases()
    base=Path(TRAINING_OUTPUT)
    summary=json.loads((base/'summary.json').read_text())
    assert summary['status']=='PASS'
    assert summary['candidate_sha256']==CANDIDATE_SHA
    for case in cs:
        task='regression' if case['task']['task_type']=='regression' else 'classification'
        feedback_path=base/(task+'_numeric_feedback.json')
        feedback=json.loads(feedback_path.read_text())
        assert feedback['status']=='ok' and feedback['training_completed'] is True
        assert feedback['full_run_record_claimed'] is False
        check=feedback['actual_worker_check'];assert sha(check['path'])==check['sha256']
        assert feedback['candidate_archive']['sha256']==CANDIDATE_SHA
        assert sha(feedback['candidate_archive']['path'])==CANDIDATE_SHA
        fresh_record=copy.deepcopy(feedback)
        if task=='regression':
            quality=summary['quality_diagnostics']
            fresh_record['diagnostics']={'validation_audit':{
                'scope':'Bounded real candidate fits on exact TRAIN windows; anchors are historical on identical splits. This is not full-agent admission.',
                'folds':copy.deepcopy(quality['pairs']),
                'all_window_nonworse':quality['all_window_nonworse_predicate']}}
        case['history'].append(fresh_record)
        case['source']['fresh_numeric_feedback']=record(feedback_path)
        case['source']['training_summary']=record(base/'summary.json')
        retirement=json.loads((base/'process_retired.json').read_text());assert retirement['status']=='PASS'
        assert retirement['candidate_sha256']==CANDIDATE_SHA and retirement['summary_sha256']==sha(base/'summary.json')
        assert retirement['no_owned_validation_workers_remaining'] is True and retirement['remaining']==[]
        case['source']['training_retirement']=record(base/'process_retired.json')
        case['id']=task+'_measured_feedback'
    return cs

def one(env,case,out):
    from openai import AsyncOpenAI
    from frankenml_llm import Planner,_extract_json,validate_planner_envelope,request_evidence_summary
    from frankenml_providers import request_parts,sdk_request_arguments,transport_headers,response_parts,canonical_wire_sha256
    from frankenml_search import ExperimentGraph
    cell=out/case['id']; cell.mkdir()
    with patch.dict(os.environ,{'OPENAI_API_KEY':env['OPENAI_API_KEY'],'FRANKEN_LLM_PROVIDER_HEADERS':env.get('FRANKEN_LLM_PROVIDER_HEADERS','none'),'OPENAI_MODEL':env['OPENAI_MODEL'],'OPENAI_BASE_URL':env['OPENAI_BASE_URL'],'FRANKEN_LLM_WIRE_POLICY':'fast_json','FRANKEN_LLM_TOOLKIT':'1','FRANKEN_LLM_THINKING':'default','FRANKEN_BUDGET_MODE':'time'}):
        planner=Planner(case['task'],cell/'planner',time.monotonic()+10800,enabled=True,loop='adaptive',budget_mode='time')
    planner._recent_proposal_rejections=copy.deepcopy(case['recent_proposal_rejections'])
    prior_ids={x['record_id'] for x in planner._recent_proposal_rejections if x.get('record_id')}
    planner._proposal_rejection_ids=list(prior_ids)
    gen=planner._propose_steps(case['profile'],case['history'],case['parents'],case['allowance'],case['context'])
    spec=next(gen); payload=json.loads(spec.payload_json)
    r={'case':case['id'],'source':case['source'],'sdk_retries':0,'absolute_timeout_seconds':120,
       'fits':0,'outer_data_read':False,'passed':False}
    start=time.monotonic()
    original_chat=planner._sdk_chat
    captured=[]
    async def capture(body,timeout_seconds):
        if captured: raise AssertionError('Unexpected second physical request')
        captured.append(body)
        dump(cell/'native_body.json',body)
        dump(cell/'payload.json',json.loads(body['messages'][1]['content']))
        with patch.dict(os.environ,{'FRANKEN_LLM_PROVIDER_HEADERS':env.get('FRANKEN_LLM_PROVIDER_HEADERS','none')}):
            return await original_chat(body,timeout_seconds)
    try:
        with patch.object(planner,'_sdk_chat',side_effect=capture):
            obj=planner._chat(spec.purpose,payload,system=spec.system,remaining_seconds=min(125,case['allowance']))
        r['actual_live_calls']=len(captured)
        events=[json.loads(s) for s in (cell/'planner/llm_events.jsonl').read_text().splitlines()]
        responses=[e for e in events if e['event']=='response']
        r['response_events']=[{k:e.get(k) for k in ('call','status','elapsed_seconds','stop_reason','error','exception_type','terminal_request_failure')} for e in responses]
        assert len(captured)==1 and len(responses)==1 and obj is not None,'production_request_failed'
        response=responses[0];body=captured[0]
        r.update({k:response.get(k) for k in ('stop_reason','reasoning_tokens','response_model')})
        r['visible_response']=response['response'];r['production_request_outcome']='ok'
        payload=json.loads(body['messages'][1]['content'])
        r['native_body']=record(cell/'native_body.json');r['native_body_sha256']=canonical_wire_sha256(body);r['payload']=record(cell/'payload.json')
        assert body['response_format']=={'type':'json_object'} and body['thinking']=={'type':'disabled'}
        assert payload['response_constraints']['max_candidates']==1
        raw_values,raw_actions=validate_planner_envelope(obj)
        reqsha=planner._last_successful_request['request_sha256'];factsha=planner._last_successful_request['observed_facts_sha256']
        try:
            more=gen.send(obj);r['additional_role_requested']=more.purpose;accepted=[];gen.close()
        except StopIteration as done:accepted=done.value or []
        actions=planner.pending_research_actions;rejections=[x for x in planner._recent_proposal_rejections if x.get('record_id') not in prior_ids]
        r['terminal_admission_failure']=copy.deepcopy(planner.summary().get('terminal_admission_failure'))
        audits=[x.get('evidence_audit',{}) for x in accepted+actions]
        budget=int(payload['response_constraints']['max_candidates'])
        r.update(accepted=accepted,actions=actions,rejections=rejections,raw_rejections=len(rejections),max_batch_obeyed=len(raw_values)<=budget,
                 citations_bound=bool(audits) and all(a.get('passed') is True and a.get('request_sha256')==reqsha and a.get('observed_facts_sha256')==factsha for a in audits))
        # Check actual built-in duplicate semantics with the same production fingerprint.
        pending=case['context'].get('remaining_builtin_recipes',[])
        pending_fps={x['semantic_fingerprint'] for x in pending if x.get('semantic_fingerprint')}
        graph=ExperimentGraph(case['task']['task_type'],case['task']['metric'],'portfolio',20261028,llm_loop='adaptive',task_metadata=case['task'].get('task_metadata',{}))
        accepted_fps=[graph.semantic_fingerprint(x) for x in accepted]
        r['accepted_fingerprints']=accepted_fps;r['pending_semantic_fingerprints']=sorted(pending_fps)
        r['delivered_pending_semantic_fingerprints']=[x.get('semantic_fingerprint') for x in payload.get('budget',{}).get('remaining_builtin_recipes',[])]
        r['no_pending_duplicates']=not any(x in pending_fps for x in accepted_fps)
        measured_fps={graph.semantic_fingerprint(x['candidate']) for x in case['history'] if x.get('status')=='ok' and isinstance(x.get('candidate'),dict)}
        r['no_measured_duplicates']=not any(x in measured_fps for x in accepted_fps)
        fresh=json.loads(Path(case['source']['fresh_numeric_feedback']['path']).read_text())
        delivered=[e for e in payload.get('evidence',[]) if e.get('trial_id')==fresh['trial_id']]
        r['fresh_numeric_feedback_delivered']=len(delivered)==1 and delivered[0].get('score')==fresh['score'] and delivered[0].get('utility')==fresh['utility']
        r['fresh_trial_id']=fresh['trial_id'];r['fresh_score']=fresh['score'];r['fresh_utility']=fresh['utility']
        r['fresh_numeric_feedback_source']=case['source']['fresh_numeric_feedback']
        if case['task']['task_type']=='regression':
            expected=case['history'][-1]['diagnostics']['validation_audit']
            r['temporal_diagnostics_delivered']=len(delivered)==1 and delivered[0].get('diagnostics',{}).get('validation_audit')==expected
        else:r['temporal_diagnostics_delivered']=True
        r['passed']=r['terminal_admission_failure'] is None and r['fresh_numeric_feedback_delivered'] and r['temporal_diagnostics_delivered'] and bool(accepted or actions) and not rejections and not r.get('additional_role_requested') and r['max_batch_obeyed'] and r['citations_bound'] and r['no_pending_duplicates'] and r['no_measured_duplicates']
    except Exception as e:
        r.update(error_type=type(e).__name__,http_status=getattr(e,'status_code',None))
        if isinstance(e,(ValueError,AssertionError,ImportError)):r['safe_reason']=str(e)[:500]
    r['wall_seconds']=time.monotonic()-start;r['completed_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    dump(cell/'receipt.json',r)
    print(json.dumps({k:r.get(k) for k in ('case','passed','wall_seconds','raw_rejections','max_batch_obeyed','no_pending_duplicates','error_type','safe_reason')}),flush=True)
    return r
def main(args):
    global TRAINING_OUTPUT,CANDIDATE_SHA
    TRAINING_OUTPUT=args.training_output;CANDIDATE_SHA=args.candidate_sha256
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    candidate=Path(args.candidate).resolve(); assert sha(candidate)==args.candidate_sha256
    src=out/'source_snapshot';src.mkdir()
    with zipfile.ZipFile(candidate) as z:
        assert len(z.namelist())==58 and all(Path(n).name==n and n.endswith('.py') for n in z.namelist());z.extractall(src)
    sys.path.insert(0,str(src)); env=json.loads(Path(args.credentials).read_text());assert env['OPENAI_MODEL']=='mimo-v2.6-flash'
    cs=cases();dump(out/'started.json',{'candidate_sha256':sha(candidate),'source_sha256':{p.name:sha(p) for p in src.glob('*.py')},'helper':record(__file__),'planned_cases':[c['id'] for c in cs],'automatic_retry':False,'fits':0,'outer_data_read':False})
    rows=[]
    for c in cs:
        rows.append(one(env,c,out))
        if not rows[-1]['passed']:break
    passed=len(rows)==len(cs) and all(r['passed'] for r in rows)
    summary={'schema':'v41_rev13_singleton_envelope_contract_v1','status':'PASS' if passed else 'FAIL','candidate_sha256':sha(candidate),'source_sha256':{p.name:sha(p) for p in src.glob('*.py')},'actual_live_calls':sum(r.get('actual_live_calls',0) for r in rows),'all_production_accepted':passed,'max_batch_obeyed':all(r.get('max_batch_obeyed') for r in rows),'raw_rejections':sum(r.get('raw_rejections',0) for r in rows),'no_pending_duplicates':all(r.get('no_pending_duplicates') for r in rows),'median_wall_seconds':statistics.median(r['wall_seconds'] for r in rows),'sum_wall_seconds':sum(r['wall_seconds'] for r in rows),'records':[record(out/r['case']/'receipt.json') for r in rows],'fits':0,'outer_data_read':False,'quality_claim':False,'limitations':'Two fixed TRAIN-only contexts: actual failed CatBoost/Fair parent decision and late classification request from canceled rev12. Production request driver and admission execute once each. Fresh real fit scores and, for regression, both temporal comparisons are appended before the next production request. This is a bounded feedback check, not a full free-search run or outer quality measurement. No automatic retries.'}
    summary.update(schema='v41_rev13_parent_contract_live_contract_v1',live_provider_calls=summary['actual_live_calls'],schema_rejections=summary['raw_rejections'],external_data_read=False,evidence_files=summary['records'])
    dump(out/'summary.json',summary);print(json.dumps({'summary':record(out/'summary.json'),'status':summary['status']}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--candidate',required=True);p.add_argument('--candidate-sha256',required=True);p.add_argument('--credentials',required=True);p.add_argument('--output',required=True);p.add_argument('--training-output',required=True);main(p.parse_args())
