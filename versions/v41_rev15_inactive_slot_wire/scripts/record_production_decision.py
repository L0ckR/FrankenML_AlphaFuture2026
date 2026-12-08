"""Transparent original-SDK recorder with pre-HTTP disclosure gates; no production logic changes.
Adapted from pinned rev13 probe_parent_contract.one; saved one decision context per cell.
"""
import copy, datetime, hashlib, json, os, time
from pathlib import Path
from unittest.mock import patch
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):
    with Path(p).open('x') as f: json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def record(p):return {'path':str(Path(p).resolve()),'sha256':sha(p)}

def guard_delivered(payload, case):
    checks=[]
    for expected in case.get('bounded_inspection_deliveries', []):
        found=[r for r in payload.get('research_results', []) if r.get('trial_id')==expected['trial_id']]
        if len(found)!=1 or found[0].get('representation',{}).get('representation')!=expected['disclaimer']:
            raise AssertionError('Bounded TRAIN-only query disclosure missing before HTTP')
        source = expected['source_result']
        if sha(source['path']) != source['sha256']: raise AssertionError('Bounded inspection source changed')
        from frankenml_context import compact_tool_result
        expected_view = compact_tool_result(json.loads(Path(source['path']).read_text()))['inspection']
        actual_view = found[0].get('inspection')
        if not isinstance(actual_view, dict) or not actual_view.get('features') or actual_view != expected_view:
            raise AssertionError('Exact compacted bounded inspection statistics absent before HTTP')
        checks.append({'trial_id':expected['trial_id'],'TRAIN_only_disclaimer_delivered':True})
    fresh=case.get('source',{}).get('fresh_numeric_feedback')
    if fresh:
        if sha(fresh['path'])!=fresh['sha256']:raise AssertionError('Fresh feedback source changed')
        value=json.loads(Path(fresh['path']).read_text())
        found=[r for r in payload.get('evidence',[]) if r.get('trial_id')==value['trial_id']]
        if len(found)!=1 or found[0].get('score')!=value['score'] or found[0].get('utility')!=value['utility']:
            raise AssertionError('Fresh numeric feedback absent before HTTP')
        if case['task']['task_type']=='regression':
            expected=case['history'][-1]['diagnostics']['validation_audit']
            if found[0].get('diagnostics',{}).get('validation_audit')!=expected:
                raise AssertionError('Both temporal comparisons absent before HTTP')
    return checks

def one(env,case,out):
    from openai import AsyncOpenAI
    from frankenml_llm import Planner,_extract_json,validate_planner_envelope,request_evidence_summary
    from frankenml_providers import request_parts,sdk_request_arguments,transport_headers,response_parts,canonical_wire_sha256
    from frankenml_search import ExperimentGraph
    cell=out/case['id']; cell.mkdir()
    dump(cell/'case_context.json',case)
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
        try: delivery_checks=guard_delivered(json.loads(body['messages'][1]['content']),case)
        except Exception as error:
            r['pre_http_guard_error']={'error_type':type(error).__name__,'safe_reason':str(error)[:500]}
            raise
        dump(cell/'pre_http_delivery_gate.json',{'status':'PASS','checks':delivery_checks,'fresh_feedback_checked':bool(case.get('source',{}).get('fresh_numeric_feedback'))})
        dump(cell/'native_body.json',body)
        dump(cell/'payload.json',json.loads(body['messages'][1]['content']))
        captured.append(body)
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
        from frankenml_parent_contract import assert_parent_capabilities
        assert_parent_capabilities(payload,payload['response_constraints']['parent_capabilities'])
        r['parent_capabilities_source_bound']=True
        r['terminal_admission_failure']=copy.deepcopy(planner._terminal_admission_failure)
        r['valid_stop'] = not raw_values and not raw_actions and not accepted and not actions
        r['production_admission_passed'] = not rejections and not r.get('additional_role_requested') and r['max_batch_obeyed'] and (r['citations_bound'] or r['valid_stop']) and r['no_pending_duplicates'] and r['no_measured_duplicates'] and r['terminal_admission_failure'] is None
        r['decision_kind'] = 'candidate' if accepted else ('research_action' if actions else 'valid_stop')
        r['passed'] = r['production_admission_passed']
        r['training_chain_available'] = bool(accepted)
    except Exception as e:
        r.update(error_type=type(e).__name__,http_status=getattr(e,'status_code',None))
        if isinstance(e,(ValueError,AssertionError,ImportError)):r['safe_reason']=str(e)[:500]
    r['actual_live_calls']=len(captured)
    r['sdk_delegate_invocations']=len(captured)
    r['case_context']=record(cell/'case_context.json')
    r['wall_seconds']=time.monotonic()-start;r['completed_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    dump(cell/'receipt.json',r)
    print(json.dumps({k:r.get(k) for k in ('case','passed','wall_seconds','raw_rejections','max_batch_obeyed','no_pending_duplicates','error_type','safe_reason')}),flush=True)
    return r
