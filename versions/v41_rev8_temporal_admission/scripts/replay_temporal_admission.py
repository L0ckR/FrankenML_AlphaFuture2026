"""Read-only exact archive regression replay; no fitting or provider access."""
from pathlib import Path
import argparse, copy, hashlib, importlib.util, json, os, sys, tempfile, time, zipfile
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'versions/v41_rev8_temporal_admission'
OLD=ROOT/'versions/v41_rev7_measured_memory'
WORK=ROOT/'experiments/v41_rev2_three_hour_20261024/comparison_three_hour/runs/s20261028/v41/original_regression/task/frankenml_runs/20261024T234413_40b1e4bdb3824233bce1b419861e0bc4'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def record(p):return {'path':str(Path(p).resolve()),'sha256':sha(p)}
def main(args):
 archive=Path(args.archive).resolve();assert sha(archive)==args.sha256
 live=OLD/'validation/live_contract_001';start=json.loads((live/'started.json').read_text());helper=OLD/'scripts/probe_actual_contract.py'
 assert sha(helper)==start['helper']['sha256']
 with tempfile.TemporaryDirectory(prefix='rev8-offline-admission-') as tmp:
  src=Path(tmp)/'src';src.mkdir()
  with zipfile.ZipFile(archive) as z:
   assert len(z.namelist())==57 and all(Path(n).name==n and n.endswith('.py') for n in z.namelist());z.extractall(src)
  inventory={p.name:sha(p) for p in src.glob('*.py')};sys.path.insert(0,str(src))
  from frankenml_llm import Planner,_extract_json,request_evidence_summary
  from frankenml_providers import canonical_wire_sha256
  from frankenml_research import make_observed_facts,validate_evidence_claims
  from frankenml_candidates import validate_candidate_semantics,effective_config
  from frankenml_search import ExperimentGraph,sanitize
  spec=importlib.util.spec_from_file_location('historical_live_source',helper);h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
  cases={c['id']:c for c in h.cases()};rows=[];evidence=[record(archive),record(helper),record(live/'started.json'),record(live/'summary.json')]
  def replay(case,payload,obj,binding,name):
   planner=Planner(case['task'],Path(tmp)/name,time.monotonic()+10800,enabled=False,loop='adaptive',budget_mode='time')
   planner._recent_proposal_rejections=copy.deepcopy(case['recent_proposal_rejections']);prior={x['record_id'] for x in planner._recent_proposal_rejections if x.get('record_id')};planner._proposal_rejection_ids=list(prior)
   with patch.object(planner,'_compact_payload',return_value=copy.deepcopy(payload)):
    gen=planner._propose_steps(case['profile'],case['history'],case['parents'],case['allowance'],case['context']);request=next(gen)
    assert json.loads(request.payload_json)==payload;planner._last_successful_request=binding
    try:extra=gen.send(obj);additional=extra.purpose;accepted=[];gen.close()
    except StopIteration as done:accepted=done.value or [];additional=None
   rejected=[x for x in planner._recent_proposal_rejections if x.get('record_id') not in prior]
   generated=planner._compact_payload(case['profile'],case['history'],case['parents'],case['allowance'],case['context'])
   assert generated['observed_facts']==make_observed_facts(generated)
   return planner,accepted,planner.pending_research_actions,rejected,additional,request,generated
  with patch('socket.socket',side_effect=AssertionError('network denied')),patch.dict(os.environ,{'FRANKEN_LLM_WIRE_POLICY':'baseline','FRANKEN_LLM_TOOLKIT':'1','FRANKEN_LLM_THINKING':'default','FRANKEN_BUDGET_MODE':'time'},clear=True):
   for name in start['planned_cases']:
    case=cases[name];cell=live/name;receipt=json.loads((cell/'receipt.json').read_text());payload=json.loads((cell/'payload.json').read_text());body=json.loads((cell/'native_body.json').read_text())
    assert receipt['passed'] is True and canonical_wire_sha256(body)==receipt['native_body_sha256']
    for item in (receipt['native_body'],receipt['payload']):assert sha(item['path'])==item['sha256']
    assert body['messages'][1]['content']==json.dumps(payload,ensure_ascii=False,separators=(',',':'))
    assert payload['observed_facts']==make_observed_facts(payload)
    binding={'call':1,'request_sha256':hashlib.sha256(json.dumps(body,ensure_ascii=False).encode()).hexdigest(),'observed_facts_sha256':request_evidence_summary(payload)['observed_facts_sha256']}
    planner,accepted,actions,rejected,extra,spec,generated=replay(case,payload,_extract_json(receipt['visible_response']),binding,name)
    assert accepted==receipt['accepted'] and actions==receipt['actions'] and rejected==receipt['rejections'] and not rejected and extra is None
    assert all(validate_evidence_claims(x,payload['observed_facts'],require=True)['passed'] for x in accepted+actions)
    assert generated['measured_recipe_catalogue']==payload['measured_recipe_catalogue']
    graph=ExperimentGraph(case['task']['task_type'],case['task']['metric'],'portfolio',20261028,llm_loop='adaptive',task_metadata=case['task'].get('task_metadata',{}))
    fingerprints=[graph.semantic_fingerprint(c) for c in accepted]
    assert fingerprints==receipt['accepted_fingerprints']
    rows.append({'case':name,'status':'PASS','accepted_candidates':len(accepted),'accepted_actions':len(actions),'exact_accepted_recipe_provenance_unchanged':True,'native_original_body_hash_verified':True,'old_native_system_sha256':hashlib.sha256(body['messages'][0]['content'].encode()).hexdigest(),'new_production_system_sha256':hashlib.sha256(spec.system.encode()).hexdigest(),'actual_old_response_replayed_under_new_parser':True,'citations_bound':True,'complete_facts_regenerated':True,'measured_memory_unchanged':True,'accepted_fingerprints':fingerprints})
    evidence.extend(record(cell/n) for n in ['receipt.json','native_body.json','payload.json'])
   events=[json.loads(l) for l in (WORK/'llm_events.jsonl').read_text().splitlines()];capture=next(e for e in events if e.get('event')=='request_context' and e.get('call')==4);response=next(e for e in events if e.get('event')=='response' and e.get('call')==4)
   payload=capture['payload'];finish={e['trial_id']:e['wall_time'] for e in map(json.loads,(WORK/'events.jsonl').read_text().splitlines()) if e.get('event') in ('trial_complete','trial_failed')}
   history=[r for r in json.loads((WORK/'trials.json').read_text()) if r.get('trial_id') in finish and finish[r['trial_id']]<capture['time']]
   case={'task':payload['task'],'profile':json.loads((WORK/'profile.json').read_text()),'history':history,'parents':[r for r in history if r['trial_id'] in payload.get('parent_ids',[])],'allowance':float(payload.get('llm_time_allowance_seconds',9000)),'recent_proposal_rejections':copy.deepcopy(payload.get('recent_proposal_rejections',[])),'context':copy.deepcopy(payload['budget'])}
   case['context'].update(llm_budget=copy.deepcopy(payload.get('llm_budget',{})),research_results=copy.deepcopy(payload.get('research_results',[])))
   if 'search_state' in payload:case['context']['search_state']=copy.deepcopy(payload['search_state'])
   binding={'call':4,'request_sha256':response['request_sha256'],'observed_facts_sha256':request_evidence_summary(payload)['observed_facts_sha256']}
   planner,accepted,actions,rejected,extra,spec,generated=replay(case,payload,_extract_json(response['response']),binding,'actual_t008')
   assert not accepted and not actions and len(rejected)==1 and extra is None
   assert rejected[0]['reason']=='incompatible_recipe_semantics'
   expected='Temporal lag column cannot be a time or entity-key column: floor_area'
   assert expected in json.dumps(rejected[0])
   assert any(r.get('record_id')==rejected[0].get('record_id') and expected in json.dumps(r) for r in generated['recent_proposal_rejections'])
   candpath=WORK/'trials/t008_3b24624d/candidate.json';candidate=json.loads(candpath.read_text());before=digest(candidate);boundaries=[]
   for label,fn in [('shared_semantics',lambda:validate_candidate_semantics(candidate,task_type='regression',metric='rmse')),('effective_config',lambda:effective_config(candidate,task_type='regression',metric='rmse')),('graph_sanitize',lambda:sanitize(candidate))]:
    try:fn();raise AssertionError(label+' accepted invalid temporal recipe')
    except ValueError as e:assert str(e)==expected;boundaries.append(label)
   assert digest(candidate)==before
   failure={'case':'actual_t008_call4','status':'PASS_REJECTED_BEFORE_QUEUE','accepted_candidates':0,'actions':0,'new_rejections':1,'reason':rejected[0]['reason'],'safe_error':expected,'rejection_feedback_in_next_production_payload':True,'complete_facts_after_rejection':True,'candidate_input_unchanged':True,'data_free_boundaries':boundaries,'original_request_sha256':binding['request_sha256'],'original_failed_evidence':record(WORK/'trials/t008_3b24624d/evidence.json'),'new_api_calls':0,'new_worker_starts':0,'new_fits':0}
   evidence.extend(record(WORK/n) for n in ['llm_events.jsonl','events.jsonl','trials.json','profile.json']);evidence.append(record(candpath))
  out={'schema':'v41_rev8_independent_temporal_admission_replay_v1','status':'PASS','archive_sha256':args.sha256,'source_sha256':inventory,'historical_live_archive_sha256':start['candidate_sha256'],'historical_cases':rows,'actual_failure_replay':failure,'new_api_calls':0,'new_fits':0,'external_data_read':False,'network_denied':True,'original_records_modified':False,'evidence_files':evidence,'helper':record(__file__),'limitations':['Saved historical outputs replayed under new admission; no fresh live compatibility or quality is asserted.','Original native request bytes belong to rev7; new system vocabulary is separately hashed and was not sent by this replay.','Data-dependent existence, dtype and time-support checks still belong to actual-frame validation.']}
  output=BASE/'validation/independent_temporal_admission_replay_001.json';output.parent.mkdir(exist_ok=True)
  with output.open('x') as f:json.dump(out,f,ensure_ascii=False,indent=2,allow_nan=False)
  print(json.dumps({'status':out['status'],'report':record(output),'historical_cases':len(rows),'failure':failure}))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--archive',required=True);p.add_argument('--sha256',required=True);main(p.parse_args())
