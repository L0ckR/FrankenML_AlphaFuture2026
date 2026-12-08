"""Offline exact-ZIP replay of immutable live receipts; no network or fitting."""
from pathlib import Path
import copy, hashlib, importlib.util, json, os, sys, tempfile, time, zipfile
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'versions/v41_rev9_openrouter_reasoning'
LIVE=BASE/'validation/live_failure_contract_001'
ARCHIVE=ROOT/'submissions/frankenml_solution_v41_rev9_openrouter_reasoning_candidate_flat.zip'
EXPECTED='1ac820824b978dd40994eba2eae8435daf642466d9e82f30d360920c83e62f16'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def record(p):return {'path':str(Path(p).resolve()),'sha256':sha(p)}
def main():
 assert sha(ARCHIVE)==EXPECTED
 start=json.loads((LIVE/'started.json').read_text());live_summary=json.loads((LIVE/'summary.json').read_text())
 assert start['candidate_sha256']==live_summary['candidate_sha256']==EXPECTED
 assert len(start['planned_cases'])==1
 helper=Path(start['helper']['path'])
 assert sha(helper)==start['helper']['sha256']
 with tempfile.TemporaryDirectory(prefix='v41rev9-offline-') as d:
  src=Path(d)/'src';src.mkdir()
  with zipfile.ZipFile(ARCHIVE) as z:
   assert len(z.namelist())==57 and all(Path(n).name==n and n.endswith('.py') for n in z.namelist());z.extractall(src)
  inventory={p.name:sha(p) for p in src.glob('*.py')}
  assert inventory==start['source_sha256']
  sys.path.insert(0,str(src))
  from frankenml_llm import Planner,_extract_json,validate_planner_envelope,request_evidence_summary
  from frankenml_providers import canonical_wire_sha256
  from frankenml_research import make_observed_facts,validate_evidence_claims
  from frankenml_search import ExperimentGraph
  spec=importlib.util.spec_from_file_location('bound_live_case_source',helper);h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
  source_cases={c['id']:c for c in h.cases()};rows=[];evidence=[record(ARCHIVE),record(helper),record(LIVE/'started.json'),record(LIVE/'summary.json')]
  with patch('socket.socket',side_effect=AssertionError('network denied')),patch.dict(os.environ,{'FRANKEN_LLM_WIRE_POLICY':'baseline','FRANKEN_LLM_TOOLKIT':'1','FRANKEN_LLM_THINKING':'default','FRANKEN_BUDGET_MODE':'time'},clear=True):
   completed_names=[name for name in start['planned_cases'] if (LIVE/name/'receipt.json').exists()]
   for name in completed_names:
    case=source_cases[name];cell=LIVE/name
    receipt=json.loads((cell/'receipt.json').read_text());payload=json.loads((cell/'payload.json').read_text());body=json.loads((cell/'native_body.json').read_text())
    for item in (receipt['native_body'],receipt['payload']):assert sha(item['path'])==item['sha256']
    for item in case['source'].values():
     if isinstance(item,dict) and 'path' in item and 'sha256' in item:assert sha(item['path'])==item['sha256']
    assert receipt['source']==case['source']
    assert canonical_wire_sha256(body)==receipt['native_body_sha256']
    assert set(body)=={'model','messages','response_format','thinking','max_completion_tokens'}
    assert body['model']=='mimo-v2.6-flash' and body['response_format']=={'type':'json_object'} and body['thinking']=={'type':'disabled'} and body['max_completion_tokens']==8192
    assert len(body['messages'])==2 and [m['role'] for m in body['messages']]==['system','user']
    assert body['messages'][1]['content']==json.dumps(payload,ensure_ascii=False,separators=(',',':'))
    assert receipt['response_model']=='mimo-v2.6-flash' and receipt['stop_reason']!='length'
    assert payload['observed_facts']==make_observed_facts(payload)
    planner=Planner(case['task'],Path(d)/name,time.monotonic()+10800,enabled=False,loop='adaptive',budget_mode='time')
    planner._recent_proposal_rejections=copy.deepcopy(case['recent_proposal_rejections'])
    prior_ids={x['record_id'] for x in planner._recent_proposal_rejections if x.get('record_id')};planner._proposal_rejection_ids=list(prior_ids)
    with patch.object(planner,'_compact_payload',return_value=copy.deepcopy(payload)):
     gen=planner._propose_steps(case['profile'],case['history'],case['parents'],case['allowance'],case['context']);request=next(gen)
     assert request.system==body['messages'][0]['content'] and json.loads(request.payload_json)==payload
     raw=_extract_json(receipt['visible_response']);values,actions_raw=validate_planner_envelope(raw)
     reqsha=hashlib.sha256(json.dumps(body,ensure_ascii=False).encode()).hexdigest();factsha=request_evidence_summary(payload)['observed_facts_sha256']
     planner._last_successful_request={'call':1,'request_sha256':reqsha,'observed_facts_sha256':factsha}
     try:
      extra=gen.send(raw);additional=extra.purpose;accepted=[];gen.close()
     except StopIteration as done:accepted=done.value or [];additional=None
    actions=planner.pending_research_actions
    rejections=[x for x in planner._recent_proposal_rejections if x.get('record_id') not in prior_ids]
    assert accepted==receipt.get('accepted',[]) and actions==receipt.get('actions',[]) and rejections==receipt.get('rejections',[])
    graph=ExperimentGraph(case['task']['task_type'],case['task']['metric'],'portfolio',20261028,llm_loop='adaptive',task_metadata=case['task'].get('task_metadata',{}))
    pending={x['semantic_fingerprint'] for x in case['context'].get('remaining_builtin_recipes',[]) if x.get('semantic_fingerprint')}
    measured={graph.semantic_fingerprint(x['candidate']) for x in case['history'] if x.get('status')=='ok' and isinstance(x.get('candidate'),dict)}
    accepted_ids=[graph.semantic_fingerprint(x) for x in accepted]
    audits=[x.get('evidence_audit',{}) for x in accepted+actions]
    citation_ok=bool(audits) and all(a.get('passed') is True and a.get('request_sha256')==reqsha and a.get('observed_facts_sha256')==factsha for a in audits) and all(validate_evidence_claims(x,payload['observed_facts'],require=True)['passed'] for x in accepted+actions)
    passed=bool(accepted or actions) and not rejections and additional is None and citation_ok and len(values)<=payload['response_constraints']['max_candidates'] and not(set(accepted_ids)&pending) and not(set(accepted_ids)&measured)
    rows.append({'case':name,'passed':passed,'source_live_passed':receipt['passed'],'raw_candidates':len(values),'raw_actions':len(actions_raw),'accepted_candidates':len(accepted),'accepted_actions':len(actions),'new_rejections':len(rejections),'additional_role':additional,'native_body_hash_verified':True,'exact_delivered_payload_replayed':True,'full_production_acceptance_exact_match':True,'exact_citations_bound':citation_ok,'facts_recomputed_from_visible_payload':True,'no_pending_duplicates':not(set(accepted_ids)&pending),'no_measured_duplicates':not(set(accepted_ids)&measured),'accepted_fingerprints':accepted_ids,'accepted_families':[x.get('family') for x in accepted],'accepted_parents':[x.get('parent_id') for x in accepted],'accepted_recipes_sha256':digest(accepted),'actions_sha256':digest(actions),'visible_response_sha256':hashlib.sha256(receipt['visible_response'].encode()).hexdigest(),'live_wall_seconds':receipt['wall_seconds']})
    evidence.extend(record(p) for p in (cell/'receipt.json',cell/'native_body.json',cell/'payload.json'))
  out={'schema':'v41_rev9_independent_fresh_failure_context_live_replay_v1','status':'PASS' if len(rows)==1 and all(r['passed'] for r in rows) else 'FAIL','candidate_sha256':EXPECTED,'source_sha256':inventory,'new_api_calls':0,'fits':0,'external_data_read':False,'network_denied':True,'original_live_receipts_modified':False,'planned_cases':start['planned_cases'],'completed_case_count':len(rows),'unexecuted_cases':[name for name in start['planned_cases'] if name not in completed_names],'cases':rows,'evidence_files':evidence,'helper':record(__file__),'limitations':['This is one fresh MiMo reply under the exact rev9 source to the actual stopped-run temporal-admission failure context. It is not an OpenRouter/Qwen measurement. It establishes contract acceptance, not future reliability or model quality.','Duplicate identity uses the unchanged exact graph semantic recipe normalization without loading training arrays; data-specific inactive-feature certificates are not reconstructed.']}
  output=BASE/'validation/independent_fresh_live_replay_001.json'
  with output.open('x') as f:json.dump(out,f,ensure_ascii=False,indent=2,allow_nan=False)
  print(json.dumps({'path':str(output.relative_to(ROOT)),'sha256':sha(output),'status':out['status'],'cases':rows},ensure_ascii=False))
if __name__=='__main__':main()
