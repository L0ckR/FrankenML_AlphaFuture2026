"""Read-only exact ZIP/schema diagnosis; network denied, no training or provider calls."""
from pathlib import Path
import copy,hashlib,json,os,sys,tempfile,time,zipfile,datetime
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
WORK=ROOT/'experiments/v41_rev4_three_hour_20261025/comparison_three_hour/runs/s20261028/v41/original_regression/task/frankenml_runs/20261025T003034_e290966fdf8b4744b2cc6f2adf9d15b5'
OUT=Path(__file__).resolve().parent
ARCHIVE=ROOT/'submissions/frankenml_solution_v41_rev9_openrouter_reasoning_candidate_flat.zip'
EXPECTED='1ac820824b978dd40994eba2eae8435daf642466d9e82f30d360920c83e62f16'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rec(p):return {'path':str(Path(p).resolve()),'sha256':sha(p)}
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def main():
 assert sha(ARCHIVE)==EXPECTED
 lines=(WORK/'llm_events.jsonl').read_text().splitlines();events=[json.loads(l) for l in lines]
 payload=next(e['payload'] for e in events if e['event']=='request_context' and e['call']==4)
 request=next(e for e in events if e['event']=='request' and e['call']==4)
 response=next(e for e in events if e['event']=='response' and e['call']==4)
 raw=json.loads(response['response']);assert len(raw['candidates'])==2
 history=json.loads((WORK/'trials.json').read_text());profile=json.loads((WORK/'profile.json').read_text())
 ids={x['trial_id'] for x in payload['measured_recipe_catalogue']['entries'] for x in []} if False else None
 parent=next(h for h in history if h['trial_id']=='t006_09f394ff')
 original=raw['candidates'][1];assert original['overrides']['features']['cleaning']['method']=='iqr'
 rejected=[e for e in events if e['event']=='proposal_rejection_feedback' and e.get('proposal_call')==4]
 assert len(rejected)==1 and rejected[0]['reason']=='feature_request_schema' and rejected[0]['rejection_index']==1 and rejected[0]['parent_id']==original['parent_id']
 with tempfile.TemporaryDirectory(prefix='rev9-cleaning-diagnosis-') as temporary:
  temp=Path(temporary);source=temp/'source';source.mkdir()
  with zipfile.ZipFile(ARCHIVE) as z:z.extractall(source)
  sys.path.insert(0,str(source))
  from frankenml_llm import Planner,request_evidence_summary
  from frankenml_providers import request_parts,canonical_wire_sha256
  from frankenml_research import validate_evidence_claims,make_observed_facts
  with patch('socket.socket',side_effect=AssertionError('network denied')),patch.dict(os.environ,{'FRANKEN_LLM_TOOLKIT':'1','FRANKEN_LLM_WIRE_POLICY':'baseline','FRANKEN_LLM_THINKING':'default','FRANKEN_BUDGET_MODE':'time'},clear=True):
   planner=Planner(payload['task'],temp/'planner',time.monotonic()+1000,enabled=False,loop='adaptive',budget_mode='time')
   system=planner._system('planner');content=json.dumps(payload,ensure_ascii=False,separators=(',',':'))
   body,_=request_parts('chat_completions','mimo-v2.6-flash','','',system,content,8192,'default',output_limit_parameter='max_completion_tokens',base_url='https://opencode.ai/zen/go/v1',wire_policy='fast_json')
   assert canonical_wire_sha256(body)==request['wire_body_sha256']==response['wire_body_sha256']
   assert hashlib.sha256(content.encode()).hexdigest()==request['payload_sha256']
   assert len(system)+len(content)==request['prompt_characters']
   explicit='A cleaning change goes at candidates[i].overrides.cleaning, never candidates[i].overrides.features.cleaning.'
   assert explicit in system
   assert payload['response_constraints']['recipe_control_locations']['cleaning']['child']=='candidates[i].overrides.cleaning'
   assert payload['observed_facts']==make_observed_facts(payload)
   assert validate_evidence_claims(original,payload['observed_facts'],require=True)['passed']
   def replay(value,name):
    p=Planner(payload['task'],temp/name,time.monotonic()+1000,enabled=False,loop='adaptive',budget_mode='time')
    p._last_successful_request={'call':4,'request_sha256':request['request_sha256'],'observed_facts_sha256':request_evidence_summary(payload)['observed_facts_sha256']}
    with patch.object(p,'_compact_payload',return_value=copy.deepcopy(payload)):
     g=p._propose_steps(profile,history,[parent],1000,{'max_new_candidates':2});next(g)
     try:extra=g.send(copy.deepcopy(value));raise AssertionError('Unexpected additional role '+extra.purpose)
     except StopIteration as done:accepted=done.value or []
    return accepted,p._recent_proposal_rejections
   accepted,bad=replay(raw,'actual')
   assert len(accepted)==1 and len(bad)==1 and bad[0]['reason']=='feature_request_schema' and bad[0]['error']=='Unsupported features controls: cleaning'
   corrected=copy.deepcopy(raw);c=corrected['candidates'][1]['overrides'];c['cleaning']=c['features'].pop('cleaning');del c['features']
   valid,errors=replay(corrected,'counterfactual_location_only')
   assert len(valid)==2 and not errors
   result={'schema':'v41_rev9_cleaning_location_diagnosis_v1','status':'CONFIRMED_SCHEMA_NONCOMPLIANCE','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'candidate_sha256':EXPECTED,'call':4,'task':'original_regression','wire_hash_verified_with_exact_zip_system_and_payload':True,'wire_body_sha256':request['wire_body_sha256'],'request_sha256':request['request_sha256'],'response_stop_reason':response['stop_reason'],'response_transport_status':response['status'],'response_elapsed_seconds':response['elapsed_seconds'],'reasoning_tokens':response.get('reasoning_tokens'),'prompt_characters':request['prompt_characters'],'payload_characters':request['input_characters'],'raw_candidates':2,'actually_parser_accepted':1,'actually_schema_rejected':1,'rejected_candidate_index':1,'parent_id':original['parent_id'],'wrong_path':'candidates[1].overrides.features.cleaning','required_path':'candidates[1].overrides.cleaning','error':'Unsupported features controls: cleaning','raw_rejected_proposal_sha256':digest(original),'feedback_resolved_proposal_sha256':rejected[0]['proposal_sha256'],'rejected_proposal':original,'actual_cleaning_contract_delivered':payload['response_constraints']['recipe_control_locations']['cleaning'],'exact_system_instruction':explicit,'schema_location_not_omitted_or_corrupted':True,'prompt_contradiction_demonstrated':False,'numeric_claims_exact_and_valid':True,'old_schema_guard_correct':True,'invalid_candidate_worker_dispatched':False,'offline_exact_production_replay':{'accepted':len(accepted),'rejections':len(bad),'reason':bad[0]['reason'],'raw_response_preserved':True},'counterfactual_diagnostic_only':{'transformation':'Move the unchanged cleaning object from overrides.features.cleaning to overrides.cleaning and remove the now-empty features override. No production normalization or source was changed.','accepted':len(valid),'rejections':len(errors),'cleaning_values_unchanged':all(valid[1]['cleaning'][k]==v for k,v in original['overrides']['features']['cleaning'].items()),'no_fit_or_quality_claim':True},'causal_limitations':['The response ignored an explicitly delivered correct location. A context omission or executor bug is not demonstrated.','Large prompt size and disabled thinking are observed, but neither is identified as the cause by this single response.','The existing prelaunch live contract was one different context and did not establish universal schema reliability.'], 'minimal_next_revision_recommendation':['Retain strict semantic/provenance/quality guards and the preserved fail-stop evidence. Any new accepted syntax must be explicitly specified and independently audited, not silently repaired or granted a retrospective FAIL waiver.','A narrow documented raw-wire normalization may move the unchanged nested features.cleaning object to the recipe-level cleaning path before inheritance. Reject all explicitly duplicated paths, including equal duplicates; keep inherited parent cleaning governed by original merge/deletion rules. Bind raw bytes/hash/index, exact projection and source to the normalization receipt, and require an independent auditor projection. Unknown fields/values still reject. This is an explicit syntax extension, not proof the old model followed its contract.','A native schema-constrained route would need verified endpoint support; current MiMo json_object guarantees JSON syntax only. Any next candidate needs a fresh bounded exact-context acceptance check before a new authorized wave, without claiming future schema reliability.'],'new_api_calls':0,'model_fits':0,'external_data_read':False,'frozen_source_or_receipts_modified':False,'evidence_files':[rec(ARCHIVE),rec(WORK/'llm_events.jsonl'),rec(WORK/'trials.json'),rec(WORK/'profile.json'),rec(ROOT/'experiments/v41_rev4_three_hour_20261025/live_tracing/fail_stop_intent.json'),rec(__file__)]}
   output=OUT/'rootcause_001.json'
   with output.open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
   print(json.dumps({'status':result['status'],**rec(output),'accepted':len(accepted),'rejected':len(bad),'counterfactual_accepted':len(valid)}))
if __name__=='__main__':main()
