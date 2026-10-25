"""One live call per fixed paired case/policy; full production admission, no fit/retry."""
import argparse,asyncio,copy,datetime,hashlib,json,os,pathlib,statistics,sys,time
from unittest.mock import patch
ROOT=pathlib.Path(__file__).resolve().parents[3]
SRC=ROOT/'versions/v41_semantic_admission/src'
sys.path.insert(0,str(SRC))
from frankenml_llm import Planner,_extract_json,validate_planner_envelope
from frankenml_providers import request_parts,sdk_request_arguments,response_parts,transport_headers,canonical_wire_sha256
WORK=ROOT/'experiments/v40_three_hour_20261024/comparison_three_hour/runs/s20261028/v40'
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def cases():
 result=[]
 for task,call in [('original_regression',7),('original_regression',31),('original_classification_shift',13),('original_regression',21)]:
  logs=list((WORK/task/'task/frankenml_runs').glob('*/llm_events.jsonl'));assert len(logs)==1
  rows=[json.loads(x) for x in logs[0].read_text().splitlines()]
  rec=next(x for x in rows if x.get('event')=='request_context' and x.get('call')==call)
  payload=copy.deepcopy(rec['payload'])
  original_parent_ids=copy.deepcopy(payload.get('parent_ids',[]))
  evidence={r['trial_id']:r for r in payload.get('evidence',[]) if r.get('trial_id')}
  payload['parent_ids']=[i for i in original_parent_ids if (evidence.get(i,{}).get('candidate') or {}).get('family')!='llm_ensemble']
  original=copy.deepcopy(rec['payload']); original['parent_ids']=payload['parent_ids']; assert payload==original
  result.append({'id':task+'_call'+str(call),'payload':payload,'source':{'path':str(logs[0]),'sha256':sha(logs[0]),'call':call,'projection':'editable_parent_ids_ordinary_models_only','original_parent_ids':original_parent_ids,'delivered_parent_ids':payload['parent_ids'],'all_other_payload_fields_unchanged':True},'directed':False})
 # These two deliberately directed cases measure protocol acceptance only.
 recipe={'family':'lightgbm','params':{'n_estimators':100,'num_leaves':15},'features':{},'target_transform':'none','class_weight_power':0.}
 history=[{'trial_id':'synthetic_a','status':'ok','score':.61,'utility':.61,'origin':'builtin','candidate':recipe,'recipe_complete':True}, {'trial_id':'synthetic_b','status':'ok','score':.62,'utility':.62,'origin':'builtin','candidate':{**recipe,'params':{'n_estimators':150,'num_leaves':23}},'recipe_complete':True}]
 task={'task_type':'classification','metric':'f1_macro','research_contract':'verified_evidence_v1'}
 with patch.dict(os.environ,{'FRANKEN_LLM_WIRE_POLICY':'baseline','FRANKEN_LLM_TOOLKIT':'1'}):
  planner=Planner(task,pathlib.Path('/tmp/v41-payload-only'),time.monotonic()+10800,enabled=False,loop='adaptive')
  payload=planner._compact_payload({'n_rows':500,'n_features':4,'columns':['value'],'dtypes':{'value':'float'}},history,history,9000,{'max_new_candidates':1})
 for label,request in [('child','Protocol exercise: propose exactly one child of synthetic_b with overrides.features.missing_count=true. Copy one actual observed fact as evidence. No research tool.'),('tool','Protocol exercise: request exactly one inspect_ensemble research action, member_ids ["synthetic_a","synthetic_b"], weights [0.5,0.5], reason and at least one actual observed fact as evidence. No candidates.')]:
  p=copy.deepcopy(payload);p['request']=request
  result.append({'id':'synthetic_'+label,'payload':p,'source':None,'directed':True})
 return result
async def one(env,out,case,policy):
 from openai import AsyncOpenAI
 cell=out/(case['id']+'__'+policy);cell.mkdir()
 payload=copy.deepcopy(case['payload']);rows=payload.get('evidence',[]);parents=[r for r in rows if r.get('trial_id') in payload.get('parent_ids',[])]
 with patch.dict(os.environ,{'OPENAI_MODEL':env['OPENAI_MODEL'],'OPENAI_BASE_URL':env['OPENAI_BASE_URL'],'FRANKEN_LLM_WIRE_POLICY':policy,'FRANKEN_LLM_TOOLKIT':'1','FRANKEN_LLM_THINKING':'default','FRANKEN_BUDGET_MODE':'time'}):
  planner=Planner(payload['task'],cell,time.monotonic()+10800,enabled=False,loop='adaptive')
 system=planner._system('planner');content=json.dumps(payload,ensure_ascii=False,separators=(',',':'))
 body,_=request_parts('chat_completions',env['OPENAI_MODEL'],'',planner.session_id,system,content,8192,'default',output_limit_parameter='max_completion_tokens',base_url=env['OPENAI_BASE_URL'],wire_policy=policy)
 dump(cell/'payload.json',payload)
 r={'case':case['id'],'policy':policy,'source':case['source'],'directed_protocol_case':case['directed'],'native_body_sha256':canonical_wire_sha256(body),'payload_sha256':sha(cell/'payload.json'),'thinking_disabled':policy=='fast_json','deadline_seconds':120,'sdk_retries':0,'no_model_fits':True,'outer_labels_read':False,'payload_chars':len(content)}
 start=time.monotonic()
 try:
  headers=transport_headers(env['OPENAI_BASE_URL'],planner.session_id,env.get('FRANKEN_LLM_PROVIDER_HEADERS','none'))
  async def go():
   async with AsyncOpenAI(api_key=env['OPENAI_API_KEY'],base_url=env['OPENAI_BASE_URL'],max_retries=0,timeout=120,default_headers=headers) as client:
    return await client.chat.completions.create(**sdk_request_arguments(body))
  response=await asyncio.wait_for(go(),timeout=120);parts=response_parts(response.model_dump(exclude_none=True),'chat_completions');r.update({k:parts[k] for k in ['stop_reason','input_tokens','output_tokens','reasoning_tokens','response_model']});r['visible_response']=parts['text']
  if parts['stop_reason']=='length':raise ValueError('truncated_response')
  obj=_extract_json(parts['text']);validate_planner_envelope(obj)
  planner._last_successful_request={'request_body_sha256':r['native_body_sha256'],'response_sha256':hashlib.sha256(parts['text'].encode()).hexdigest(),'call':1,'purpose':'planner','provider_mode':'live'}
  with patch.object(planner,'_compact_payload',return_value=copy.deepcopy(payload)):
   gen=planner._propose_steps(payload.get('profile',{}),rows,parents,9000,{'max_new_candidates':payload.get('budget',{}).get('max_new_candidates',1)})
   next(gen)
   try:
    extra=gen.send(obj);gen.close();r['additional_role_requested']=extra.purpose;r['accepted']=[]
   except StopIteration as done:r['accepted']=done.value or []
  r['actions']=planner.pending_research_actions;r['rejections']=planner._recent_proposal_rejections
  r['passed']=bool(r['accepted'] or r['actions']) and not r['rejections'] and not r.get('additional_role_requested')
 except Exception as e:
  r.update(passed=False,error_type=type(e).__name__,http_status=getattr(e,'status_code',None))
  if isinstance(e,ValueError):r['validation_error']=str(e)[:300]
 r.update(wall_seconds=time.monotonic()-start,completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());dump(cell/'receipt.json',r)
 print(json.dumps({k:r.get(k) for k in ['case','policy','passed','wall_seconds','reasoning_tokens','error_type','validation_error']},ensure_ascii=False),flush=True)
 return r
async def main(args):
 out=pathlib.Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
 env=json.loads(pathlib.Path(args.credentials).read_text());assert env['OPENAI_MODEL']=='mimo-v2.6-flash'
 cs=cases();dump(out/'started.json',{'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'helper_sha256':sha(__file__),'sources':{p.name:sha(p) for p in SRC.glob('*.py')},'cells':12,'max_request_seconds':1440,'automatic_retry':False,'selection_rule':'fast_json requires all6 full-admission PASS, lower median latency and no truncation; no claim of quality or timeout-rate significance','no_fit':True})
 results=[]
 for i,c in enumerate(cs):
  for policy in (['fast_json','json_mode'] if i%2 else ['json_mode','fast_json']):results.append(await one(env,out,c,policy))
 summary={p:{'passed':sum(r['passed'] for r in results if r['policy']==p),'count':6,'median_wall_seconds':statistics.median(r['wall_seconds'] for r in results if r['policy']==p),'sum_wall_seconds':sum(r['wall_seconds'] for r in results if r['policy']==p)} for p in ['json_mode','fast_json']}
 choice='fast_json' if summary['fast_json']['passed']==6 and summary['fast_json']['median_wall_seconds']<summary['json_mode']['median_wall_seconds'] else 'unresolved'
 dump(out/'completed.json',{'status':'completed','summary':summary,'recommended_policy':choice,'records':[{'path':str(out/(r['case']+'__'+r['policy'])/'receipt.json'),'sha256':sha(out/(r['case']+'__'+r['policy'])/'receipt.json')} for r in results],'quality_claim':False,'limitations':['Small sequential paired sample, no causal latency or future timeout-rate guarantee','Four cases reuse internal exposed development metadata, two directed synthetic protocol cases; no model training or heldout evaluation']})
 print(json.dumps({'summary':summary,'recommended_policy':choice}),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--credentials',required=True);p.add_argument('--output',required=True);asyncio.run(main(p.parse_args()))
