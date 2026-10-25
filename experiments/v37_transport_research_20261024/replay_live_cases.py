"""One call per frozen failing context/profile; no fits, retries or outer labels."""
import argparse,asyncio,copy,datetime,hashlib,json,os,pathlib,sys,tempfile,time
ROOT=pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'versions/v36_component_quality/src'))
import frankenml_llm as llm
from frankenml_providers import transport_headers,response_parts
from frankenml_research import validate_evidence_claims
PROFILES={'baseline':{},'json_mode':{'response_format':{'type':'json_object'}},'fast_json':{'response_format':{'type':'json_object'},'thinking':{'type':'disabled'}}}
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def validate(obj,payload):
 llm.validate_planner_envelope(obj);items=obj.get('candidates',obj.get('research_actions',[]));facts=payload.get('observed_facts',[])
 claims=[validate_evidence_claims(x,facts) for x in items];errors=[]
 if not items:errors.append('empty_proposal')
 for i,a in enumerate(claims):
  if not a['passed']:errors.append('citation_rejected_'+str(i))
 if 'candidates' in obj:
  parents={x['trial_id']:x.get('candidate',{}) for x in payload.get('evidence',[]) if 'trial_id' in x}
  for i,x in enumerate(items):
   if x.get('parent_id') is not None:
    if x['parent_id'] not in parents:errors.append('unknown_parent_'+str(i))
    if not isinstance(x.get('overrides'),dict):errors.append('missing_overrides_'+str(i))
    if any(k in x for k in ['family','params','features','class_weight_power','target_transform']):errors.append('child_has_standalone_fields_'+str(i))
   elif not all(k in x for k in ['family','params','features','class_weight_power','target_transform']):errors.append('incomplete_standalone_'+str(i))
 else:
  for i,x in enumerate(items):
   if not isinstance(x.get('tool'),str):errors.append('missing_tool_'+str(i))
 return {'nonempty':bool(items),'syntax_and_envelope_valid':True,'all_claims_valid':all(x['passed'] for x in claims),'basic_recipe_contract_valid':not errors,'errors':errors,'item_count':len(items),'full_engine_admission_checked':False,'proposed_tools':[x.get('tool') for x in items if 'tool' in x]}
async def one(env,casepath,profile):
 from openai import AsyncOpenAI
 c=json.loads(casepath.read_text());payload=copy.deepcopy(c['request_context']['payload']);task={'task_type':'regression' if c['task']=='original_regression' else 'classification','metric':'rmse' if c['task']=='original_regression' else 'macro_f1','research_contract':'verified_evidence_v1'}
 with tempfile.TemporaryDirectory() as temp:
  planner=llm.Planner(task,pathlib.Path(temp),time.monotonic()+600,loop='adaptive',features_enabled=True);system=planner._system('planner')
 body={'model':env['OPENAI_MODEL'],'messages':[{'role':'system','content':system},{'role':'user','content':json.dumps(payload,ensure_ascii=False,separators=(',',':'))}],'max_completion_tokens':8192,**PROFILES[profile]};kwargs=dict(body)
 if 'thinking' in kwargs:kwargs['extra_body']={'thinking':kwargs.pop('thinking')}
 start=time.monotonic();r={'case':casepath.stem,'case_sha256':sha(casepath),'profile':profile,'body_sha256':hashlib.sha256(json.dumps(body,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),'source_context_reused_exactly':True,'outer_data_read':False,'no_training':True,'original_error':c['response_metadata']['error'],'request_options':PROFILES[profile],'deadline_seconds':120,'sdk_retries':0,'source_sha256':sha(__file__)}
 try:
  headers=transport_headers(env['OPENAI_BASE_URL'],'v37-real-case-'+profile,env.get('FRANKEN_LLM_PROVIDER_HEADERS','none'))
  async def go():
   async with AsyncOpenAI(api_key=env['OPENAI_API_KEY'],base_url=env['OPENAI_BASE_URL'],max_retries=0,timeout=120,default_headers=headers) as client:return await client.chat.completions.create(**kwargs)
  response=await asyncio.wait_for(go(),timeout=120);parts=response_parts(response.model_dump(exclude_none=True),'chat_completions')
  r.update(response_model=parts['response_model'],response_id=parts['response_id'],stop_reason=parts['stop_reason'],reasoning_tokens=parts['reasoning_tokens'],input_tokens=parts['input_tokens'],output_tokens=parts['output_tokens'],visible_response=parts['text'])
  if parts['stop_reason']=='length':raise ValueError('truncated_response')
  obj=llm._extract_json(parts['text']);r['validation']=validate(obj,payload);r['passed']=r['validation']['basic_recipe_contract_valid']
 except Exception as e:
  r.update(passed=False,error_type=type(e).__name__,http_status=getattr(e,'status_code',None))
  if isinstance(e,ValueError):r['validation_error']=str(e)[:400]
 r.update(wall_seconds=time.monotonic()-start,completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());return r
async def main(args):
 out=pathlib.Path(args.output);out.mkdir(parents=True,exist_ok=False);env=json.loads(pathlib.Path(args.credentials).read_text());records=[]
 cells=[('original_classification_shift_call5','json_mode'),('original_classification_shift_call5','fast_json'),('original_regression_call11','fast_json'),('original_regression_call11','json_mode'),('original_classification_shift_call5','baseline'),('original_regression_call11','baseline'),('original_regression_call2','fast_json'),('original_regression_call8','fast_json'),('original_regression_call10','fast_json')]
 (out/'started.json').write_text(json.dumps({'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'cells':cells,'max_total_request_seconds':1080,'one_request_each':True,'no_retry':True,'scope':'original failed context replay; distinct from the frozen original attempts'},indent=2)+'\n')
 for case,profile in cells:
  r=await one(env,pathlib.Path(__file__).parent/'cases'/(case+'.json'),profile);records.append(r);(out/(case+'__'+profile+'.json')).write_text(json.dumps(r,indent=2,ensure_ascii=False)+'\n');print(json.dumps({k:v for k,v in r.items() if k not in ['visible_response','body_sha256']},ensure_ascii=False),flush=True)
 (out/'completed.json').write_text(json.dumps({'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'records':records,'no_model_quality_claim':True,'controlled_causal_latency_claim':False},indent=2,ensure_ascii=False)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--credentials',required=True);p.add_argument('--output',required=True);asyncio.run(main(p.parse_args()))
