"""Bounded data-free capability check. No benchmark data, fits, retry or raw envelopes."""
import argparse,asyncio,datetime,hashlib,json,pathlib,sys,time
ROOT=pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'versions/v36_component_quality/src'))
from frankenml_providers import transport_headers,response_parts
from frankenml_llm import _extract_json
SYSTEM='You are testing a JSON protocol. Return exactly one JSON object, no prose. Preserve exact numeric fact values. Select the requested action, copy the fact from the context, and omit duplicate keys.'
CASES=[{'id':'child','context':{'observed_facts':[{'fact_id':'trialA:score','value':0.625126540123703}], 'parent_id':'trialA','requested_override':{'features':{'missing_count':True}}},'instruction':'Return candidates array with one child: parent_id, overrides, hypothesis (one sentence), evidence_claims from observed_facts.'}, {'id':'tool','context':{'observed_facts':[{'fact_id':'trialA:score','value':30.884240294866785},{'fact_id':'trialB:score','value':30.913594512955807}], 'members':['trialA','trialB']},'instruction':'Return research_actions with one propose_blend action, member_ids from members, weights [0.5,0.5], reason (one sentence) and evidence_claims copying both facts.'}]
PROFILES={'baseline':{},'json_mode':{'response_format':{'type':'json_object'}},'fast_json':{'response_format':{'type':'json_object'},'thinking':{'type':'disabled'}}}
async def one(env,profile,case):
 from openai import AsyncOpenAI
 body={'model':env['OPENAI_MODEL'],'messages':[{'role':'system','content':SYSTEM},{'role':'user','content':json.dumps(case,separators=(',',':'))}],'max_completion_tokens':8192,**PROFILES[profile]}
 kw=dict(body)
 if 'thinking' in kw:kw['extra_body']={'thinking':kw.pop('thinking')}
 start=time.monotonic();r={'profile':profile,'case':case['id'],'body_sha256':hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest(),'wire_options':PROFILES[profile],'sdk_retries':0,'deadline_seconds':60,'benchmark_rows_sent':False,'source_sha256':hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()}
 try:
  headers=transport_headers(env['OPENAI_BASE_URL'],'v37-capability-'+profile,env.get('FRANKEN_LLM_PROVIDER_HEADERS','none'))
  async def go():
   async with AsyncOpenAI(api_key=env['OPENAI_API_KEY'],base_url=env['OPENAI_BASE_URL'],max_retries=0,timeout=60,default_headers=headers) as client:return await client.chat.completions.create(**kw)
  res=await asyncio.wait_for(go(),timeout=60);parts=response_parts(res.model_dump(exclude_none=True),'chat_completions');obj=_extract_json(parts['text']);facts=case['context']['observed_facts'];key='candidates' if case['id']=='child' else 'research_actions';xs=obj.get(key,[]) if isinstance(obj,dict) else []
  valid=len(xs)==1 and xs[0].get('evidence_claims')==facts
  if case['id']=='child':valid=valid and xs[0].get('parent_id')=='trialA' and xs[0].get('overrides')==case['context']['requested_override']
  else:valid=valid and xs[0].get('tool')=='propose_blend' and xs[0].get('member_ids')==['trialA','trialB'] and xs[0].get('weights')==[.5,.5]
  r.update(passed=valid,response_model=parts['response_model'],stop_reason=parts['stop_reason'],input_tokens=parts['input_tokens'],output_tokens=parts['output_tokens'],reasoning_tokens=parts['reasoning_tokens'],nontext_blocks_omitted=parts['nontext_blocks_omitted'],visible_response=parts['text'])
 except Exception as e:
  r.update(passed=False,error_type=type(e).__name__,http_status=getattr(e,'status_code',None))
 r.update(wall_seconds=time.monotonic()-start,finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());return r
async def main(args):
 out=pathlib.Path(args.output);out.mkdir(parents=True,exist_ok=False);env=json.loads(pathlib.Path(args.credentials).read_text());records=[]
 (out/'started.json').write_text(json.dumps({'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'profiles':args.profiles,'cases':len(CASES),'one_request_per_cell':True,'no_retry':True,'no_model_fits':True},indent=2))
 for profile in args.profiles:
  for case in CASES:
   r=await one(env,profile,case);records.append(r);(out/(profile+'_'+case['id']+'.json')).write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:v for k,v in r.items() if k!='visible_response'}),flush=True)
 (out/'completed.json').write_text(json.dumps({'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'records':records,'all_passed':all(x['passed'] for x in records)},indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--credentials',required=True);p.add_argument('--output',required=True);p.add_argument('--profiles',nargs='+',choices=PROFILES,default=['json_mode','fast_json','baseline']);asyncio.run(main(p.parse_args()))
