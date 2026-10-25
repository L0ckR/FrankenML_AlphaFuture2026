"""Distinguish test pretty-JSON sizes from exact production wire admission."""
import copy,hashlib,importlib.util,importlib.abc,importlib.machinery,json,os,sys,tempfile,time
from pathlib import Path
from unittest.mock import patch,AsyncMock
src=Path(os.environ['V40_SOURCE_DIR']);sys.path.insert(0,str(src))
class SourceOnly(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname.startswith('frankenml_'):
   return importlib.machinery.PathFinder.find_spec(fullname,[str(src)])
sys.meta_path.insert(0,SourceOnly())
from frankenml_llm import Planner
from frankenml_context_budget import ContextBudget
spec=importlib.util.spec_from_file_location('oldfixtures',Path('tests/test_context_v18.py'));mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
rows_out=[]
for columns,label_length in ((10,120),(100,240)):
 with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'FRANKEN_LLM_CONTEXT_CHARS':'18000'},clear=True):
  rows=[mod.trial(i,columns) for i in range(6)];rows[-1].update(score=.4,utility=.4)
  for row in rows:
   for c in row['diagnostics']['per_class']:c['class_label']='L'*label_length
  captured=[]
  def reply(purpose,payload,**kw):
   captured.append(copy.deepcopy(payload));req=payload['review_requirements'];ids=req['reviewed_trial_ids']+req['reviewed_research_ids'];facts={f['fact_id']:f for f in payload['observed_facts']}
   return {'summary':'Synthetic comparison only.','reviewed_trial_ids':req['reviewed_trial_ids'],'reviewed_research_ids':req['reviewed_research_ids'],'evidence_claims':[facts[i+':score'] for i in ids]}
  planner=Planner({'task_type':'classification','metric':'macro_f1'},Path(d),time.monotonic()+600,enabled=False,loop='adaptive')
  with patch.object(planner,'_chat',side_effect=reply):
   planner.review({'columns':[f'wide_{i}' for i in range(150)]},rows,[rows[0],rows[-1]],300.,[mod.inspected(rows[2],0),mod.inspected(rows[-1],1)])
  payload=captured[0];content=json.dumps(payload,ensure_ascii=False,default=str,separators=(',',':'));budget=ContextBudget.from_env().assess(planner._system('review'),content)
  assert len(content)<=18000 and budget['fits']
  rows_out.append({'columns':columns,'label_length':label_length,'pretty_json_characters':len(json.dumps(payload,ensure_ascii=False,default=str)),'production_wire_characters':len(content),'explicit_cap':18000,'total_reserved_tokens':budget['total_budgeted_tokens'],'window_tokens':budget['window_tokens'],'wire_fits':True})
with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'FRANKEN_LLM_CONTEXT_CHARS':'8000','OPENAI_API_KEY':'synthetic-placeholder','OPENAI_BASE_URL':'https://unit.invalid/v1','OPENAI_MODEL':'unit-model'},clear=True):
 planner=Planner({'task_type':'regression','metric':'rmse'},Path(d),time.monotonic()+600,enabled=True,loop='adaptive')
 with patch.object(planner,'_sdk_chat',new=AsyncMock(side_effect=AssertionError('no transport allowed'))) as transport:
  answer=planner._chat('planner',{'request':'x'*9000},remaining_seconds=300.)
 assert answer is None and transport.call_count==0 and planner.calls==0 and planner._last_call_stop_reason=='context_window'
 oversized={'wire_characters_at_least':9000,'explicit_cap':8000,'stop_reason':planner._last_call_stop_reason,'sdk_dispatches':transport.call_count,'api_calls':planner.calls,'rejected_before_provider':True}
result={'schema':'v40_historical_wire_cap_supplement_v1','status':'PASS','candidate_sha256':'eb03cc55d8a6ed32e9597b88263b2b31e3eb45e667a8a97d4afd55bc2df981c3','normal_review_cases':rows_out,'oversized_guard':oversized,'api_calls':0,'model_fits':0,'external_data_read':False}
print(json.dumps(result,indent=2))
