import ast,copy,importlib.util,json,os,sys,tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[3];SRC=Path(__file__).resolve().parents[1]/'src';sys.path.insert(0,str(SRC))
from frankenml_llm import Planner,_measured_recipe_catalogue,ContextPackingError
from frankenml_research import make_observed_facts
spec=importlib.util.spec_from_file_location('casesource',ROOT/'versions/v41_rev6_complete_context/scripts/probe_actual_contract.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
class MeasuredMemory(unittest.TestCase):
 def setUp(self):
  self.env=patch.dict(os.environ,{'FRANKEN_LLM_WIRE_POLICY':'baseline','FRANKEN_LLM_TOOLKIT':'1'},clear=True);self.env.start();self.addCleanup(self.env.stop);self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
 def test_actual_omitted_measured_trial_now_exact_in_production_payload(self):
  c=next(c for c in h.cases() if c['id']=='v40_reg_ensemble');history_before=copy.deepcopy(c['history']);p=Planner(c['task'],Path(self.tmp.name),time.monotonic()+10800,enabled=False,loop='adaptive',budget_mode='time')
  out=p._compact_payload(c['profile'],c['history'],c['parents'],c['allowance'],c['context']);memory=out['measured_recipe_catalogue'];row=next(r for r in memory['entries'] if r['trial_id']=='t047_cf16c643');original=next(r for r in c['history'] if r['trial_id']==row['trial_id'])
  self.assertEqual(row['effective_config'],original['effective_config']);self.assertEqual(row['semantic_fingerprint'],'acf1f188346b0686');self.assertEqual(c['history'],history_before);self.assertEqual(out['observed_facts'],make_observed_facts(out));self.assertTrue(memory['all_completed_identities_available']);self.assertEqual(memory['completed_records'],len(memory['entries']))
  wire=json.dumps(out,ensure_ascii=False,separators=(',',':'));print('actual_catalogue',len(memory['entries']),'wire_chars',len(wire))
  with patch.dict(os.environ,{'FRANKEN_LLM_CONTEXT_CHARS':'1000'}):
   with self.assertRaises(ContextPackingError):p._bound_context_payload(out,'planner')
 def test_exact_nested_configs_and_repeat_identities(self):
  row={'status':'ok','purpose':'primary_search','trial_id':'a','score':1.,'training_completed':True,'effective_config':{'family':'x','features':{'keys':[['a','b']], 'value':None}},'semantic_fingerprint':'same'};other=copy.deepcopy(row);other['trial_id']='b';before=copy.deepcopy([row,other]);out=_measured_recipe_catalogue([row,other]);self.assertEqual([r['trial_id'] for r in out['entries']],['a','b']);self.assertEqual(out['entries'][0]['effective_config'],row['effective_config']);self.assertEqual([row,other],before)
 def test_non_completed_or_nonfinite_never_claimed_measured(self):
  base={'status':'ok','purpose':'primary_search','trial_id':'t','score':1.,'training_completed':True,'effective_config':{'family':'x'},'semantic_fingerprint':'x'}
  for key,val in [('score',float('inf')),('score',True),('training_completed',False),('effective_config',None),('semantic_fingerprint',None),('metadata',{'fit_capacity_complete':False}),('metadata',{'cooperative_deadline_reached':True}),('metadata',{'members':[{'fit_capacity_complete':False}]})]:
   row={**base,key:val};out=_measured_recipe_catalogue([row]);self.assertEqual(out['entries'],[]);self.assertEqual(out['unavailable_trial_ids'],['t']);self.assertFalse(out['all_completed_identities_available'])
  for change in ({'status':'error'},{'purpose':'secondary_validation'},{'purpose':'full_refit'}):self.assertEqual(_measured_recipe_catalogue([{**base,**change}])['entries'],[])
 def test_large_catalogue_omission_hash_not_empty_history(self):
  c=next(c for c in h.cases() if c['id']=='rev1_first');p=Planner(c['task'],Path(self.tmp.name),time.monotonic()+10800,enabled=False,loop='adaptive');payload=json.loads((ROOT/'versions/v41_rev6_complete_context/validation/live_contract_001/rev1_first/payload.json').read_text());big={'entries':[{'trial_id':'long','effective_config':{'x':'z'*200000}}],'completed_records':1,'all_completed_identities_available':True,'unavailable_trial_ids':[]};payload['measured_recipe_catalogue']=big
  out=p._bound_context_payload(payload,'planner');self.assertNotIn('measured_recipe_catalogue',out);marker=out['context_omissions']['measured_recipe_catalogue'];self.assertFalse(marker['executable']);self.assertEqual(marker['reason'],'whole_item_exceeds_context_budget');self.assertIn('source_sha256',marker);self.assertEqual(marker['entry_count'],1);self.assertEqual(marker['unavailable_identity_count'],0);self.assertIn('Missing/omitted catalogue does not mean no prior experiments',out['response_constraints']['already_measured_role'])
if __name__=='__main__':unittest.main()
