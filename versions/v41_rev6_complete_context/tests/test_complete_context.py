import ast,copy,json,os,sys,tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[3];SRC=Path(__file__).resolve().parents[1]/'src';sys.path.insert(0,str(SRC))
from frankenml_llm import Planner,ContextPackingError
from frankenml_research import make_observed_facts,validate_evidence_claims
from frankenml_context_budget import ContextBudget
P=ROOT/'versions/v41_rev5_typed_contract/validation/live_contract_001/rev1_repair'
class CompleteContext(unittest.TestCase):
 def setUp(self):
  self.e=patch.dict(os.environ,{'FRANKEN_LLM_WIRE_POLICY':'baseline'},clear=True);self.e.start();self.addCleanup(self.e.stop);self.t=tempfile.TemporaryDirectory();self.addCleanup(self.t.cleanup)
 def planner(self,p):return Planner(p['task'],Path(self.t.name),time.monotonic()+10800,enabled=False,loop='adaptive')
 def test_actual_visible_metrics_cannot_have_pruned_facts(self):
  p=json.loads((P/'payload.json').read_text());before=copy.deepcopy(p);r=json.loads((P/'receipt.json').read_text());self.assertFalse(r['passed']);self.assertNotEqual(p['observed_facts'],make_observed_facts(p))
  planner=self.planner(p);out=planner._bound_context_payload(p,'planner');self.assertEqual(out['observed_facts'],make_observed_facts(out));self.assertEqual(p,before)
  d={x['fact_id']:x['value'] for x in out['observed_facts']};self.assertEqual(d['t006_8c73230e:score'],33.862973292156845);self.assertEqual(d['t006_8c73230e:temporal_history.key.0.cold.rmse'],52.68771665915412)
  claims=json.loads(r['visible_response'])['candidates'][0]['evidence_claims'];self.assertTrue(validate_evidence_claims({'evidence_claims':claims},out['observed_facts'],require=True)['passed'])
  self.assertTrue(ContextBudget.from_env().assess(planner._system('planner'),json.dumps(out,ensure_ascii=False,separators=(',',':')),packing=True)['fits'])
  for k in ('evidence','budget','experiment_ledger','parent_comparisons'):self.assertEqual(p[k],out[k])
 def test_repeat_complete_and_hard_ceiling(self):
  p=json.loads((P/'payload.json').read_text());planner=self.planner(p);a=planner._bound_context_payload(p,'planner');b=planner._bound_context_payload(a,'planner');self.assertEqual(a['observed_facts'],b['observed_facts'])
  with patch.dict(os.environ,{'FRANKEN_LLM_CONTEXT_CHARS':'1000'}):
   with self.assertRaises(ContextPackingError):planner._bound_context_payload(p,'planner')
 def test_only_packing_function_changes(self):
  def nodes(p):
   t=ast.parse(p.read_text());c=next(x for x in t.body if isinstance(x,ast.ClassDef) and x.name=='Planner');return {x.name:ast.dump(x,include_attributes=False) for x in c.body if isinstance(x,(ast.FunctionDef,ast.AsyncFunctionDef))}
  old=ROOT/'versions/v41_rev5_typed_contract/src';a,b=nodes(old/'frankenml_llm.py'),nodes(SRC/'frankenml_llm.py');self.assertEqual({k for k in a if a[k]!=b[k]},{'_bound_context_payload'})
  self.assertEqual([p.name for p in SRC.glob('*.py') if p.read_bytes()!=(old/p.name).read_bytes()],['frankenml_llm.py'])
if __name__=='__main__':unittest.main()
