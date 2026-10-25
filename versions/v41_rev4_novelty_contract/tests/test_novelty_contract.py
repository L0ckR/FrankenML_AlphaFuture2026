"""Read-only pending identity projection, actual duplicate and unchanged gates."""
import ast,copy,hashlib,json,os
from pathlib import Path
import sys,tempfile,time,unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[3];SRC=Path(os.environ.get('V41_REV4_SOURCE_DIR',Path(__file__).resolve().parents[1]/'src'));sys.path.insert(0,str(SRC))
from frankenml_llm import Planner,_planner_response_constraints,ContextPackingError
from frankenml_context_budget import ContextBudget
LIVE=ROOT/'versions/v41_rev3_evidence_contract/validation/live_contract_001'
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
class NoveltyContracts(unittest.TestCase):
 def setUp(self):
  self.env=patch.dict(os.environ,{'FRANKEN_LLM_WIRE_POLICY':'baseline'},clear=True);self.env.start();self.addCleanup(self.env.stop)
  self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
 def planner(self,payload):return Planner(payload['task'],Path(self.temp.name),time.monotonic()+10800,enabled=False,loop='adaptive')
 def payload(self,name):return json.loads((LIVE/name/'payload.json').read_text())
 def test_both_actual_bootstrap_catalogues_and_measurements_unchanged(self):
  for name in ('rev1_first','v41_class_first'):
   with self.subTest(name=name):
    original=self.payload(name);before=copy.deepcopy(original);p=self.planner(original);out=p._bound_context_payload(original,'planner')
    for key in ('budget','evidence','observed_facts'):self.assertEqual(out[key],original[key])
    self.assertEqual(original,before)
    expected=[{'semantic_fingerprint':r['semantic_fingerprint'],'effective_config':r['effective_config']} for r in original['budget']['remaining_builtin_recipes']]
    self.assertEqual(out['response_constraints']['already_scheduled'],expected)
    self.assertEqual(out['response_constraints']['already_scheduled_source_sha256'],digest(original['budget']['remaining_builtin_recipes']))
    self.assertEqual(out['response_constraints']['max_candidates'],2)
    self.assertTrue(ContextBudget.from_env().assess(p._system('planner'),json.dumps(out,ensure_ascii=False,separators=(',',':')),packing=True)['fits'])
 def test_actual_duplicate_is_explicit_exact_exclusion(self):
  payload=self.payload('v41_class_first');receipt=json.loads((LIVE/'v41_class_first/receipt.json').read_text())
  self.assertFalse(receipt['no_pending_duplicates']);constraints=_planner_response_constraints(payload)
  target=receipt['accepted_fingerprints'][0]
  row=next(r for r in constraints['already_scheduled'] if r['semantic_fingerprint']==target)
  source=next(r['effective_config'] for r in payload['budget']['remaining_builtin_recipes'] if r['semantic_fingerprint']==target)
  self.assertEqual(row['effective_config'],source);self.assertEqual(source['class_weight_power'],.8)
  self.assertEqual(source['params']['num_leaves'],31)
  self.assertEqual(source['params']['min_child_samples'],15)
  self.assertEqual(source['params']['reg_lambda'],3.)
 def test_omitted_catalogue_never_claims_empty_queue(self):
  payload={'budget':{'max_new_candidates':2,'context_omissions':{'remaining_builtin_recipes':{'source_sha256':'bound-source','item_count':16}}}}
  result=_planner_response_constraints(payload)
  self.assertEqual(result['already_scheduled_catalogue_state'],'explicitly_omitted');self.assertEqual(result['already_scheduled_source_sha256'],'bound-source');self.assertEqual(result['already_scheduled'],[])
  self.assertEqual(_planner_response_constraints({'budget':{}})['already_scheduled_catalogue_state'],'not_supplied')
 def test_visible_empty_is_distinct_from_not_supplied(self):
  result=_planner_response_constraints({'budget':{'remaining_builtin_recipes':[]}})
  self.assertEqual(result['already_scheduled_catalogue_state'],'visible');self.assertEqual(result['already_scheduled_source_sha256'],digest([]))
 def test_legitimate_null_nested_values_and_originals_preserved(self):
  pending=[{'semantic_fingerprint':'x','effective_config':{'family':'lightgbm','params':{'max_depth':None},'features':{'history':{'keys':[['one','two']]}}}}]
  before=copy.deepcopy(pending);result=_planner_response_constraints({'budget':{'remaining_builtin_recipes':pending}})
  self.assertEqual(result['already_scheduled'][0]['effective_config'],pending[0]['effective_config']);self.assertEqual(pending,before)
 def test_repeat_packing_preserves_exact_projection_and_catalogue(self):
  payload=self.payload('v41_class_first');p=self.planner(payload);a=p._bound_context_payload(payload,'planner');b=p._bound_context_payload(a,'planner')
  self.assertEqual(a['response_constraints'],b['response_constraints']);self.assertEqual(a['budget'],b['budget'])
 def test_hard_context_ceiling_remains_binding(self):
  payload=self.payload('rev1_first');p=self.planner(payload)
  with patch.dict(os.environ,{'FRANKEN_LLM_CONTEXT_CHARS':'1000'}):
   with self.assertRaises(ContextPackingError):p._bound_context_payload(payload,'planner')
 def test_one_new_idea_and_complete_identity_instruction(self):
  text=self.planner(self.payload('v41_class_first'))._system('planner')
  for word in ('One useful new candidate is enough','complete resolved effective recipe','read-only exclusion','do not calculate or invent identity hashes','empty projection does not prove an empty queue'):
   self.assertIn(word,text)
 def test_only_rendering_ast_changes(self):
  def nodes(path):
   out={}
   for n in ast.parse(path.read_text()).body:
    if isinstance(n,ast.FunctionDef):out[n.name]=ast.dump(n,include_attributes=False)
    if isinstance(n,ast.ClassDef) and n.name=='Planner':
     for f in n.body:
      if isinstance(f,(ast.FunctionDef,ast.AsyncFunctionDef)):out['Planner.'+f.name]=ast.dump(f,include_attributes=False)
   return out
  old=nodes(ROOT/'versions/v41_rev3_evidence_contract/src/frankenml_llm.py');new=nodes(SRC/'frankenml_llm.py')
  self.assertEqual(set(old),set(new));self.assertEqual({k for k in old if old[k]!=new[k]},{'_planner_response_constraints','_output_contract','Planner._bound_context_payload'})
if __name__=='__main__':unittest.main()
