import ast,copy,hashlib,json,os,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];SRC=Path(__file__).resolve().parents[1]/'src';sys.path.insert(0,str(SRC))
from frankenml_llm import _planner_response_constraints,_output_contract
from frankenml_context import RECIPE_KEYS,_validate_recipe_patch
from frankenml_search import PARAMS
from frankenml_research import make_observed_facts,validate_evidence_claims
class TypedContracts(unittest.TestCase):
 def test_all_recipe_controls_have_exact_root_locations(self):
  c=_planner_response_constraints({'budget':{'max_new_candidates':2}})
  self.assertEqual(set(c['recipe_control_locations']),RECIPE_KEYS)
  self.assertEqual(c['params_excluded_recipe_controls'],sorted(RECIPE_KEYS))
  for k in RECIPE_KEYS:
   self.assertEqual(c['recipe_control_locations'][k]['standalone'],'candidates[i].'+k)
   if k!='family':self.assertEqual(c['recipe_control_locations'][k]['child'],'candidates[i].overrides.'+k)
  self.assertEqual(c['family_params_allowed_keys'],{f:sorted(ks) for f,ks in sorted(PARAMS.items())})
 def test_weight_paths_explicit_and_admission_unchanged(self):
  s=_output_contract('planner',True,'classification')
  for text in ('candidates[i].overrides.class_weight_power','candidates[i].overrides.max_class_weight','never overrides.params.class_weight_power','{"class_weight_power":0.8,"max_class_weight":100.0}'):
   self.assertIn(text,s)
  with self.assertRaises(ValueError):_validate_recipe_patch({'params':{'class_weight_power':.8,'max_class_weight':100.}},'lightgbm')
  _validate_recipe_patch({'params':{},'class_weight_power':.8,'max_class_weight':100.},'lightgbm')
 def test_actual_nested_score_visible_and_citable(self):
  for p in (ROOT/'experiments/v40_three_hour_20261024/comparison_three_hour/runs').rglob('llm_events.jsonl'):
   if 'original_classification_shift' not in str(p):continue
   for line in p.read_text().splitlines():
    r=json.loads(line)
    if r.get('event')=='request_context' and r.get('call')==24:
     payload=r['payload'];before=copy.deepcopy(payload);facts=make_observed_facts(payload);d={f['fact_id']:f['value'] for f in facts}
     self.assertEqual(d['t036_27562dd6:score'],.6313776896983231);self.assertEqual(payload,before)
     self.assertTrue(validate_evidence_claims({'evidence_claims':[{'fact_id':'t036_27562dd6:score','value':.6313776896983231}]},facts,require=True)['passed']);return
  self.fail('actual captured case absent')
 def payload(self,score=.6,utility=.6):return {'research_results':[{'tool':'inspect_trial','trial_id':'tool1','experiment':{'trial_id':'t1','score':score,'utility':utility}}]}
 def test_own_nested_id_no_alias_or_tool_id(self):
  d={f['fact_id']:f['value'] for f in make_observed_facts(self.payload())};self.assertEqual(d,{'t1:score':.6,'t1:utility':.6})
 def test_arbitrary_nested_claims_and_other_tools_ignored(self):
  p=self.payload();p['research_results'][0]['tool']='other';p['hypothesis']={'experiment':{'trial_id':'fake','score':9}};self.assertEqual(make_observed_facts(p),[])
 def test_wrong_type_nonfinite_and_conflict_remain_rejected(self):
  for v in (True,None,'0.6',float('nan'),float('inf')):
   self.assertNotIn('t1:score',{f['fact_id'] for f in make_observed_facts(self.payload(v))})
  p=self.payload();p['evidence']=[{'trial_id':'t1','score':.7}];self.assertNotIn('t1:score',{f['fact_id'] for f in make_observed_facts(p)})
 def test_missing_nested_identity_does_not_invent_fact(self):
  p=self.payload();del p['research_results'][0]['experiment']['trial_id'];self.assertEqual(make_observed_facts(p),[])
 def test_only_rendering_and_enumeration_functions_changed(self):
  old=ROOT/'versions/v41_rev4_novelty_contract/src'
  def funcs(p):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(p.read_text()).body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))}
  for filename,allowed in [('frankenml_llm.py',{'_planner_response_constraints','_output_contract'}),('frankenml_research.py',{'make_observed_facts'})]:
   a,b=funcs(old/filename),funcs(SRC/filename);self.assertEqual(a.keys(),b.keys());self.assertEqual({k for k in a if a[k]!=b[k]},allowed)
  self.assertEqual(sorted(p.name for p in SRC.glob('*.py') if p.read_bytes()!=(old/p.name).read_bytes()),['frankenml_llm.py','frankenml_research.py'])
if __name__=='__main__':unittest.main()
