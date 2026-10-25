"""Source-visible scalar citations; never infer measurements from claims."""
import ast,copy,json,math,os
from pathlib import Path
import sys,unittest
ROOT=Path(__file__).resolve().parents[3]
SRC=Path(os.environ.get('V41_REV3_SOURCE_DIR',Path(__file__).resolve().parents[1]/'src'))
sys.path.insert(0,str(SRC))
from frankenml_research import make_observed_facts,validate_evidence_claims
LIVE=ROOT/'versions/v41_rev2_contract/validation/live_contract_001/v40_reg_ensemble'
PAYLOAD=json.loads((LIVE/'payload.json').read_text())
RECEIPT=json.loads((LIVE/'receipt.json').read_text())
def facts(payload):return {r['fact_id']:r['value'] for r in make_observed_facts(payload)}
class VisibleMeasurements(unittest.TestCase):
 def test_exact_actual_omitted_visible_measurement_is_citable(self):
  before=copy.deepcopy(PAYLOAD);result=facts(PAYLOAD)
  self.assertNotIn('t041_c3c76611:score',{x['fact_id'] for x in PAYLOAD['observed_facts']})
  self.assertEqual(result['t041_c3c76611:score'],31.152949457066715)
  raw=json.loads(RECEIPT['visible_response'])['candidates'][1]
  self.assertTrue(validate_evidence_claims(raw,make_observed_facts(PAYLOAD))['passed'])
  self.assertEqual(PAYLOAD,before)
 def test_ledger_and_frontier_each_only_explicit_scores_utilities(self):
  for container,field in [('experiment_ledger','best_by_family'),('search_state','frontier')]:
   p={container:{field:[{'trial_id':'x','score':4.,'utility':-4.,'candidate':{'score':999},'hypothesis':'score999'}]}}
   self.assertEqual(facts(p),{'x:score':4.,'x:utility':-4.})
 def test_comparison_parent_and_child_values_keep_own_ids(self):
  p={'parent_comparisons':[{'parent_id':'p','child_id':'c','parent_score':4.,'child_score':3.,'parent_utility':-4.,'child_utility':-3.,'utility_delta':1.}]}
  f=facts(p);self.assertEqual([f[x] for x in ('p:score','c:score','p:utility','c:utility')],[4.,3.,-4.,-3.])
 def test_cross_projection_conflict_is_omitted_order_independently(self):
  for order in ((1.,2.),(2.,1.)):
   p={'experiment_ledger':{'best_by_family':[{'trial_id':'x','score':order[0]}]},'search_state':{'frontier':[{'trial_id':'x','score':order[1]}]},'evidence':[{'trial_id':'x','score':1.}]}
   self.assertNotIn('x:score',facts(p))
 def test_identical_copies_remain_one_fact(self):
  p={'experiment_ledger':{'best_by_family':[{'trial_id':'x','score':1.},{'trial_id':'x','score':1.}]},'evidence':[{'trial_id':'x','score':1.}]}
  self.assertEqual(facts(p),{'x:score':1.})
 def test_nonfinite_boolean_string_none_are_not_numeric_results(self):
  for value in (True,False,'1',None,float('nan'),float('inf'),[],{}):
   p={'experiment_ledger':{'best_by_family':[{'trial_id':'x','score':value,'utility':value}]}}
   self.assertEqual(facts(p),{})
 def test_missing_identity_or_wrong_container_is_ignored(self):
  for row in ({'score':3.},{'trial_id':'','score':3.},{'trial_id':1,'score':3.},None):
   self.assertEqual(facts({'search_state':{'frontier':[row]}}),{})
  self.assertEqual(facts({'search_state':{'frontier':{'trial_id':'x','score':3.}}}),{})
 def test_no_recovery_from_raw_claims_hypotheses_or_rejections(self):
  p={'observed_facts':[{'fact_id':'x:score','value':7.}], 'candidates':[{'trial_id':'x','score':7.}], 'budget':{'remaining_builtin_recipes':[{'trial_id':'x','score':7.}]},'recent_proposal_rejections':[{'trial_id':'x','score':7.,'citation_feedback':{'previous_request_value':7.}}], 'experiment_ledger':{'failed_trials':[{'trial_id':'x','score':7.}]}}
  self.assertEqual(facts(p),{})
 def test_omitted_measurement_is_not_reconstructed(self):
  p={'experiment_ledger':{'best_by_family':[{'trial_id':'x','score':3.}]}}
  self.assertIn('x:score',facts(p));p['experiment_ledger'].pop('best_by_family');self.assertNotIn('x:score',facts(p))
 def test_no_derived_utility_or_status_from_visible_score(self):
  self.assertEqual(facts({'search_state':{'frontier':[{'trial_id':'x','score':3.}]}}),{'x:score':3.})
 def test_exact_value_validator_still_rejects_wrong_or_invented_claims(self):
  known=make_observed_facts(PAYLOAD)
  for value in (31.15,'31.152949457066715',True):
   self.assertFalse(validate_evidence_claims({'evidence_claims':[{'fact_id':'t041_c3c76611:score','value':value}]},known)['passed'])
  self.assertFalse(validate_evidence_claims({'evidence_claims':[{'fact_id':'invented:score','value':31.152949457066715}]},known)['passed'])
 def test_only_fact_enumerator_ast_changed(self):
  def nodes(path):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)}
  old=nodes(ROOT/'versions/v41_rev2_contract/src/frankenml_research.py');new=nodes(SRC/'frankenml_research.py')
  self.assertEqual(set(old),set(new));self.assertEqual({k for k in old if old[k]!=new[k]},{'make_observed_facts'})
if __name__=='__main__':unittest.main()
