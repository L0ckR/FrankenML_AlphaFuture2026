"""Independent exact-ZIP normalization proof negatives; no API/fits/constructors."""
import ast, copy, hashlib, importlib.util, json, os, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[2]
spec=importlib.util.spec_from_file_location('inherited_cleaning_fixture',HERE/'test_inherited_cleaning_auditor.py')
fixtures=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixtures)
A=fixtures.audit

class ChildMetadataAuditTests(unittest.TestCase):
 def setUp(self):
  self.fixture=fixtures.CleaningAuditorTests(methodName='runTest');self.fixture.setUp();self.addCleanup(self.fixture.doCleanups)
  self.raw=copy.deepcopy(self.fixture.raw)
  for field in ('hypothesis','evidence_claims'):
   self.raw['overrides'][field]=self.raw.pop(field)
  self.raw,self.accepted,self.events,self.trials=self.fixture.synthetic(self.raw)
 def proof(self,raw=None,candidate=None,events=None,trials=None):
  return self.fixture.proof(self.raw if raw is None else raw,self.accepted if candidate is None else candidate,self.events if events is None else events,self.trials if trials is None else trials)
 def mirrored(self,candidate):
  events=copy.deepcopy(self.events);self.fixture.mirror(candidate,events);return events
 def test_both_projected_metadata_and_cleaning_pass_real_private_consumer(self):
  p=self.proof();self.assertTrue(p['passed'],p);self.assertEqual(p['rule'],'source_bound_child_metadata_wire_relocation_v1')
  self.assertEqual(len(p['child_metadata_operations']),2);self.assertEqual(len(p['operations']),1)
  self.assertTrue(self.fixture.tools._normalization_match(self.raw,self.accepted,self.trials,self.events,self.fixture.modern))
 def test_metadata_only_and_each_field_individually_pass(self):
  for fields in (('hypothesis',),('evidence_claims',),('hypothesis','evidence_claims')):
   raw=copy.deepcopy(self.raw);raw['overrides']['features'].pop('cleaning')
   for field in ('hypothesis','evidence_claims'):
    if field not in fields:raw[field]=raw['overrides'].pop(field)
   r,c,e,t=self.fixture.synthetic(raw);p=self.proof(r,c,e,t);self.assertTrue(p['passed'],(fields,p));self.assertFalse(p['operations'])
 def test_missing_null_empty_or_forged_child_receipt_never_uses_fastpath(self):
  for value in ('missing',None,{},False,[]):
   c=copy.deepcopy(self.accepted)
   if value=='missing':c['proposal_provenance'].pop('child_metadata_canonicalization')
   else:c['proposal_provenance']['child_metadata_canonicalization']=value
   with patch.object(self.fixture.modern,'_strict_intent_matches',return_value=True):
    self.assertFalse(self.fixture.tools._normalization_match(self.raw,c,self.trials,self.mirrored(c),self.fixture.modern),value)
 def test_child_receipt_all_fields_are_exact(self):
  mutations=[lambda r:r.update(schema_version=True),lambda r:r.update(schema_version=2),lambda r:r.update(rule='other'),
   lambda r:r.update(raw_proposal_sha256='0'*64),lambda r:r.update(canonical_proposal_sha256='0'*64),lambda r:r.update(extra='x'),
   lambda r:r.update(operations=[]),lambda r:r['operations'].reverse(),lambda r:r['operations'].append(copy.deepcopy(r['operations'][0])),
   lambda r:r['operations'][0].update(source_path='features.hypothesis'),lambda r:r['operations'][0].update(destination_path='params.hypothesis'),
   lambda r:r['operations'][0].update(source_value='forged')]
  for mutate in mutations:
   c=copy.deepcopy(self.accepted);mutate(c['proposal_provenance']['child_metadata_canonicalization'])
   self.assertFalse(self.proof(candidate=c,events=self.mirrored(c))['passed'])
 def test_spurious_child_receipt_on_canonical_raw_cannot_bypass_even_with_cleaning(self):
  raw,_=A.canonical_child_metadata_projection(self.raw);r,c,e,t=self.fixture.synthetic(raw)
  c['proposal_provenance']['child_metadata_canonicalization']=copy.deepcopy(self.accepted['proposal_provenance']['child_metadata_canonicalization']);self.fixture.mirror(c,e)
  with patch.object(self.fixture.modern,'_strict_intent_matches',return_value=True):
   self.assertFalse(self.fixture.tools._normalization_match(r,c,t,e,self.fixture.modern))
 def test_cleaning_receipt_is_composed_after_child_intermediate(self):
  c=copy.deepcopy(self.accepted);intermediate,_=A.canonical_child_metadata_projection(self.raw)
  c['proposal_provenance']['wire_canonicalization']['canonical_proposal_sha256']=fixtures.digest(intermediate)
  self.assertFalse(self.proof(candidate=c,events=self.mirrored(c))['passed'])
  c=copy.deepcopy(self.accepted);c['proposal_provenance'].pop('wire_canonicalization')
  self.assertFalse(self.proof(candidate=c,events=self.mirrored(c))['passed'])
 def test_changed_hypothesis_claims_and_parent_fail(self):
  for kind in ('hypothesis','claims','parent','missing_evidence','missing_provenance'):
   c=copy.deepcopy(self.accepted)
   if kind=='hypothesis':c['hypothesis']='invented rationale'
   if kind=='claims':c['evidence_claims'][0]['value']=-99
   if kind=='parent':c['parent_id']='not_measured'
   if kind=='missing_evidence':c.pop('evidence_audit')
   if kind=='missing_provenance':c.pop('proposal_provenance')
   self.assertFalse(self.proof(candidate=c)['passed'],kind)
 def test_changed_hashes_raw_index_and_inherited_recipe_fail(self):
  for field in ('raw_proposal_sha256','resolved_recipe_sha256','normalized_recipe_sha256','request_sha256'):
   c=copy.deepcopy(self.accepted);c['proposal_provenance'][field]='0'*64
   self.assertFalse(self.proof(candidate=c,events=self.mirrored(c))['passed'],field)
  for kind in ('index','parent_model','source','bad_ast'):
   c=copy.deepcopy(self.accepted);t=copy.deepcopy(self.trials)
   if kind=='index':c['proposal_provenance']['proposal_index']=1
   if kind=='parent_model':t[self.raw['parent_id']]['candidate']['params']['num_leaves']=1
   if kind=='source':c['feature_code']='def transform(X):\n return X.copy()\n'
   if kind=='bad_ast':c['feature_code']='import os\ndef transform(X):\n return X\n'
   self.assertFalse(self.proof(candidate=c,trials=t)['passed'],kind)
 def test_measured_parent_required_and_top_nested_duplicates_remain_invalid(self):
  for value in (None,'same','different'):
   r=copy.deepcopy(self.raw);r['hypothesis']=r['overrides']['hypothesis'] if value=='same' else value
   with self.assertRaises(ValueError):A.canonical_child_metadata_projection(r)
  for key,value in [('status','error'),('candidate',{})]:
   t=copy.deepcopy(self.trials);t[self.raw['parent_id']][key]=value
   self.assertFalse(self.proof(trials=t)['passed'])
 def test_exact_saved_incident_projection_preserves_executable_patch_and_original_failure(self):
  p=ROOT/'experiments/v41_rev10_three_hour_20261025/independent_child_metadata_incident_001.json';before=p.read_bytes();incident=json.loads(before)
  raw=incident['original_raw_proposal'];canonical,ops=A.canonical_child_metadata_projection(raw)
  self.assertEqual(canonical,incident['counterfactual']['canonical_proposal']);self.assertEqual(len(ops),2)
  self.assertEqual(canonical['overrides']['features'],raw['overrides']['features']);self.assertEqual(p.read_bytes(),before)
  self.assertEqual(incident['original_error'],'Overrides contain unsupported keys; family cannot change')
 def test_all19_guards_and_source_split_ancestry_paths_remain_exact(self):
  def functions(path):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)}
  old=functions(ROOT/'scripts/audit_v41_rev15_tools.py');new=functions(ROOT/'scripts/audit_v41_rev18_tools.py')
  for name in ('audit_attempt','prefit_rejection_audit','fitted_order_normalization_proof','cleaning_wire_planner_stage','native_json_wire_audit'):
   self.assertEqual(new[name],old[name],name)
  self.assertEqual(len(A.REQUIRED_CHECKS),19);self.assertIn('prefit_rejection_integrity',A.REQUIRED_CHECKS)
 def test_prefit_primary_split_tampering_fails_metadata_audit(self):
  with tempfile.TemporaryDirectory() as tmp:
   work=Path(tmp);d=work/'trials'/'t1';d.mkdir(parents=True)
   candidate={'family':'llm_ensemble','ensemble':{'method':'stack'}}
   row={'trial_id':'t1','path':str(d),'status':'rejected','training_started':False,'training_completed':False,'score':None,'utility':None,'failure':None,
    'purpose':'primary_search','split_hash':'a'*64,'candidate':candidate,'worker_started':False,'admission':{'status':'rejected','quality_measured':False,'reason':'insufficient folds','kind':'oof_plan','created_folds':1,'required_minimum_folds':2,'new_model_fits':0,'source_hash':'b'*64}}
   (d/'candidate.json').write_text(json.dumps(candidate));(d/'evidence.json').write_text(json.dumps(row));(work/'trials.json').write_text(json.dumps([row]));(work/'events.jsonl').write_text(json.dumps({'event':'trial_rejected','trial_id':'t1','status':'rejected','training_started':False,'training_completed':False,'quality_measured':False,'worker_started':False})+'\n')
   self.assertTrue(A.prefit_rejection_audit(work,strict_json=json.loads,primary_split_hash='a'*64)['passed'])
   result=A.prefit_rejection_audit(work,strict_json=json.loads,primary_split_hash='c'*64)
   self.assertFalse(result['passed']);self.assertEqual(result['errors'][0]['reason'],'prefit_split_identity_invalid')
if __name__=='__main__':unittest.main(verbosity=2)
