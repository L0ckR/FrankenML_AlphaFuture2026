"""Exact envelope-domain and provenance checks; no API, fit or live metadata repair."""
from pathlib import Path
import ast,copy,importlib.util,json,unittest
ROOT=Path(__file__).resolve().parents[3]
def load(name):
 p=ROOT/'scripts'/f'{name}.py';s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
A=load('audit_v41_rev16_tools');OLD=load('audit_v41_rev14_tools')
ACTIVE={'tool':'inspect_data','columns':['sload','smean'],'reason':'measured uncertainty','evidence_claims':[{'fact_id':'t0:score','value':.5}]}
class InactiveSlotAuditTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.context=A.consumer_module().archive_modules(A.ARCHIVE_PATH,A.ARCHIVE_SHA256['v41']);_,cls.planner=cls.context.__enter__()
 @classmethod
 def tearDownClass(cls):cls.context.__exit__(None,None,None)
 def raw(self):return {'candidates':None,'research_actions':copy.deepcopy(ACTIVE)}
 def events(self,raw,budget=1):
  p={'task':{'research_contract':'verified_evidence_v1'},'observed_facts':[{'fact_id':'t0:score','value':.5}],'budget':{'max_new_candidates':budget},'parent_ids':[]}
  p['response_constraints']=self.planner._planner_response_constraints(p)
  p['response_constraints']['parent_capabilities']=self.planner.build_parent_capabilities(p)
  p['response_constraints']['evidence_claims']=self.planner._evidence_claims_response_contract(p)
  return [{'event':'request','call':1,'purpose':'planner','retry':0,'request_sha256':'a'*64},
   {'event':'request_context','call':1,'purpose':'planner','payload':p},
   {'event':'response','call':1,'purpose':'planner','status':'ok','request_sha256':'a'*64,'response':json.dumps(raw),'planner_envelope':self.planner.planner_envelope_receipt(raw)}]
 def test_symmetric_object_and_singleton_array_projection(self):
  for activekey,inactivekey in [('candidates','research_actions'),('research_actions','candidates')]:
   for wrapped in (False,True):
    active=copy.deepcopy(ACTIVE);raw={activekey:[active] if wrapped else active,inactivekey:None};before=copy.deepcopy(raw)
    out=A.canonical_planner_envelope(raw);self.assertEqual(out,{activekey:[active],inactivekey:[]});self.assertEqual(raw,before)
    v,a=self.planner.validate_planner_envelope(raw);self.assertEqual(out,{k:v if k=='candidates' else a for k in raw})
    self.assertEqual(A.singleton_envelope_receipt(raw),self.planner.planner_envelope_receipt(raw))
    out[activekey][0]['columns'].append('mutated');self.assertEqual(raw,before)
 def test_null_zero_multiple_scalar_unknown_and_mixed_all_rejected(self):
  values=[None,[],{},[{}],[None],True,False,0,1,'', 'bad',[ACTIVE,ACTIVE],['bad'],[ACTIVE,None]]
  cases=[{'candidates':None},{'research_actions':None},{'candidates':None,'research_actions':ACTIVE,'extra':0},
   {'candidates':ACTIVE,'research_actions':ACTIVE}]
  cases += [{inactive:None,active:copy.deepcopy(value)} for inactive,active in [('candidates','research_actions'),('research_actions','candidates')] for value in values]
  for raw in cases:
   with self.subTest(raw=raw):
    with self.assertRaises(ValueError):A.canonical_planner_envelope(raw)
    with self.assertRaises(ValueError):self.planner.validate_planner_envelope(raw)
 def test_existing_nonnull_domain_and_v1_receipts_unchanged(self):
  cases=[{'candidates':[]},{'research_actions':[]},{'candidates':[],'research_actions':[]},{'research_actions':ACTIVE},
   {'research_actions':[ACTIVE]},{'candidates':ACTIVE,'research_actions':[]},{'candidates':[],'research_actions':[ACTIVE]},
   {'candidates':[{}]}]
  for raw in cases:
   self.assertEqual(A.canonical_planner_envelope(raw),OLD.canonical_planner_envelope(raw))
   self.assertEqual(A.singleton_envelope_receipt(raw),OLD.singleton_envelope_receipt(raw))
   self.assertEqual(A.singleton_envelope_receipt(raw),self.planner.planner_envelope_receipt(raw))
   self.assertEqual(A.singleton_envelope_receipt(raw)['schema_version'],1)
 def test_receipt_contains_null_source_and_empty_target_hashes(self):
  raw=self.raw();proof=A.singleton_envelope_receipt(raw)
  self.assertEqual(proof['schema_version'],2);self.assertEqual(proof['rule'],'inactive_null_single_decision_v1')
  op=proof['operations'][0];self.assertEqual(op['path'],'candidates');self.assertEqual(op['rule'],'inactive_null_to_empty_array_v1')
  self.assertNotEqual(op['source_value_sha256'],op['target_value_sha256']);self.assertNotEqual(proof['raw_envelope_sha256'],proof['canonical_envelope_sha256'])
 def test_valid_nullable_receipt_passes_atomic_guard(self):
  result=A.atomic_planner_request_audit(self.events(self.raw()),self.planner);self.assertTrue(result['passed'],result)
 def test_receipt_mutations_rejected(self):
  events=self.events(self.raw());mutations=[]
  for key,value in [('schema_version',1),('schema_version',True),('rule','singleton_decision_container_v1'),('raw_envelope_sha256','0'*64),('canonical_envelope_sha256','0'*64),('operations',[])]:
   item=copy.deepcopy(events);item[-1]['planner_envelope'][key]=value;mutations.append(item)
  for key in ['source_value_sha256','target_value_sha256']:
   item=copy.deepcopy(events);item[-1]['planner_envelope']['operations'][0][key]='0'*64;mutations.append(item)
  for item in mutations:
   self.assertFalse(A.atomic_planner_request_audit(item,self.planner)['passed'])
 def test_active_payload_cannot_change_under_receipt(self):
  events=self.events(self.raw());raw=self.raw();raw['research_actions']['columns']=['other'];events[-1]['response']=json.dumps(raw)
  self.assertFalse(A.atomic_planner_request_audit(events,self.planner)['passed'])
 def test_null_does_not_bypass_zero_candidate_budget(self):
  raw={'candidates':{'family':'lightgbm'},'research_actions':None}
  result=A.atomic_planner_request_audit(self.events(raw,budget=0),self.planner);self.assertFalse(result['passed']);self.assertTrue(any('zero_allowance' in e['reason'] for e in result['errors']))
 def test_historical_failure_stays_failure_and_cannot_be_retried(self):
  with self.assertRaises(ValueError):OLD.canonical_planner_envelope(self.raw())
  events=self.events(self.raw());events[-1].update(status='error',recovery_kind='invalid_response_schema',terminal_request_failure={'call':1,'purpose':'planner','request_sha256':'a'*64,'category':'response_schema','recovery_kind':'invalid_response_schema','automatic_retry':False})
  result=A.atomic_planner_request_audit(events,self.planner);self.assertIsNotNone(result['terminal_failure']);self.assertIn(1,result['failed_calls'])
  events.append({'event':'request','call':2,'purpose':'planner','retry':0,'request_sha256':'b'*64})
  self.assertFalse(A.atomic_planner_request_audit(events,self.planner)['passed'])
 def test_duplicate_top_level_json_keys_still_rejected(self):
  with self.assertRaises(ValueError):self.planner._extract_json('{"candidates":null,"candidates":[],"research_actions":{"tool":"inspect_data"}}')
 def test_active_action_full_admission_stays_separate_and_strict(self):
  from frankenml_skills import validate_research_action
  from frankenml_research import validate_evidence_claims
  raw=self.raw();_,actions=self.planner.validate_planner_envelope(raw);valid=validate_research_action(actions[0],[],task_type='classification')
  self.assertTrue(validate_evidence_claims(valid,[{'fact_id':'t0:score','value':.5}],require=True)['passed'])
  for change in ({'tool':'unknown'},{'columns':[]},{'columns':['sload','sload']}):
   bad={**raw['research_actions'],**change};self.planner.validate_planner_envelope({'candidates':None,'research_actions':bad})
   with self.assertRaises(ValueError):validate_research_action(bad,[],task_type='classification')
  bad={**valid,'evidence_claims':[]};self.assertFalse(validate_evidence_claims(bad,[{'fact_id':'t0:score','value':.5}],require=True)['passed'])
 def test_real_private_readers_project_and_preserve_raw_bytes(self):
  tools=A.private_tools(A.ARCHIVE_SHA256['v41']);_,modern,legacy=tools._readers(A.ARCHIVE_SHA256['v41']);wire=json.dumps(self.raw());before=wire
  self.assertEqual(modern._decode(wire),A.canonical_planner_envelope(self.raw()));self.assertEqual(legacy.decoded_response(wire),A.canonical_planner_envelope(self.raw()));self.assertEqual(wire,before)
 def test_narrow_auditor_delta_preserves_all_guard_bodies(self):
  self.assertEqual(A.REQUIRED_CHECKS,OLD.REQUIRED_CHECKS);self.assertEqual(len(A.REQUIRED_CHECKS),19)
  def functions(path):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)}
  old=functions(ROOT/'scripts/audit_v41_rev15_tools.py');newtext=(ROOT/'scripts/audit_v41_rev16_tools.py').read_text().replace('v41_rev16','v41_rev15');new={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(newtext).body if isinstance(n,ast.FunctionDef)}
  changed={k for k in old if old[k]!=new[k]}
  self.assertEqual(changed,{'_base','cleaning_wire_proof_required','cleaning_wire_normalization_proof'})
  self.assertEqual(set(new)-set(old),{'canonical_child_metadata_projection'})
if __name__=='__main__':unittest.main(verbosity=2)
