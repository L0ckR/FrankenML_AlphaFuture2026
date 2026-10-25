"""No-network, no-fit contracts against the stopped real first response."""
import ast, copy, json, os
from pathlib import Path
import sys, tempfile, time, unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[3]
SRC=Path(os.environ.get('V41_REV2_SOURCE_DIR',Path(__file__).resolve().parents[1]/'src'))
sys.path.insert(0,str(SRC))
from frankenml_llm import Planner, _planner_response_constraints, _extract_json, validate_planner_envelope, sanitize_candidate
from frankenml_context import resolve_recipe_override, RECIPE_KEYS, bound_payload
from frankenml_research import make_observed_facts
from frankenml_candidates import semantic_fingerprint
WORK=next((ROOT/'experiments/v41_rev1_three_hour_20261024/comparison_three_hour/runs/s20261028/v41/original_regression/task/frankenml_runs').iterdir())
EVENTS=[json.loads(line) for line in (WORK/'llm_events.jsonl').read_text().splitlines()]
PAYLOAD=next(e['payload'] for e in EVENTS if e['event']=='request_context' and e['call']==1)
RAW=next(e['response'] for e in EVENTS if e['event']=='response' and e['call']==1)
VALUES,_=validate_planner_envelope(_extract_json(RAW))
TRIALS=json.loads((WORK/'trials.json').read_text())
class PromptContracts(unittest.TestCase):
 def setUp(self):
  self.env=patch.dict(os.environ,{'FRANKEN_LLM_WIRE_POLICY':'baseline','FRANKEN_LLM_CONTEXT_CHARS':'100000','FRANKEN_LLM_CONTEXT_TOKENS':'65536'},clear=True);self.env.start();self.addCleanup(self.env.stop)
  self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
  self.planner=Planner(PAYLOAD['task'],Path(self.temp.name),time.monotonic()+10800,enabled=False,loop='adaptive')
 def test_request_limits_match_existing_admission_matrix(self):
  for val,expected in [(None,1),(True,1),('2',1),(-1,1),(0,1),(1,1),(2,2),(4,4),(10,4)]:
   self.assertEqual(_planner_response_constraints({'budget':{'max_new_candidates':val}})['max_candidates'],expected)
  self.assertEqual(_planner_response_constraints({'budget':{'max_new_candidates':2}},loop='legacy')['max_candidates'],3)
 def test_actual_request_delivers_exact_cap_and_keeps_semantics(self):
  before=copy.deepcopy(PAYLOAD);packed=self.planner._bound_context_payload(PAYLOAD,'planner')
  self.assertEqual(packed['response_constraints']['max_candidates'],2)
  self.assertEqual(packed['response_constraints']['overrides_allowed_keys'],sorted(RECIPE_KEYS-{'family'}))
  for key in ('evidence','budget','observed_facts'):
   self.assertEqual(packed[key],PAYLOAD[key],key)
  self.assertEqual(PAYLOAD,before)
 def test_actual_first_raw_failure_stays_strictly_rejected(self):
  self.assertEqual(len(VALUES),3)
  self.assertIsInstance(resolve_recipe_override(VALUES[0],TRIALS),dict)
  for value in VALUES[1:]:
   self.assertIn('hypothesis',value['overrides']);self.assertIn('evidence_claims',value['overrides'])
   with self.assertRaisesRegex(ValueError,'Overrides contain unsupported keys'):
    resolve_recipe_override(value,TRIALS)
 def test_sibling_shape_example_resolves_without_rewriting_actual_response(self):
  fixed=copy.deepcopy(VALUES[1]);bad=copy.deepcopy(VALUES[1])
  for key in ('hypothesis','evidence_claims'):fixed[key]=fixed['overrides'].pop(key)
  resolved=resolve_recipe_override(fixed,TRIALS)
  self.assertIsNotNone(sanitize_candidate(resolved));self.assertEqual(VALUES[1],bad)
 def test_cleaning_role_stays_strict(self):
  fixed=copy.deepcopy(VALUES[2])
  for key in ('hypothesis','evidence_claims'):fixed[key]=fixed['overrides'].pop(key)
  with self.assertRaisesRegex(ValueError,'Unsupported features controls: cleaning'):
   resolve_recipe_override(fixed,TRIALS)
  fixed['overrides']['cleaning']=fixed['overrides']['features'].pop('cleaning')
  resolve_recipe_override(fixed,TRIALS)
 def test_actual_valid_first_is_still_builtin_duplicate(self):
  recipe=sanitize_candidate(resolve_recipe_override(VALUES[0],TRIALS))
  fingerprint=semantic_fingerprint(recipe,task_type='regression',metric='rmse',task_metadata=PAYLOAD['task'].get('task_metadata'))
  self.assertIn(fingerprint,[r['semantic_fingerprint'] for r in PAYLOAD['budget']['remaining_builtin_recipes']])
 def test_final_system_separates_response_and_recipe_roles(self):
  system=self.planner._system('planner')
  for text in ('SIBLING keys','Close the overrides object','response_constraints.max_candidates','overrides.features.cleaning','already queued autonomous work','not a menu to submit','A genuinely different recipe remains allowed'):
   self.assertIn(text,system)
  self.assertNotIn('maximum four',system)
 def test_bounded_contract_survives_repeated_packing(self):
  payload={'task':{},'budget':{'max_new_candidates':2,'remaining_builtin_recipes':[{'semantic_fingerprint':'x','features':{'keys':['x'*20000]}}]},'response_constraints':_planner_response_constraints({'budget':{'max_new_candidates':2}})}
  first=bound_payload(copy.deepcopy(payload),8000,make_observed_facts)
  second=bound_payload(copy.deepcopy(first),8000,make_observed_facts)
  self.assertEqual(first['response_constraints'],payload['response_constraints']);self.assertEqual(second['response_constraints'],first['response_constraints'])
 def test_parser_and_proposal_admission_ast_unchanged(self):
  def nodes(path):
   tree=ast.parse(path.read_text());out={}
   for n in tree.body:
    if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)):out[n.name]=ast.dump(n,include_attributes=False)
    if isinstance(n,ast.ClassDef) and n.name=='Planner':
     for m in n.body:
      if isinstance(m,(ast.FunctionDef,ast.AsyncFunctionDef)):out['Planner.'+m.name]=ast.dump(m,include_attributes=False)
   return out
  old=nodes(ROOT/'versions/v41_semantic_admission/src/frankenml_llm.py');new=nodes(SRC/'frankenml_llm.py')
  allowed={'_output_contract','Planner._system','Planner._bound_context_payload','Planner._compact_payload'}
  self.assertEqual({k for k in old if old[k]!=new[k]},allowed)
  self.assertEqual(set(new)-set(old),{'_planner_response_constraints'})
if __name__=='__main__':unittest.main()
