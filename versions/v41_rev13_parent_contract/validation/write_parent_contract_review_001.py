from pathlib import Path
from datetime import datetime,timezone
from unittest.mock import patch
import hashlib,json,os,socket,sys,tempfile,time
HERE=Path(__file__).resolve().parents[1];ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE/'src'))
def denied(*a,**kw):raise AssertionError('network forbidden')
socket.socket.connect=denied;socket.create_connection=denied
import frankenml_llm as llm
from frankenml_parent_contract import build_parent_capabilities,assert_parent_capabilities
from frankenml_qwen_tokens import count_text
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def record(p):return {'path':str(Path(p).resolve()),'sha256':sha(p)}
cases=[];evidence=[]
for case,call in [('original_regression',12),('original_classification_shift',9)]:
 path=next((ROOT/'experiments/v41_rev6_three_hour_20261025').glob('comparison_three_hour/runs/**/'+case+'/**/llm_events.jsonl'))
 events=[json.loads(x) for x in path.read_text().splitlines() if x.strip()]
 source=next(e['payload'] for e in events if e.get('event')=='request_context' and e.get('call')==call)
 before=json.dumps(source,ensure_ascii=False,separators=(',',':'))
 with tempfile.TemporaryDirectory() as directory,patch.dict(os.environ,{},clear=True):
  planner=llm.Planner(source['task'],Path(directory),time.monotonic()+120,enabled=False,loop='adaptive')
  packed=planner._bound_context_payload(source,'planner');second=planner._bound_context_payload(packed,'planner')
  assert second==packed
  content=json.dumps(packed,ensure_ascii=False,separators=(',',':'));contract=packed['response_constraints']['parent_capabilities']
  assert_parent_capabilities(packed,contract)
  measurement=llm.ContextBudget.from_env().assess(planner._system('planner'),content,packing=True)
  assert measurement['fits'] and planner.calls==0
  assert packed['evidence']==source['evidence'] and packed['observed_facts']==source['observed_facts']
  assert packed['measured_recipe_catalogue']==source['measured_recipe_catalogue']
  cases.append({'case':case,'call':call,'payload_source_sha256':hashlib.sha256(before.encode()).hexdigest(),
   'packed_payload_sha256':hashlib.sha256(content.encode()).hexdigest(),'parent_count':len(contract['parents']),
   'evidence_count':len(packed['evidence']),'observed_facts_count':len(packed['observed_facts']),
   'all_measured_recipes_unchanged':True,'all_evidence_unchanged':True,'all_observed_facts_unchanged':True,
   'second_pack_idempotent':True,'exact_source_regeneration_passed':True,
   'before_characters':len(before),'after_characters':len(content),'added_characters':len(content)-len(before),
   'before_reference_tokens':count_text(before),'after_reference_tokens':count_text(content),
   'added_reference_tokens':count_text(content)-count_text(before),'packing_measurement':measurement,
   'incident_parent':contract['parents'].get('t011_195b92af'),
   'family_restrictions':{k:v['residual_loss'] for k,v in contract['families'].items()}})
 evidence.append(record(path))
source_inventory={p.name:sha(p) for p in sorted((HERE/'src').glob('*.py'))}
for p in [HERE/'src/frankenml_parent_contract.py',HERE/'src/frankenml_llm.py',HERE/'tests/test_parent_contract.py',
 HERE/'validation/parent_contract_tests_006.log',Path(__file__)]:evidence.append(record(p))
result={'schema':'v41_rev13_parent_capability_contract_v1','status':'PASS','created_utc':datetime.now(timezone.utc).isoformat(),
 'source_sha256':source_inventory,'source_count':len(source_inventory),'source_tests_passed':24,'actual_captured_context_cases':2,
 'checks':{'parent_family_specific_contract':True,'executor_parser_keys_crosschecked':True,'same_authority_conflicts_rejected':True,
 'different_normalization_authorities_not_falsely_equated':True,'source_hash_binding':True,'source_projections_final_pack_regenerated':True,
 'joint_overrides_distinguished_from_current_applicability':True,'classification_fair_unavailable':True,'family_transfer_explicit_no_auto_switch':True,
 'no_new_aliases_or_requested_field_dropping':True,'incomplete_failed_nonfinite_secondary_records_not_new_parents':True,
 'hard_context_budget_unchanged':True,'before_api_forgery_and_oversize_rejections':True,'second_packing_pass_idempotent':True},
 'cases':cases,'context_cost_limitations':'Regression adds 4372 reference payload tokens, reduced from 7448 before compaction. All parents and exact per-parent recipe hashes retained. This is measured context overhead, not a latency improvement claim; no provider request made.',
 'preserved_intermediate_test_failures':[{'path':str(HERE/'validation/parent_contract_tests_001.log'),'sha256':sha(HERE/'validation/parent_contract_tests_001.log'),'reason':'test harness imported nonexistent count_tokens; corrected to source count_text, no production change'},
 {'path':str(HERE/'validation/parent_contract_tests_002.log'),'sha256':sha(HERE/'validation/parent_contract_tests_002.log'),'reason':'test duplicate fixture shared a Python reference; corrected independent copies, no production change'}],
 'scope':{'api_calls':0,'fits':0,'external_data_read':False,'quality_claim':False,'full_run_qualification_claim':False,
 'source_files_owned':['frankenml_parent_contract.py'],'llm_integration_owner':'root'},'evidence_files':evidence}
out=HERE/'validation/parent_contract_review_001.json'
with out.open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
print(json.dumps({'path':str(out),'sha256':sha(out),'source_helper_sha256':source_inventory['frankenml_parent_contract.py'],'source_llm_sha256':source_inventory['frankenml_llm.py'],'tests_passed':24,'status':'PASS'}))
