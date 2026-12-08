from pathlib import Path
import ast,datetime,hashlib,json,os
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rec(p):return {'path':str(Path(p).resolve()),'sha256':sha(p)}
def check(r):assert sha(r['path'])==r['sha256'];return read(r['path']) if str(r['path']).endswith('.json') else None
contract_path=OUT/'orchestration_draft_validation_001.json';contract=read(contract_path)
assert contract['status']=='PASS' and contract['tests_passed']==79 and contract['tests_failed']==0
assert all(sha(p)==h for p,h in contract['source_sha256'].items())
for k in ('archive','qualifier','test_log','executed_helper','frozen_monitor_component','test_harness_incident'):check(contract[k])
for r in contract['bounded_current_stage_pins'].values():check(r)
blueprint_path=OUT/'launch_blueprint_001.json';blueprint=read(blueprint_path)
assert blueprint['status']=='PENDING_USER_DECISION_AND_PRELAUNCH_GATES'
assert blueprint['new_deadline'] is blueprint['authorization_record'] is blueprint['frozen_protocol'] is None
for p in (OUT/'user_extension_authorization.json',OUT/'comparison_three_hour/comparison_plan.json',OUT/'live_tracing/registration.json'):
 assert not p.exists(),str(p)
assert blueprint['original_machine_started_utc']=='2026-10-24T14:49:15.232960+00:00'
assert blueprint['original_deadline_utc']=='2026-10-25T02:49:15.232960+00:00'
old=ROOT/'scripts/run_v41_rev6_comparison.py';new=ROOT/'scripts/run_v41_rev7_comparison.py'
def asts(p):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef)}
a,b=asts(old),asts(new)
unchanged=['completed','promotion','evaluate','attempt','suite','launch','wait_batch','retire_tree','terminal','dispatch_batches']
assert all(a[n]==b[n] for n in unchanged)
prior=read(ROOT/'experiments/v41_rev6_three_hour_20261025/comparison_three_hour/comparison_plan.json')
assert all(sha(p)==h for p,h in prior['dependency_sha256'].items())
retirement_path=ROOT/'experiments/v41_rev6_three_hour_20261025/independent_cancellation_identity_verified_001.json'
retirement=read(retirement_path)
actual_retirement_path=Path(contract['bounded_current_stage_pins']['fresh_execution_retirement']['path'])
actual=read(actual_retirement_path)
rows=[r['expected'] for r in retirement['observations']]+actual['identities']
assert len(retirement['observations'])==59 and len(actual['identities'])==8
host={'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'namespace':os.readlink('/proc/self/ns/pid'),'pid1_comm':Path('/proc/1/comm').read_text().strip()}
assert host=={'boot_id':'2e60b163-1e6e-4ab9-8cb2-66b9e2d21961','namespace':'pid:[4026532217]','pid1_comm':'systemd'}
observations=[]
for row in rows:
 assert row['boot_id']==host['boot_id'] and row['namespace']==host['namespace']
 p=Path('/proc')/str(row['pid'])/'stat'
 try:
  f=p.read_text().rsplit(')',1)[1].split();seen={'pid':row['pid'],'start_ticks':f[19],'state':f[0]}
 except FileNotFoundError:seen=None
 alive=seen is not None and str(seen['start_ticks'])==str(row['start_ticks'])
 assert not alive,row
 observations.append({'expected':row,'exact_identity_alive':False,'observed':seen})
log=OUT/'independent_orchestration_tests_001.log';text=log.read_text()
assert 'Ran 30 tests' in text and '\nOK\n' in text and '"failures": 0, "errors": 0' in text
summary=read(contract['bounded_current_stage_pins']['fresh_execution_contract']['path'])
assert summary['quality_diagnostics']['all_window_nonworse_predicate'] is False
report={'schema':'v41_rev7_independent_orchestration_review_v1','status':'PASS_REVIEW','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'candidate_sha256':contract['candidate_sha256'],'source_sha256':contract['source_sha256'],'qualifier':contract['qualifier'],
 'reviewed_metadata_contract':rec(contract_path),'reviewed_blueprint':rec(blueprint_path),'reviewed_owner_tests_passed':79,'independent_tests_passed':30,'independent_tests_failed':0,
 'independent_test_log':rec(log),'independent_test_helper':rec(OUT/'run_independent_orchestration_tests_001.py'),
 'checks':{'exact_archive_58_and_qualifier_19_guards_preserved':True,'source_bound_parent_and_singleton_receipts_before_fit':True,'pending_append_boundary_not_false_failure':True,'received_semantic_failure_latch_stops_not_healthy_proof':True,'semantic_marker_tied_to_exact_successful_response':True,'normal_duplicate_queue_budget_quality_not_new_semantic_failure':True,'safe_export_does_not_expose_error_or_response_content':True,'owned_pidfd_stop_execution_logic_unchanged':True,'outer_barrier_and_promotion_selection_ast_unchanged':True,'cancelled_rev6_identity_and_predecessor_closure_required':True,'fresh_stage_pins_exact_actual_six_fits_two_refits_four_calls':True,'first_window_quality_failure_preserved':True,'no_authorization_new_deadline_or_frozen_protocol_created':True},
 'unchanged_runner_ast_functions':unchanged,'previous_frozen_dependency_files_verified':len(prior['dependency_sha256']),
 'host':host,'retirement_checks':{'cancelled_rev6':59,'fresh_validation':8,'all_exact_identities_retired':True,'observations':observations,'cancelled_evidence':rec(retirement_path),'validation_evidence':rec(actual_retirement_path)},
 'findings':[],'scope':'Independent source/metadata draft review, not final prelaunch readiness, successful full-run qualification, or evidence of quality improvement. Constructors, union machine manifest, user decision, authorization, runtime closure, freeze and launch remain pending per blueprint.',
 'api_calls':0,'model_fits':0,'signals':0,'launches':0,'external_data_read':False,'quality_claim':False,'full_run_ready':False,
 'evidence_files':[rec(contract_path),rec(blueprint_path),rec(log),rec(OUT/'run_independent_orchestration_tests_001.py'),rec(__file__),rec(retirement_path),rec(actual_retirement_path),contract['archive'],contract['qualifier'],*contract['bounded_current_stage_pins'].values()]}
p=OUT/'independent_orchestration_review_001.json'
with p.open('x') as f:json.dump(report,f,indent=2,ensure_ascii=False,allow_nan=False)
print(json.dumps(rec(p)))
