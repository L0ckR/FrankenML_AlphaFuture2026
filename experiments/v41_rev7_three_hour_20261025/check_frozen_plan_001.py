from pathlib import Path
import datetime,hashlib,importlib.util,json,os,sys,zipfile
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent;P=OUT/'comparison_three_hour/comparison_plan.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rec(p):return {'path':str(Path(p).resolve()),'sha256':sha(p)}
assert sha(P)=='543d9ca61466e0992255dcd7078672856d2e2037511f7978410c492fb140218d'
spec=importlib.util.spec_from_file_location('reviewed_frozen_rev7',ROOT/'scripts/run_v41_rev7_comparison.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
plan=read(P);assert all(plan.get(k)==v for k,v in r.design().items())
assert plan['model_revision']=='v41_rev13' and plan['orchestration_revision']=='v41_rev7'
assert plan['archives']['v41']['sha256']==r.CANDIDATE_SHA256=='6513fe4e2b78b95da0e7140be57b6092a535e871a7093eb5628eb6d8d91fe179'
archive=plan['archives']['v41'];assert sha(archive['path'])==archive['sha256']
with zipfile.ZipFile(archive['path']) as z:inventory={n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}
assert len(inventory)==58 and archive['source_files']==inventory
prior=read(r.check_file(plan['prior']));assert plan['dependency_sha256']==r.dependencies(prior,plan['qualifier'])
assert all(sha(p)==h for p,h in plan['dependency_sha256'].items())
assert plan['preparatory_validation']==rec(OUT/'prelaunch_checks.json') and plan['preparatory_validation']['sha256']=='efd19189abbe04c20bcbd2798338fe1a8e1a67dc5e9db17896d34a8786cbf25b'
assert plan['contracts_file']==rec(OUT/'preparation_002/contracts.json')
assert plan['contracts']==r.validate_contracts(r.check_file(plan['contracts_file']),plan['archives'],plan['cases'])
r.validate_preparation(read(r.check_file(plan['preparation'])),plan['archives'],plan['prior'],plan['runtime_seal'])
assert plan['qualifier']==r.qualifier_record(plan['qualifier']['path'],plan['qualifier']['sha256'],plan['archives'])
assert len(r.QUALIFIER_CHECKS)==19
assert plan['machine_budget_file']==rec(OUT/'machine_readiness_final.json') and plan['machine_budget']==read(OUT/'machine_readiness_final.json')
assert plan['user_extension']==r.validate_user_extension(r.check_file(plan['user_extension']['record']),archive,plan['machine_budget'])
assert plan['user_extension']['record']['sha256']=='c3b4b507683ddf3d59492c0b0e9315e098f3af793660e7522130cc87f0bbd7b1'
assert r.effective_deadline(plan)=='2026-10-25T18:17:49.516304+00:00'
assert plan['predecessor']==rec(r.SEMANTIC_PREDECESSOR_PLAN)
assert plan['runtime_seal']==prior['runtime_seal'] and sha(sys.executable)==plan['python_binary_sha256']
host={'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'pid_namespace':os.readlink('/proc/self/ns/pid'),'pid1_comm':Path('/proc/1/comm').read_text().strip()}
assert host==plan['host_namespace']==plan['machine_budget']['host_namespace']
assert r.can_dispatch(r.effective_deadline(plan))
assert all(not (P.parent/name).exists() for name in ('launch_started.json','detached_launch_000.json','probe_dispatch_claimed.json'))
value={'schema':'v41_rev7_independent_frozen_consistency_review_v1','status':'PASS_REVIEW','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'protocol':rec(P),'candidate':{k:archive[k] for k in ('path','sha256')},'runner':rec(ROOT/'scripts/run_v41_rev7_comparison.py'),'qualifier':rec(plan['qualifier']['path']),'authorization':plan['user_extension']['record'],'preparatory_validation':plan['preparatory_validation'],'contracts':plan['contracts_file'],'machine_readiness':plan['machine_budget_file'],'independent_final_review':rec(OUT/'independent_final_manifest_review_001.json'),'source_dependencies_verified':len(plan['dependency_sha256']),'host':host,'checks':{'exact58archive_and_full_19_qualifier_checks':True,'reviewed_source_manifest_frozen_exactly':True,'registered_prepare002_and_exact_partitions_bound':True,'one_wave_two_disjoint_pools_full10800_preserved':True,'parent_capability_singleton_semantic_latch_source_bound':True,'outerbarrier_selection_and_no_retry_resume_unchanged':True,'new_explicit_authorization_fixed_deadline_exact':True,'original_machine_clock_literal_unchanged':True,'setup_budget_still_available_no_extension':True,'no_actual_launch_or_probe_seen_at_check':True},'effective_deadline_utc':r.effective_deadline(plan),'latest_dispatch_cutoff_utc':'2026-10-25T15:12:49.516304+00:00','original_machine_started_utc':plan['machine_budget']['machine_started_utc'],'original_deadline_utc':plan['machine_budget']['deadline_utc'],'full_runtime_rehashed':False,'api_calls':0,'fits':0,'launches':0,'signals':0,'external_data_read':False,'scope':'Read-only consistency of root-frozen protocol against independently reviewed metadata and existing full runtime freeze proof. This does not arm a monitor, dispatch API, launch or qualify a completed run.','checker':rec(__file__)}
p=OUT/'independent_frozen_consistency_review_001.json'
with p.open('x') as f:json.dump(value,f,indent=2,allow_nan=False)
print(json.dumps(rec(p)))
