from pathlib import Path
import datetime,hashlib,json,os,importlib.util
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
EXPECTED={'candidate':'6513fe4e2b78b95da0e7140be57b6092a535e871a7093eb5628eb6d8d91fe179','runner':'dabbfcf6ef6f15c204589a15358be4a659d40cfad6e68bf73150e8321170b163','manifest':'efd19189abbe04c20bcbd2798338fe1a8e1a67dc5e9db17896d34a8786cbf25b','review':'ef02f8ea048b18c7c5900847c4cae57e9bc79888e63ea6eb3049fbd5ec86a7c1'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rec(p):return {'path':str(Path(p).resolve()),'sha256':sha(p)}
paths={'candidate':ROOT/'submissions/frankenml_solution_v41_rev13_parent_contract_candidate_flat.zip','runner':ROOT/'scripts/run_v41_rev7_comparison.py','manifest':OUT/'prelaunch_checks.json','review':OUT/'independent_final_manifest_review_001.json'}
assert all(sha(paths[k])==v for k,v in EXPECTED.items())
manifest=read(paths['manifest']);machine=read(OUT/'machine_readiness_final.json');review=read(paths['review'])
assert review['status']=='PASS_METADATA_PENDING_AUTHORIZATION' and manifest['candidate_sha256']==EXPECTED['candidate']
pins={}
for record in manifest['evidence_files']+machine['prerequisite_files']:
 p,h=record['path'],record['sha256'];assert p not in pins or pins[p]==h;pins[p]=h
assert all(sha(p)==h for p,h in pins.items())
host={'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'pid_namespace':os.readlink('/proc/self/ns/pid'),'pid1_comm':Path('/proc/1/comm').read_text().strip()}
assert host==machine['host_namespace']=={'boot_id':'2e60b163-1e6e-4ab9-8cb2-66b9e2d21961','pid_namespace':'pid:[4026532217]','pid1_comm':'systemd'}
identities=machine['registered_processes'];assert len(identities)==354
observations=[]
for expected in identities:
 p=Path('/proc')/str(expected['pid'])/'stat'
 try:
  fields=p.read_text().rsplit(')',1)[1].split();seen={'pid':expected['pid'],'start_ticks':fields[19],'state':fields[0]}
 except FileNotFoundError:seen=None
 alive=seen is not None and str(seen['start_ticks'])==str(expected['start_ticks'])
 assert not alive,expected
 observations.append({'expected':expected,'observed':seen,'exact_identity_alive':False})
absence={name:not (OUT/name).exists() for name in ('user_extension_authorization.json','comparison_three_hour/comparison_plan.json','comparison_three_hour/launch_intent.json','comparison_three_hour/launch_started.json','comparison_three_hour/detached_launch_000.json','live_tracing/registration.json')}
auth_path=OUT/'user_extension_authorization.json'
assert sha(auth_path)=='c3b4b507683ddf3d59492c0b0e9315e098f3af793660e7522130cc87f0bbd7b1'
auth=read(auth_path)
spec=importlib.util.spec_from_file_location('reviewed_runner_authorization',paths['runner']);runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
extension=runner.validate_user_extension(auth_path,{'sha256':EXPECTED['candidate']},machine)
assert auth['user_quote']=='Запустить rev13 на полные 3 часа'
assert auth['current_prelaunch_validation']==rec(paths['manifest']) and auth['independent_final_review']==rec(paths['review'])
assert auth['real_training_validated_before_record']==manifest['fresh_execution_contract']
assert auth['extension_deadline_utc']=='2026-10-25T18:17:49.516304+00:00'
assert auth['setup_seconds']==300
assert all(v for k,v in absence.items() if k not in {'user_extension_authorization.json','comparison_three_hour/comparison_plan.json'}),absence
value={'schema':'v41_rev7_independent_authorization_review_v1','status':'PASS','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'bindings':{k:rec(p) for k,p in paths.items()},'machine_readiness':rec(OUT/'machine_readiness_final.json'),'checked_unique_pins':len(pins),'host':host,'registered_retired_identities':len(identities),'observations':observations,'current_presence_checks':absence,'authorization':rec(auth_path),'validated_extension':extension,'first_pre_authorization_snapshot_not_published':{'reason':'Root created the authorized record concurrently before the first absence assertion. No experiment failure or unauthorized action is inferred.','checker':rec(OUT/'check_pre_authorization_001.py'),'prior_assertion':'Expected authorization absence; observed it present while other launch/registration paths were absent.'},'original_machine_started_utc':machine['machine_started_utc'],'original_deadline_utc':machine['deadline_utc'],'runtime_tree_not_rehashed_in_this_snapshot':True,'api_calls':0,'model_fits':0,'signals':0,'launches':0,'external_evaluation_performed':False,'source_edits':False,'new_deadline_created':False,'scope':'Independent authorization/source/prelaunch and registered-process snapshot. One fixed user-authorized wave is bound to exact candidate and output directory, preserving historical clocks. Root owns freeze and the single launch. Existing pinned files verified by digest only; no labels or predictions parsed.','checker':rec(__file__)}
p=OUT/'independent_authorization_review_001.json'
with p.open('x') as f:json.dump(value,f,indent=2,allow_nan=False)
print(json.dumps({'snapshot':rec(p),'retired':len(identities),'pins':len(pins)}))
