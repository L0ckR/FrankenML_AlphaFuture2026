from pathlib import Path
import datetime,hashlib,json,os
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
assert all(absence.values()),absence
value={'schema':'v41_rev7_independent_pre_authorization_snapshot_v1','status':'PASS','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'bindings':{k:rec(p) for k,p in paths.items()},'machine_readiness':rec(OUT/'machine_readiness_final.json'),'checked_unique_pins':len(pins),'host':host,'registered_retired_identities':len(identities),'observations':observations,'absence_checks':absence,'original_machine_started_utc':machine['machine_started_utc'],'original_deadline_utc':machine['deadline_utc'],'runtime_tree_not_rehashed_in_this_snapshot':True,'api_calls':0,'model_fits':0,'signals':0,'launches':0,'external_evaluation_performed':False,'source_edits':False,'new_deadline_created':False,'scope':'Pre-authorization metadata and exact registered-process snapshot. Root owns forthcoming authorization, freeze and the single launch; this receipt creates none. Existing pinned files verified by digest only; no labels or predictions parsed.','checker':rec(__file__)}
p=OUT/'independent_pre_authorization_snapshot_001.json'
with p.open('x') as f:json.dump(value,f,indent=2,allow_nan=False)
print(json.dumps({'snapshot':rec(p),'retired':len(identities),'pins':len(pins)}))
