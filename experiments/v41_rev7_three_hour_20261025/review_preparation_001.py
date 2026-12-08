from pathlib import Path
import datetime,hashlib,importlib.util,json,os,zipfile
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent;PREP=OUT/'preparation_001'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rec(p):return {'path':str(Path(p).resolve()),'sha256':sha(p)}
def checked(r):assert sha(r['path'])==r['sha256'];return read(r['path'])
spec=importlib.util.spec_from_file_location('reviewed_rev7_runner',ROOT/'scripts/run_v41_rev7_comparison.py')
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
archive_path=ROOT/'submissions/frankenml_solution_v41_rev13_parent_contract_candidate_flat.zip'
assert sha(archive_path)==r.CANDIDATE_SHA256
with zipfile.ZipFile(archive_path) as z:
 names=z.namelist();assert len(names)==len(set(names))==58 and all(Path(n).name==n and n.endswith('.py') for n in names)
 inventory={n:hashlib.sha256(z.read(n)).hexdigest() for n in names}
archive={**rec(archive_path),'source_files':inventory};started=read(PREP/'started.json');contracts=read(PREP/'contracts.json')
assert started['archives']=={'v41':archive} and started['models_fitted']==started['provider_calls']==0 and started['outer_labels_read'] is False
assert all(sha(PREP/'source/v41'/n)==h for n,h in inventory.items())
prior=checked(started['prior']);r.validate_contracts(PREP/'contracts.json',{'v41':archive},prior['cases'])
predecessor=r.semantic_predecessor_plan();r.validate_preparation(started,{'v41':archive},predecessor['prior'],predecessor['runtime_seal'])
keys=('train_indices','valid_indices','confirmation_indices','excluded_indices');rows=[];evidence=[rec(__file__),rec(PREP/'started.json'),rec(PREP/'contracts.json'),rec(archive_path),rec(ROOT/'scripts/run_v41_rev7_comparison.py'),rec(ROOT/'scripts/prepare_v26_constructor.py')]
for key,record in contracts.items():
 c=checked(record);s=checked({k:c['common_split'][k] for k in ('path','sha256')});case=c['case']
 v30path=ROOT/'experiments/v30_rev1_hourly_20261024/preparation/contracts/v30_rev1'/case/'split.json'
 rev6path=ROOT/'experiments/v41_rev6_three_hour_20261025/preparation_001/contracts/s20261028/v41'/case/'split.json'
 a,b=read(v30path),read(rev6path)
 assert all(s[k]==a[k]==b[k] for k in (*keys,'seed','source_train_sha256'))
 assert c['models_fitted']==c['provider_calls']==0 and c['outer_labels_read'] is False and c['network_blocked'] is True and c['credential_free'] is True
 rows.append({'case':case,'constructor':record,'split':{k:c['common_split'][k] for k in ('path','sha256')},'v30_reference':rec(v30path),'rev6_reference':rec(rev6path),'seed':s['seed'],'source_train_sha256':s['source_train_sha256'],'partition_counts':{k:len(s[k]) for k in keys},'all_four_arrays_exact_v30_and_rev6':True,'credential_free':True,'network_blocked':True,'model_fits':0,'api_calls':0})
 evidence += [record,{k:c['common_split'][k] for k in ('path','sha256')},rec(v30path),rec(rev6path)]
report={'schema':'v41_rev7_independent_preparation_review_v1','status':'INCOMPLETE_PROCESS_PROVENANCE','constructor_contract_status':'PASS','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'candidate_sha256':r.CANDIDATE_SHA256,'source_sha256':inventory,'started':rec(PREP/'started.json'),'contracts':rec(PREP/'contracts.json'),'retirement':None,'cases':rows,
 'checks':{'exact_archive_58_and_prepared_sources':True,'constructor_scope_zero_fits_and_api':True,'exact_task_metadata_configuration_and_seed':True,'all_four_partitions_exact_v30_and_frozen_rev6':True,'original_clock_and_deadline_unmodified':True},
 'process_provenance':{'status':'INCOMPLETE','registered_full_identities_available':False,'reason':'The original prepare001 execution used subprocess.run without persisting the actor/constructor/descendant PID and start_ticks registration. The parent reported exec session29063 exited0, but that is not a complete registered identity proof. No missing identities are inferred.','parent_reported_exec_session':29063,'parent_reported_exit_code':0,'exact_identity_retirement_verified':False,'identities':None,'remaining':None},
 'host_observer':{'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'namespace':os.readlink('/proc/self/ns/pid'),'pid1_comm':Path('/proc/1/comm').read_text().strip()},
 'full_run_launch_ready':False,'api_calls':0,'model_fits':0,'external_data_read':False,'raw_receipts_modified':False,'scope':'Read-only exact source and constructor metadata/partition validation. This receipt is intentionally ineligible for a complete prelaunch manifest because process provenance was not recorded. A separately registered preparation is required; original prepare001 records remain immutable.','evidence_files':evidence}
p=OUT/'preparation_review_001.json'
with p.open('x') as f:json.dump(report,f,indent=2,ensure_ascii=False,allow_nan=False)
print(json.dumps(rec(p)))
