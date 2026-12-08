from pathlib import Path
import datetime,hashlib,importlib.util,json,os,zipfile
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent;PREP=OUT/'preparation_002';REG=OUT/'prepare_registered_002'
KEYS=('pid','start_ticks','boot_id','namespace')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rec(p):return {'path':str(Path(p).resolve()),'sha256':sha(p)}
def checked(r):assert sha(r['path'])==r['sha256'];return read(r['path']) if str(r['path']).endswith('.json') else None
def main():
 if not (REG/'execution_completed.json').exists():print(json.dumps({'status':'PENDING_EXECUTION_COMPLETION'}));return
 execution=read(REG/'execution_completed.json');actor=read(REG/'actor_started.json');child=read(REG/'child_registered.json');grant=read(REG/'permission_to_execute.json')
 assert execution['schema']=='v41_rev7_registered_prepare_execution_v1' and execution['status']=='PASS'
 assert execution['child_returncode']==0 and execution['remaining_owned_children']==[] and execution['error_type'] is None
 assert execution['models_fitted']==execution['provider_calls']==0 and execution['credentials_passed'] is False and execution['external_data_read'] is False
 assert execution['no_automatic_retry'] is True and execution['full_run_authorized'] is False
 assert execution['wrapper_actor_retirement_requires_independent_check'] is True
 assert actor['original_experiment_clock_modified'] is False and actor['full_run_authorized'] is False
 for obj in (execution,actor):
  for k in ('wrapper','runner'):checked(obj[k])
 checked(actor['candidate']);checked(actor['safety'])
 assert execution['wrapper']==actor['wrapper'] and execution['runner']==actor['runner']
 assert execution['actor_started']==child['actor_started']==rec(REG/'actor_started.json')
 assert execution['actor']==actor['actor'] and execution['output']==actor['output']==str(PREP)
 assert grant['child']==child['child'] and grant['registration']==rec(REG/'child_registered.json')
 assert actor['created_epoch']<=child['registered_epoch']<=execution['finished_epoch']<=actor['absolute_preparation_deadline_epoch']
 observed_raw=(REG/'observed_identities.jsonl').read_bytes();assert observed_raw.endswith(b'\n')
 observed=[json.loads(line) for line in observed_raw.splitlines()]
 def key(row):assert set(row)==set(KEYS);return tuple(row[k] for k in KEYS)
 owned=execution['owned_identities'];registered=[actor['actor'],*owned]
 assert len({key(row) for row in owned})==len(owned)
 assert {key(row['identity']) for row in observed}=={key(row) for row in owned}
 assert key(child['child']) in {key(row) for row in owned}
 assert len({key(row) for row in registered})==len(registered)
 host={'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'pid_namespace':os.readlink('/proc/self/ns/pid'),'pid1_comm':Path('/proc/1/comm').read_text().strip()}
 assert host==actor['host_namespace']=={'boot_id':'2e60b163-1e6e-4ab9-8cb2-66b9e2d21961','pid_namespace':'pid:[4026532217]','pid1_comm':'systemd'}
 observations=[];remaining=[]
 for row in registered:
  assert row['boot_id']==host['boot_id'] and row['namespace']==host['pid_namespace']
  try:
   fields=(Path('/proc')/str(row['pid'])/'stat').read_text().rsplit(')',1)[1].split();current={'pid':row['pid'],'start_ticks':fields[19],'state':fields[0]}
  except FileNotFoundError:current=None
  alive=current is not None and str(current['start_ticks'])==str(row['start_ticks'])
  if alive:remaining.append(row)
  observations.append({'expected':row,'observed':current,'exact_identity_alive':alive})
 if remaining:print(json.dumps({'status':'PENDING_REGISTERED_PROCESS_EXIT','remaining_pids':[x['pid'] for x in remaining]}));return
 spec=importlib.util.spec_from_file_location('reviewed_rev7_runner',ROOT/'scripts/run_v41_rev7_comparison.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
 archive_path=Path(actor['candidate']['path']);assert sha(archive_path)==r.CANDIDATE_SHA256==execution['candidate_sha256']
 with zipfile.ZipFile(archive_path) as z:
  names=z.namelist();assert len(names)==len(set(names))==58 and all(Path(n).name==n and n.endswith('.py') for n in names)
  inventory={n:hashlib.sha256(z.read(n)).hexdigest() for n in names}
 archive={**rec(archive_path),'source_files':inventory};started=read(PREP/'started.json');contracts=read(PREP/'contracts.json')
 assert execution['started']==rec(PREP/'started.json') and execution['contracts']==rec(PREP/'contracts.json')
 assert datetime.datetime.fromisoformat(started['created_utc']).timestamp()>=child['registered_epoch']
 assert started['archives']=={'v41':archive} and started['models_fitted']==started['provider_calls']==0 and started['outer_labels_read'] is False
 assert all(sha(PREP/'source/v41'/n)==h for n,h in inventory.items())
 prior=checked(started['prior']);r.validate_contracts(PREP/'contracts.json',{'v41':archive},prior['cases'])
 predecessor=r.semantic_predecessor_plan();r.validate_preparation(started,{'v41':archive},predecessor['prior'],predecessor['runtime_seal'])
 keys=('train_indices','valid_indices','confirmation_indices','excluded_indices');rows=[]
 registry_records=[rec(REG/n) for n in ('actor_started.json','child_registered.json','permission_to_execute.json','observed_identities.jsonl','execution_completed.json')]
 evidence=[rec(__file__),rec(PREP/'started.json'),rec(PREP/'contracts.json'),rec(archive_path),rec(ROOT/'scripts/run_v41_rev7_comparison.py'),rec(ROOT/'scripts/prepare_v26_constructor.py'),actor['wrapper'],actor['safety'],*registry_records]
 for name,record in contracts.items():
  c=checked(record);s=checked({k:c['common_split'][k] for k in ('path','sha256')});case=c['case']
  refs=[ROOT/'experiments/v30_rev1_hourly_20261024/preparation/contracts/v30_rev1'/case/'split.json',ROOT/'experiments/v41_rev6_three_hour_20261025/preparation_001/contracts/s20261028/v41'/case/'split.json',OUT/'preparation_001/contracts/s20261028/v41'/case/'split.json']
  for p in refs:
   ref=read(p);assert all(s[k]==ref[k] for k in (*keys,'seed','source_train_sha256'))
  assert c['models_fitted']==c['provider_calls']==0 and c['outer_labels_read'] is False and c['network_blocked'] is True and c['credential_free'] is True
  rows.append({'case':case,'constructor':record,'split':{k:c['common_split'][k] for k in ('path','sha256')},'reference_splits':[rec(p) for p in refs],'seed':s['seed'],'source_train_sha256':s['source_train_sha256'],'partition_counts':{k:len(s[k]) for k in keys},'all_four_arrays_exact_v30_rev6_and_prepare001':True,'credential_free':True,'network_blocked':True,'model_fits':0,'api_calls':0})
  evidence += [record,{k:c['common_split'][k] for k in ('path','sha256')},*[rec(p) for p in refs]]
 retirement={'schema':'v41_rev7_constructor_retirement_v1','status':'PASS','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'candidate_sha256':r.CANDIDATE_SHA256,'registered_execution':rec(REG/'execution_completed.json'),'actor_started':rec(REG/'actor_started.json'),'identities':registered,'identity_count':len(registered),'host_namespace':host,'observations':observations,'remaining':[],'no_owned_validation_workers_remaining':True,'original_task_processes_modified':False,'registered_and_observed_identity_coverage_exact':True,'scope':'All persisted wrapper actor, durably registered runner child, and observed owned descendant identities are absent on the matching host. No inference about unrecorded past processes.','api_calls':0,'model_fits':0,'signals':0,'external_data_read':False,'evidence_files':registry_records+[rec(__file__),actor['wrapper'],actor['safety']]}
 retirepath=OUT/'constructor_retirement_002.json'
 with retirepath.open('x') as f:json.dump(retirement,f,indent=2,ensure_ascii=False,allow_nan=False)
 report={'schema':'v41_rev7_independent_preparation_review_v1','status':'PASS','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'candidate_sha256':r.CANDIDATE_SHA256,'source_sha256':inventory,'started':rec(PREP/'started.json'),'contracts':rec(PREP/'contracts.json'),'retirement':rec(retirepath),'registered_execution':rec(REG/'execution_completed.json'),'cases':rows,'checks':{'exact_archive_58_and_prepared_sources':True,'constructor_scope_zero_fits_and_api':True,'exact_task_metadata_configuration_and_seed':True,'all_four_partitions_exact_v30_rev6_and_prepare001':True,'durable_registration_before_child_execute':True,'all_registered_actor_child_observed_descendant_identities_retired':True,'original_clock_and_deadline_unmodified':True},'process_provenance':'COMPLETE_FOR_REGISTERED_AND_OBSERVED_IDENTITIES','historical_incomplete_preparation':rec(OUT/'preparation_review_001.json'),'historical_incomplete_status_not_rewritten':True,'full_run_launch_ready':False,'api_calls':0,'model_fits':0,'external_data_read':False,'raw_receipts_modified':False,'scope':'Exact constructor/source/partition and host retirement review only. No full-run authorization, frozen protocol, new deadline, API, fits or launch. Prior prepare001 incomplete provenance remains historical.','evidence_files':evidence+[rec(retirepath),rec(OUT/'preparation_review_001.json')]}
 p=OUT/'preparation_review_002.json'
 with p.open('x') as f:json.dump(report,f,indent=2,ensure_ascii=False,allow_nan=False)
 print(json.dumps({'status':'PASS','review':rec(p),'retirement':rec(retirepath),'identities':len(registered)}))
if __name__=='__main__':main()
