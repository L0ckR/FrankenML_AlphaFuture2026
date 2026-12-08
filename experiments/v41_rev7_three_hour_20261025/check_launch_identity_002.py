from pathlib import Path
import datetime,hashlib,json,os
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent;P=OUT/'comparison_three_hour';TRACE=OUT/'live_tracing'
PLAN_SHA='543d9ca61466e0992255dcd7078672856d2e2037511f7978410c492fb140218d'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rec(p):return {'path':str(Path(p).resolve()),'sha256':sha(p)}
def proc(row):
 p=Path('/proc')/str(row['pid']); f=(p/'stat').read_text().rsplit(')',1)[1].split()
 return {'pid':row['pid'],'start_ticks':f[19],'state':f[0],'ppid':int(f[1]),'namespace':os.readlink(p/'ns/pid'),'cpu_affinity':sorted(os.sched_getaffinity(row['pid']))}
def main():
 if (TRACE/'fail_stop_intent.json').exists():print(json.dumps({'status':'STOP_RECORDED','path':str(TRACE/'fail_stop_intent.json')}));return
 if (P/'launch_failed.json').exists():print(json.dumps({'status':'LAUNCH_FAILED_RECORDED','path':str(P/'launch_failed.json')}));return
 paths=sorted(q for q in (P/'launch_records').glob('*.json') if not q.name.endswith(('.intent.json','.retired.json')))
 if not (P/'detached_launch_000.json').exists() or len(paths)<2:print(json.dumps({'status':'PENDING_REGISTRATIONS','runner_records':len(paths)}));return
 assert len(paths)==2 and sha(P/'comparison_plan.json')==PLAN_SHA
 plan=read(P/'comparison_plan.json');watch=read(TRACE/'registration.json');armed=read(TRACE/'armed.json');supervisor=read(P/'detached_launch_000.json');launch=read(P/'launch_started.json');intent=read(P/'launch_intent.json');probe_claim=read(P/'probe_dispatch_claimed.json')
 assert watch['protocol_sha256']==armed['protocol_sha256']==supervisor['plan_sha256']==launch['plan_sha256']==intent['plan_sha256']==probe_claim['plan_sha256']==PLAN_SHA
 assert watch['fail_stop_enabled'] is True and watch['poll_seconds']==2 and armed['armed'] is True
 assert all(plan['dependency_sha256'][p]==h==sha(p) for p,h in watch['source_sha256'].items())
 assert supervisor['attempt_count']==2 and supervisor['resume'] is False and supervisor['credentials_saved'] is False
 assert intent['automatic_retry'] is launch['automatic_retry'] is False and launch['outer_labels_read'] is False
 assert probe_claim['attempts']==1
 assert sha(launch['provider_probe']['path'])==launch['provider_probe']['sha256']=='bd8750eec9b670e8ce5e561baf817200e995218e6b270df8a4a1cb0b5f92cebc'
 host={'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'pid_namespace':os.readlink('/proc/self/ns/pid'),'pid1_comm':Path('/proc/1/comm').read_text().strip()}
 assert host==plan['host_namespace']==supervisor['host_namespace']
 assert watch['process']['boot_id']==host['boot_id'] and watch['process']['namespace']==host['pid_namespace']
 start=datetime.datetime.fromisoformat(read(plan['user_extension']['record']['path'])['extension_started_utc']).timestamp();cutoff=start+300
 identities=[]
 for role,row in [('watcher',watch['process']),('supervisor',supervisor['process'])]:
  current=proc(row);assert str(current['start_ticks'])==str(row['start_ticks']) and current['state']!='Z' and current['namespace']==host['pid_namespace']
  identities.append({'role':role,'expected':{k:row[k] for k in ('pid','start_ticks')},'observed':current})
 for path in paths:
  entry=read(path);assert entry['plan_sha256']==PLAN_SHA and entry['host_namespace']==host
  assert entry['job'] in plan['schedule']
  current=proc(entry['process']);assert str(current['start_ticks'])==str(entry['process']['start_ticks']) and current['state']!='Z' and current['namespace']==host['pid_namespace']
  assert current['ppid']==supervisor['process']['pid']
  assert datetime.datetime.fromisoformat(entry['started_utc']).timestamp()<=cutoff
  identities.append({'role':entry['job']['case'],'expected':entry['process'],'observed':current,'job':entry['job'],'registration':rec(path)})
 assert len({r['observed']['pid'] for r in identities})==4
 solutions=[]
 for entry in identities[2:]:
  pid=entry['expected']['pid']; children=(Path('/proc')/str(pid)/'task'/str(pid)/'children').read_text().split(); matched=[]
  for child in children:
   path=Path('/proc')/child
   try:tokens=[x.decode() for x in (path/'cmdline').read_bytes().split(b'\x00') if x]
   except FileNotFoundError:continue
   if 'solution.py' not in tokens:continue
   observed=proc({'pid':int(child)}); expected_work=P/'runs'/entry['job']['attempt_id']/'task'
   assert observed['ppid']==pid and observed['state']!='Z' and observed['namespace']==host['pid_namespace']
   assert observed['cpu_affinity']==entry['job']['cpus'] and Path(os.readlink(path/'cwd')).resolve()==expected_work.resolve()
   matched.append({'case':entry['role'],'process':observed,'workdir':str(expected_work.resolve()),'parent_runner':entry['expected']})
  assert len(matched)==1
  solutions.extend(matched)
 assert not set(solutions[0]['process']['cpu_affinity']) & set(solutions[1]['process']['cpu_affinity'])
 assert len({read(p)['job']['attempt_id'] for p in paths})==2
 assert not set(identities[2]['job']['cpus']) & set(identities[3]['job']['cpus'])
 # Re-read stop boundary after identity snapshot so a concurrent stop is not hidden.
 assert not (TRACE/'fail_stop_intent.json').exists() and not (P/'launch_failed.json').exists()
 report={'schema':'v41_rev7_independent_launch_identity_v1','status':'PASS_LAUNCH_IDENTITY','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'protocol':rec(P/'comparison_plan.json'),'candidate_sha256':plan['archives']['v41']['sha256'],'host':host,'identities':identities,'source_bound_watcher':rec(TRACE/'registration.json'),'supervisor_registration':rec(P/'detached_launch_000.json'),'launch_started':rec(P/'launch_started.json'),'launch_intent':rec(P/'launch_intent.json'),'probe_claim':rec(P/'probe_dispatch_claimed.json'),'provider_probe':launch['provider_probe'],'exactly_one_launch_registered':True,'two_runner_jobs_exact_schedule':True,'physical_solution_cpu_pools_disjoint':True,'solution_processes':solutions,'runner_affinity_scope':'Registered harness runners retain inherited 0-15 affinity; pinned attempt() launches each actual solution child through taskset onto the declared disjoint pool. Both actual solution affinities were checked.', 'superseded_observer_assumption':{'checker':rec(OUT/'check_launch_identity_001.py'),'issue':'The prior unpublished identity checker incorrectly required the harness wrapper itself to have the solution CPU affinity. Its assertion stopped before writing a proof; raw checker retained. Current source and actual solution-child affinities establish the correct boundary.','experiment_error':False},'all_registered_roots_alive_non_zombie':True,'all_runners_started_before_fixed_setup_cutoff':True,'no_failure_record_seen':True,'new_api_calls':0,'model_fits_by_reviewer':0,'signals':0,'external_data_read':False,'full_run_qualified':False,'scope':'Current process identity and launch registration snapshot only. Early real-LLM/fit/feedback and final qualification remain separate. No credentials or provider raw responses read or copied.','checker':rec(__file__)}
 target=OUT/'independent_launch_identity_verified_001.json'
 with target.open('x') as f:json.dump(report,f,indent=2,allow_nan=False)
 print(json.dumps({'status':report['status'],'report':rec(target),'identities':[{'role':r['role'],**r['expected']} for r in identities]}))
if __name__=='__main__':main()
