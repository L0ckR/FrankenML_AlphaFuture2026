#!/usr/bin/env python3
"""One source-bound manual reproduction per task, after the existing V36 run.
No API calls, outer scoring before all four terminals, retries, or V36 changes.
"""
from __future__ import annotations
import argparse,datetime,hashlib,importlib.util,json,os,pathlib,signal,subprocess,sys,time
ROOT=pathlib.Path(__file__).resolve().parents[2]
HERE=pathlib.Path(__file__).resolve().parent
CPU_PY='/home/lockr/.cache/frankenml_v29_validation_runtime_20261023/bin/python'
GPU_PY='/home/lockr/.cache/frankenml_manual_gpu_runtime_20261024/bin/python'
V36_RUNNER=ROOT/'scripts/run_v36_comparison.py'
V36_RUNNER_SHA='a0ccdad7cba297e22416b6480f329bdcdd835f8c5c3aa6ddd5f37772d88c9f44'
V36_PLAN=ROOT/'experiments/v36_three_hour_20261024/comparison_three_hour/comparison_plan.json'
V36_PLAN_SHA='cf148c4a4ace943ae42d8c608c5aa75e8c17767a7fe9540f5530f1b2f1c30d7c'
DEADLINE='2026-10-25T02:49:15.232960+00:00'
CASES=('original_regression','original_classification_shift')
CASE_BUDGETS={'original_regression':3300,'original_classification_shift':10800}
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text())
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write_new(p,v):
 p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def require(ok,msg):
 if not ok:raise RuntimeError(msg)
def identity(pid):
 p=pathlib.Path('/proc')/str(pid)
 try:
  s=(p/'stat').read_text().rsplit(')',1)[1].split()
  return {'pid':pid,'start_ticks':s[19],'boot_id':pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'namespace':str((p/'ns/pid').readlink())}
 except (FileNotFoundError,ProcessLookupError):return None
def alive(v):return bool(v) and identity(v['pid'])==v
def clean_env():
 e={k:v for k,v in os.environ.items() if k in ['PATH','HOME','LANG','LC_ALL','TMPDIR','LD_LIBRARY_PATH']}
 e.update(PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',MKL_NUM_THREADS='8',NUMEXPR_NUM_THREADS='8',CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
 return e
def v36_barrier(full=True):
 require(sha(V36_RUNNER)==V36_RUNNER_SHA and sha(V36_PLAN)==V36_PLAN_SHA,'V36 source or plan changed')
 root=V36_PLAN.parent
 if not (root/'all_phase_completed.json').exists():return {'ready':False,'reason':'V36 terminals pending'}
 regs=[read(root/'detached_launch_000.json')]+[read(p) for p in (root/'launch_records').glob('*.json') if '.intent.' not in p.name]
 for r in regs:
  p=r['process'];ident=identity(p['pid'])
  if ident and ident['start_ticks']==str(p['start_ticks']):return {'ready':False,'reason':'V36 registered process active'}
 spec=importlib.util.spec_from_file_location('_repro_v36_frozen',V36_RUNNER);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 plan,old,base=m.verify(V36_PLAN,full_runtime=full);out=m.completed(V36_PLAN,plan,old,base)
 return {'ready':True,'plan_sha256':V36_PLAN_SHA,'receipts':{k:v['receipt_sha256'] for k,v in out.items()}}
def verify(plan_path):
 p=read(plan_path)
 if (HERE/'launch_intent.json').exists():require(read(HERE/'launch_intent.json')['plan_sha256']==sha(plan_path),'Plan changed after launch intent')
 require(p['v36_plan_sha256']==V36_PLAN_SHA and p['deadline_utc']==DEADLINE,'Unexpected protocol anchor')
 require(p['cases_order']==list(CASES) and p['attempt_count']==2,'Unexpected jobs')
 require({case:p['jobs'][case]['seconds'] for case in CASES}==CASE_BUDGETS,'Unexpected case budgets')
 for name,digest in p['files'].items():require(sha(name)==digest,'Sealed reproduction file changed: '+name)
 require(sha(GPU_PY)==p['gpu_python_sha256'],'GPU interpreter changed')
 require(identity(os.getpid())['namespace']==p['host_namespace']['namespace'] and identity(os.getpid())['boot_id']==p['host_namespace']['boot_id'],'Wrong host namespace/boot')
 return p
def descendants(pid):
 import psutil
 try:return [pid]+[p.pid for p in psutil.Process(pid).children(recursive=True)]
 except psutil.NoSuchProcess:return []
def retire(known):
 # Freeze already owned processes before refreshing descendants. Otherwise a
 # worker spawned since the last sampled snapshot can survive coordinator exit.
 for _ in range(4):
  before=set(known)
  for v in list(known.values()):
   if alive(v):
    try:os.kill(v['pid'],signal.SIGSTOP)
    except ProcessLookupError:pass
  for v in list(known.values()):
   if alive(v):
    for pid in descendants(v['pid']):
     child=identity(pid)
     if child is not None:
      known[pid]=child
      if alive(child):
       try:os.kill(pid,signal.SIGSTOP)
       except ProcessLookupError:pass
  if set(known)==before:break
 for v in list(known.values()):
  if alive(v):
   try:os.kill(v['pid'],signal.SIGTERM);os.kill(v['pid'],signal.SIGCONT)
   except ProcessLookupError:pass
 for _ in range(20):
  if not any(alive(v) for v in known.values()):break
  time.sleep(.1)
 for v in known.values():
  if alive(v):
   try:os.kill(v['pid'],signal.SIGKILL)
   except ProcessLookupError:pass
 for _ in range(20):
  if not any(alive(v) for v in known.values()):break
  time.sleep(.1)
def verify_gpu_runtime(plan):
 seal_path=ROOT/'experiments/manual_gpu_20261024/runtime_seal.json'
 require(sha(seal_path)==plan['files'][str(seal_path)],'GPU runtime seal changed')
 seal=read(seal_path);base=pathlib.Path(seal['base_venv']).resolve();count=0
 require(base==pathlib.Path(GPU_PY).parent.parent.resolve(),'GPU runtime root differs')
 for relative,digest in seal['files'].items():
  path=base/relative
  require(not pathlib.Path(relative).is_absolute() and '..' not in pathlib.Path(relative).parts,'Unsafe runtime seal path')
  require(sha(path)==digest,'GPU runtime file changed: '+relative);count+=1
 return {'verified_utc':now(),'seal_sha256':sha(seal_path),'declared_files_verified':count,
         'scope':'Every declared file hashed; unlisted pycache files are not part of this seal'}
def prepare(_args):
 require(not (HERE/'study_plan.json').exists(),'Plan already exists')
 for adapter in ['regression/run_reproduction.py','classification/reproduce.py']:require((HERE/adapter).exists(),'Missing adapter: '+adapter)
 v=read(V36_PLAN);jobs={};files={}
 for case in CASES:
  c=v['cases'][case];path=pathlib.Path(c['path']);split=pathlib.Path(v['contracts']['s20261028/v36/'+case]['path']).with_name('split.json')
  request={'train_csv':str(path/'data/train.csv'),'test_features_csv':str(path/'data/test.csv'),'split_json':str(split),'target':c['metadata']['target'],'id_columns':c['metadata']['id_columns'],'time_column':c['metadata'].get('time_column'),'execution_device':'cuda','v36_protocol':str(V36_PLAN),'expected_sha256':{}}
  for key in ['train_csv','test_features_csv','split_json']:request['expected_sha256'][key]=sha(request[key]);files[request[key]]=sha(request[key])
  request.update(expected_train_sha256=request['expected_sha256']['train_csv'],expected_split_sha256=request['expected_sha256']['split_json'],expected_test_features_sha256=request['expected_sha256']['test_features_csv'])
  req=HERE/'requests'/(case+'.json');write_new(req,request);files[str(req)]=sha(req)
  script=HERE/('regression/run_reproduction.py' if case==CASES[0] else 'classification/reproduce.py');require(script.exists(),'Missing adapter')
  jobs[case]={'script':str(script),'request':str(req),'seconds':CASE_BUDGETS[case],'threads':8,'seed':20261028,'cpu_pool':list(range(8)),'evaluator_path':c['evaluator_path'],'evaluator_sha256':c['evaluator_sha256'],'test_sha256':c['input_sha256']['data/test.csv']}
 for sub in ['regression','classification']:
  for f in (HERE/sub).rglob('*'):
   if f.is_file() and '__pycache__' not in f.parts and f.suffix not in ['.pyc','.npy','.pkl']:files[str(f.resolve())]=sha(f)
 files[str(pathlib.Path(__file__).resolve())]=sha(__file__)
 for f in [V36_RUNNER,V36_PLAN,ROOT/'experiments/manual_gpu_20261024/runtime_seal.json']:files[str(f)]=sha(f)
 plan={'schema_version':1,'created_utc':now(),'purpose':'faithful_published_method_adaptations_on_exact_V36_partitions','v36_plan_sha256':V36_PLAN_SHA,'attempt_count':2,'cases_order':list(CASES),'jobs':jobs,'files':files,'gpu_python':GPU_PY,'gpu_python_sha256':sha(GPU_PY),'host_namespace':{k:identity(os.getpid())[k] for k in ['namespace','boot_id']},'machine_started_utc':v['machine_budget']['machine_started_utc'],'deadline_utc':DEADLINE,'per_case_seconds':dict(CASE_BUDGETS),'outer_grace_seconds':30,'memory_limit_mib':24576,'minimum_available_mib':8192,'concurrency':1,'start_gate':'V36 two terminals and all registered processes retired; exact completed()','no_retry':True,'no_resume':True,'no_api':True,'outer_barrier':'2 V36 plus 2 new manual terminal receipts; all registered processes retired','same_internal_partitions_as_v36':True,'compute_equal_to_agent':False,'selection':'Source recipes fixed before execution; classification dev choice locked before one confirmation; regression equal source four-family vote requires every full refit','sota_claim':'Not established by incomparable original benchmarks; only same-split development comparison is possible','outer_results_read_for_design':False}
 write_new(HERE/'study_plan.json',plan);print(json.dumps({'plan':str(HERE/'study_plan.json'),'sha256':sha(HERE/'study_plan.json')}))
def launch(args):
 p=verify(args.plan);require(not any((HERE/name).exists() for name in ['launch_intent.json','launch_failed.json','queued_launch.json','queue_started.json','queue_failed.json','all_phase_started.json']),'Launch previously registered; no duplicate or retry')
 write_new(HERE/'launch_intent.json',{'created_utc':now(),'plan_sha256':sha(args.plan),'source_sha256':sha(__file__)})
 child=None;known={}
 try:
  with (HERE/'supervisor.log').open('xb') as log:
   child=subprocess.Popen([CPU_PY,str(pathlib.Path(__file__).resolve()),'wait','--plan',str(args.plan.resolve())],cwd=ROOT,env=clean_env(),stdout=log,stderr=log,start_new_session=True)
   proc=identity(child.pid);require(proc is not None,'Supervisor exited before registration');known[child.pid]=proc
   write_new(HERE/'queued_launch.json',{'created_utc':now(),'plan_sha256':sha(args.plan),'process':proc})
 except Exception as exc:
  if child is not None:
   ident=identity(child.pid)
   if child.pid not in known and ident is not None:known[child.pid]=ident
   retire(known)
   try:child.wait(timeout=10)
   except subprocess.TimeoutExpired:pass
   retire(known)
  write_new(HERE/'launch_failed.json',{'failed_utc':now(),'plan_sha256':sha(args.plan),'error_type':type(exc).__name__,'error':str(exc)[:1000],'known_processes':list(known.values()),'process_tree_retired':not any(alive(v) for v in known.values()),'no_retry':True})
  raise
 print(json.dumps({'queued':True,'process':proc,'waiting_for':'V36 retirement'}))
def execute_case(plan,case,digest):
 import psutil
 j=plan['jobs'][case];out=HERE/'runs'/case;out.mkdir(parents=True,exist_ok=False);started=time.monotonic();known={};cpu={};peak=0;error=None;proc=None;rc=None
 command=[GPU_PY,j['script'],'--input-request',j['request'],'--output-dir',str(out/'result'),'--seconds',str(j['seconds']),'--threads',str(j['threads']),'--seed',str(j['seed'])]
 def setup():os.sched_setaffinity(0,set(j['cpu_pool']));os.nice(10)
 try:
  with (out/'worker.log').open('xb') as log:
   proc=subprocess.Popen(command,cwd=ROOT,env=clean_env(),stdout=log,stderr=log,start_new_session=True,preexec_fn=setup)
   ident=identity(proc.pid)
   require(ident is not None,'Worker exited before process registration');known[proc.pid]=ident
   write_new(out/'launch.json',{'process':ident,'plan_sha256':digest,'case':case,'started_utc':now()})
   while proc.poll() is None:
    rss=0
    for pid in descendants(proc.pid):
     ident=identity(pid)
     if ident is None:continue
     known[pid]=ident
     try:
      obj=psutil.Process(pid);rss+=obj.memory_info().rss;ct=obj.cpu_times();cpu[(pid,ident['start_ticks'])]=ct.user+ct.system
     except psutil.NoSuchProcess:pass
    peak=max(peak,rss/2**20)
    if time.monotonic()-started>j['seconds']+plan['outer_grace_seconds']:error='wall_budget_exceeded'
    elif peak>plan['memory_limit_mib']:error='aggregate_rss_exceeded'
    elif psutil.virtual_memory().available/2**20<plan['minimum_available_mib']:error='host_available_memory_below_floor'
    elif datetime.datetime.now(datetime.timezone.utc).timestamp()>=datetime.datetime.fromisoformat(DEADLINE).timestamp():error='original_machine_deadline_reached'
    if error:break
    time.sleep(.5)
 except Exception as exc:
  error=type(exc).__name__+': '+str(exc)[:1000]
 finally:
  if proc is not None:
   # Even failure while writing the first registration must clean up a live
   # worker. Identity captured from this exact Popen child owns the process.
   ident=identity(proc.pid)
   if proc.pid not in known and ident is not None:known[proc.pid]=ident
   retire(known)
   try:rc=proc.wait(timeout=10)
   except subprocess.TimeoutExpired:error='worker_failed_to_exit_after_retirement'
   retire(known)
  require(not any(alive(v) for v in known.values()),'Research descendants failed retirement')
 resultpath=out/'result/result.json';predpath=out/'result/predictions.npy';result={}
 try:result=read(resultpath) if resultpath.exists() else {}
 except Exception as exc:error=type(exc).__name__+': '+str(exc)[:1000]
 passed=rc==0 and error is None and resultpath.exists() and predpath.exists() and adapter_succeeded(case,result)
 receipt={'completed':True,'case':case,'plan_sha256':digest,'completed_utc':now(),'passed':passed,'returncode':rc,'error':error or (None if passed else 'adapter_failed_or_missing_prediction'),'result_path':str(resultpath) if resultpath.exists() else None,'result_sha256':sha(resultpath) if resultpath.exists() else None,'prediction_path':str(predpath) if predpath.exists() else None,'prediction_sha256':sha(predpath) if predpath.exists() else None,'wall_seconds':time.monotonic()-started,'cpu_seconds_lower_bound':sum(cpu.values()),'peak_sampled_rss_mib':peak,'known_processes':list(known.values()),'process_tree_retired':True,'outer_labels_read':False,'api_calls':0,'automatic_retry':False}
 write_new(out/'receipt.json',receipt)
def adapter_succeeded(case,result):
 return (result.get('status')=='PASS' and result.get('full_refit_complete') is True
         and result.get('published_family_count')==4) if case==CASES[0] else (
         result.get('status')=='PASS' and result.get('fit',{}).get('full_refit_completed') is True
         and result.get('output_kind')=='probabilities' and bool(result.get('classes')))
def required_remaining_seconds(plan,cases=CASES):
 return sum(plan['jobs'][case]['seconds']+plan['outer_grace_seconds'] for case in cases)
def wait(args):
 p=verify(args.plan);digest=sha(args.plan);write_new(HERE/'queue_started.json',{'created_utc':now(),'plan_sha256':digest,'process':identity(os.getpid())})
 try:
  while True:
   remaining=datetime.datetime.fromisoformat(DEADLINE).timestamp()-time.time()
   require(remaining>required_remaining_seconds(p),'Insufficient original machine budget for both complete attempts')
   gate=v36_barrier()
   if gate['ready']:break
   time.sleep(30)
  verify(args.plan);write_new(HERE/'start_gate_passed.json',{'created_utc':now(),**gate})
  write_new(HERE/'gpu_runtime_verified.json',verify_gpu_runtime(p))
  require(datetime.datetime.fromisoformat(DEADLINE).timestamp()-time.time()>required_remaining_seconds(p),'Insufficient original budget after runtime verification')
  write_new(HERE/'all_phase_started.json',{'created_utc':now(),'plan_sha256':digest})
  for index,case in enumerate(CASES):
   require(datetime.datetime.fromisoformat(DEADLINE).timestamp()-time.time()>required_remaining_seconds(p,CASES[index:]),'Insufficient original budget for remaining complete attempts')
   verify(args.plan);execute_case(p,case,digest)
  write_new(HERE/'all_phase_completed.json',{'completed_utc':now(),'plan_sha256':digest,'all_two_terminal':True})
 except Exception as e:
  write_new(HERE/'queue_failed.json',{'failed_utc':now(),'error_type':type(e).__name__,'error':str(e)[:1000],'plan_sha256':digest,'no_retry':True});raise

def completed(plan_path):
 p=verify(plan_path);gate=v36_barrier();require(gate['ready'],'V36 barrier incomplete');marker=read(HERE/'all_phase_completed.json');require(marker['plan_sha256']==sha(plan_path) and marker['all_two_terminal'],'Manual barrier incomplete')
 reg=read(HERE/'queued_launch.json');require(reg['plan_sha256']==sha(plan_path) and bool(reg['process']),'Manual supervisor registration differs');require(not alive(reg['process']),'Manual supervisor active');rows={}
 for case in CASES:
  receipt=read(HERE/'runs'/case/'receipt.json');require(receipt['completed'] and receipt['case']==case and receipt['plan_sha256']==sha(plan_path),'Receipt identity differs');require(not any(alive(v) for v in receipt['known_processes']),'Manual descendant active')
  require(receipt['process_tree_retired'] is True,'Manual retirement not established')
  launch_path=HERE/'runs'/case/'launch.json'
  if launch_path.exists():
   launch_record=read(launch_path);require(launch_record['plan_sha256']==sha(plan_path) and launch_record['case']==case and launch_record['process'] in receipt['known_processes'],'Manual worker registration differs')
  elif receipt['passed']:raise RuntimeError('Successful attempt lacks worker registration')
  if receipt['prediction_path']:require(sha(receipt['prediction_path'])==receipt['prediction_sha256'],'Manual prediction changed')
  if receipt['result_path']:require(sha(receipt['result_path'])==receipt['result_sha256'],'Manual result changed')
  rows[case]=receipt
 return p,rows,gate

def evaluate(args):
 p,receipts,gate=completed(args.plan);write_new(HERE/'evaluation_started.json',{'created_utc':now(),'plan_sha256':sha(args.plan),'all_four_terminal_retired':True,'v36_receipts':gate['receipts']})
 import numpy as np,pandas as pd
 from sklearn.metrics import mean_squared_error,f1_score
 rows=[]
 for case in CASES:
  j=p['jobs'][case];r=receipts[case];metrics={};error=None
  if r['passed']:
   try:
    require(sha(j['evaluator_path'])==j['evaluator_sha256'],'Evaluator changed')
    with np.load(j['evaluator_path'],allow_pickle=False) as z:truth=z['y_true'];ids=z['row_ids'].astype(str)
    q=read(j['request']);test=pd.read_csv(q['test_features_csv']);require(np.array_equal(test[q['id_columns'][0]].astype(str).to_numpy(),ids),'External row order changed')
    pred=np.load(r['prediction_path'],allow_pickle=False);require(len(pred)==len(truth),'Prediction count differs')
    if case==CASES[0]:require(pred.ndim in [1,2] and pred.size==len(truth) and np.isfinite(pred).all(),'Malformed regression prediction');metrics={'rmse':float(mean_squared_error(truth,pred.reshape(-1))**.5)}
    else:
     if pred.ndim==2:
      result=read(r['result_path']);classes=result.get('classes');require(classes is not None and pred.shape[1]==len(classes),'Class mapping required');require(np.isfinite(pred).all() and (pred>=0).all() and (pred<=1).all() and np.allclose(pred.sum(axis=1),1,rtol=1e-5,atol=1e-7),'Malformed classification probabilities');pred=np.asarray(classes)[pred.argmax(axis=1)]
     require(pred.ndim==1,'Malformed class prediction');metrics={'macro_f1':float(f1_score(np.asarray(truth).astype(str),pred.astype(str),average='macro'))}
   except Exception as e:error=type(e).__name__+': '+str(e)[:500]
  rows.append({'case':case,'metrics':metrics,'error':error,'status':'manual_development_diagnostic' if metrics else 'unavailable','wall_seconds':r['wall_seconds'],'cpu_seconds_lower_bound':r['cpu_seconds_lower_bound'],'peak_sampled_rss_mib':r['peak_sampled_rss_mib'],'receipt':str(HERE/'runs'/case/'receipt.json')})
 result={'completed_utc':now(),'plan_sha256':sha(args.plan),'rows':rows,'same_internal_splits_as_v36':True,'equal_compute':False,'independent_holdout':False,'sota_established':False,'no_llm_result':True};write_new(HERE/'comparison_after_barrier.json',result);write_new(HERE/'evaluation_completed.json',{'completed_utc':now(),'comparison_sha256':sha(HERE/'comparison_after_barrier.json')});print(json.dumps(result))
def main():
 a=argparse.ArgumentParser();a.add_argument('mode',choices=['prepare','launch','wait','barrier','evaluate']);a.add_argument('--plan',type=pathlib.Path,default=HERE/'study_plan.json');args=a.parse_args()
 if args.mode=='barrier':print(json.dumps(v36_barrier()));return
 {'prepare':prepare,'launch':launch,'wait':wait,'evaluate':evaluate}[args.mode](args)
if __name__=='__main__':main()
