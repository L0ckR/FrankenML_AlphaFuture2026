#!/usr/bin/env python3
"""Verify a Python-only sequential V28 ZIP, optionally with new offline Engine smoke.

Only the verifier's newly generated synthetic training targets are used. A fake
synchronous Planner transport supplies typed tool replies; production parsing,
resolution, workers, validation, selection and full refit remain real. This is a
functional test, never an API/quality/platform benchmark. Output is exclusive.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import time
import zipfile

BANNED = frozenset({"frankenml_async", "frankenml_harness"})
REQUIRED = frozenset({"solution.py", "frankenml_engine.py", "frankenml_config.py",
    "frankenml_sequential.py", "frankenml_sequential_validation.py", "frankenml_worker.py",
    "frankenml_llm.py", "frankenml_ensemble_tools.py", "frankenml_oof.py", "frankenml_stacking.py",
    "frankenml_cleaning.py", "frankenml_text.py", "frankenml_diagnostics.py", "frankenml_tuning.py",
    "frankenml_context_budget.py", "frankenml_qwen_tokens.py", "frankenml_qwen_vocab.py"})


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def check_sources(files):
    if not REQUIRED <= files.keys():
        raise ValueError("Missing sequential/tool modules: " + str(sorted(REQUIRED-files.keys())))
    available = {Path(name).stem for name in files}
    if available & BANNED:
        raise ValueError("Excluded async/harness modules are present")
    for name, blob in files.items():
        if Path(name).name != name or "\\" in name or not name.endswith(".py"):
            raise ValueError("Only flat Python source members are allowed")
        tree = ast.parse(blob, filename=name)
        for node in ast.walk(tree):
            imports = []
            if isinstance(node, ast.Import):
                imports = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    raise ValueError("Relative imports are forbidden")
                imports = [node.module or ""]
            elif isinstance(node, ast.Call) and node.args:
                func = node.func
                method = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
                if method in {"import_module", "__import__"} and isinstance(node.args[0], ast.Constant):
                    imports = [node.args[0].value]
            for module in imports:
                if not isinstance(module, str):
                    continue
                if module.split(".")[0] in BANNED:
                    raise ValueError(f"{name}: forbidden async/harness import")
                if module.startswith("frankenml_") and module.split(".")[0] not in available:
                    raise ValueError(f"{name}: missing flat local module {module}")
    return {"passed": True, "python_only": True, "member_count": len(files),
            "excluded_modules_absent": True, "local_import_closure": True,
            "source_sha256": {name: hashlib.sha256(blob).hexdigest() for name, blob in sorted(files.items())}}


def read_archive(path, expected_sha):
    if not expected_sha or sha(path) != expected_sha:
        raise ValueError("Exact release SHA mismatch")
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        names = [member.filename for member in members]
        if len(names) != len(set(names)) or archive.testzip() is not None:
            raise ValueError("Duplicate or CRC-invalid archive members")
        if any(m.is_dir() or stat.S_ISLNK(m.external_attr >> 16) for m in members):
            raise ValueError("Nonregular archive member")
        files = {name: archive.read(name) for name in names}
    return files, check_sources(files)


PREFIX = r'''
import importlib.abc, json, os, signal, socket, sys, threading, time
from pathlib import Path
package=Path(sys.argv[1]).resolve()
def stop_requested(signum,frame):raise SystemExit(128+signum)
signal.signal(signal.SIGTERM,stop_requested)
class NoOldExecution(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'frankenml_async','frankenml_harness'}:
            raise AssertionError('Banned execution module requested: '+fullname)
sys.meta_path.insert(0,NoOldExecution())
from frankenml_sandbox import _deny_network_and_process_inspection
_deny_network_and_process_inspection()
try:
    socket.socket(socket.AF_INET,socket.SOCK_STREAM)
except PermissionError:
    pass
else:
    raise AssertionError('Kernel network denial missing')
assert not any('API_KEY' in k or k in {'OPENAI_MODEL','OPENAI_BASE_URL'} for k in os.environ)
assert len(os.sched_getaffinity(0))==1
assert os.getpriority(os.PRIO_PROCESS,0)>=19
print('V28_KERNEL_NETWORK_DENY=verified',flush=True)
'''

IMPORTS = PREFIX + r'''
import importlib
from dataclasses import asdict
for path in sorted(package.glob('*.py')):
    module=importlib.import_module(path.stem)
    assert Path(module.__file__).resolve()==path
from frankenml_config import Config
from frankenml_context_budget import ContextBudget
from frankenml_sequential import SequentialSearch
for candidate in (Config(),Config.from_env()):
    assert candidate.llm_execution=='sync', candidate
    assert candidate.seconds==10620 and candidate.threads==8 and candidate.memory_mb==32768
    assert candidate.llm and candidate.refit and candidate.budget_mode=='time'
# Explicit async must never reactivate an excluded architecture. Rejection is
# permitted; accepting it must still produce sync execution.
os.environ['FRANKEN_LLM_EXECUTION']='async'
try:
    explicit=Config.from_env()
except ValueError:
    async_override='rejected'
else:
    assert explicit.llm_execution=='sync'
    async_override='forced_sync'
budget=ContextBudget.from_env()
assert budget.window_tokens==65536 and budget.reply_reserve_tokens==8192
assert budget.explicit_char_cap is None
assert not {'frankenml_async','frankenml_harness'} & sys.modules.keys()
Path(sys.argv[2]).write_text(json.dumps({'passed':True,'kernel_network_denied':True,
    'source_imports':sorted(p.name for p in package.glob('*.py')),'defaults':asdict(Config()),
    'context_budget':budget.summary(),'async_override':async_override},indent=2))
'''

SMOKE = PREFIX + r'''
import copy, hashlib
from unittest.mock import patch
import numpy as np
import pandas as pd
from frankenml_config import Config
from frankenml_data import TaskData, _build_profile, _metadata
from frankenml_engine import Engine
from frankenml_llm import Planner
from frankenml_search import sanitize
work=Path(sys.argv[2]); task_type=sys.argv[3]
rng=np.random.default_rng(20261028)
n=600; nt=37
X=pd.DataFrame({'left':rng.normal(size=n),'right':rng.normal(size=n),'noise':rng.normal(size=n)})
Xt=pd.DataFrame({'left':rng.normal(size=nt),'right':rng.normal(size=nt),'noise':rng.normal(size=nt)})
# Prediction-only rows deliberately have no target-generation expression.
y=(2.3*X.left-1.7*X.right+.03*rng.normal(size=n)).to_numpy()
classes=[]
if task_type=='classification':
    y=(y>0).astype(int); classes=['low','high']
metric='macro_f1' if classes else 'rmse'
train=X.assign(target=y)
dictionary=pd.DataFrame([(c,'feature','numeric') for c in X]+[('target','target','category' if classes else 'numeric')],columns=['feature','role','dtype'])
path=work/'task.md';path.write_text(f'Task type: {task_type}. Primary metric: {metric}.\n')
train.to_csv(work/'synthetic_train.csv',index=False);Xt.to_csv(work/'synthetic_test.csv',index=False)
dictionary.to_csv(work/'synthetic_dictionary.csv',index=False)
inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (path,work/'synthetic_train.csv',work/'synthetic_test.csv',work/'synthetic_dictionary.csv')}
(work/'inputs_before_fit.json').write_text(json.dumps({'seed':20261028,'sha256':inputs,'test_targets_generated':False}))
task=TaskData(path,work,path.read_text(),train,Xt,dictionary,pd.DataFrame({'target':[0]*nt}),
    'target',[],task_type,metric,classes,X,y,Xt,work/'submission.csv',{},
    'labels' if classes else 'regression',task_metadata={})
task.profile=_build_profile(task,_metadata(dictionary))
recipes=[]
for index,drop in enumerate((['right','noise'],['left','noise'],['left','right'])):
    params={'alpha':.2} if not classes else {'C':20.,'solver':'lbfgs','max_iter':300}
    recipes.append(sanitize({'family':'linear','params':params,'features':{'drop_columns':drop},'origin':'builtin'}))
config=Config(seconds=600,threads=1,memory_mb=4096,seed=20261028,policy='portfolio',
    budget_mode='time',max_trials=6,max_secondary_fits=24,llm=True,llm_features=False,
    llm_loop='adaptive',llm_execution='sync',screening=False,ensemble=False,refit=True,trial_seconds=30)
os.environ.update(OPENAI_API_KEY='synthetic-offline-key',OPENAI_BASE_URL='https://invalid.example/v1',
    OPENAI_MODEL='synthetic-typed-tool-replies',FRANKEN_LLM_PROVIDER_HEADERS='none',
    FRANKEN_LLM_TOOLKIT='1',FRANKEN_LLM_MAX_CALLS='16',FRANKEN_LLM_MAX_TOKENS='96000')
owner=threading.get_ident(); trace=[]; replies=[]; stages=[]; engine=None; active_fits=0; watchdog_threads=[]
watched={'run','_run_sync_search','_ask','run_trial','select','finalize','_research_action','_compile_ensemble_action','propose','review'}
def profiler(frame,event,arg):
    global active_fits
    filename=Path(frame.f_code.co_filename)
    if event not in {'call','return'} or filename.parent!=package or frame.f_code.co_name not in watched:
        return
    assert threading.get_ident()==owner,'Execution escaped owner thread'
    if filename.stem=='frankenml_engine' and frame.f_code.co_name=='run_trial':
        active_fits += 1 if event=='call' else -1
        assert active_fits in {0,1}, 'Overlapping model fits'
    if filename.stem in {'frankenml_engine','frankenml_sequential','frankenml_llm'}:
        trace.append({'event':event,'module':filename.stem,'function':frame.f_code.co_name,'time':time.monotonic(),'thread':threading.get_ident()})
def fake_chat(self,purpose,payload,**kwargs):
    assert threading.get_ident()==owner and active_fits==0, 'LLM overlapped model fit'
    facts=payload.get('observed_facts',[])
    claims=[{'fact_id':f['fact_id'],'value':f['value']} for f in facts[:1]]
    records=[r for r in engine.records if r.get('status')=='ok' and r.get('candidate',{}).get('family')!='llm_ensemble']
    if purpose=='review':
        required=payload.get('review_requirements',{})
        ids=required.get('reviewed_trial_ids',[])+required.get('reviewed_research_ids',[])
        claims=[]
        for item in ids:
            chosen=next((f for f in facts if f['fact_id'].startswith(item+':')),None)
            if chosen:claims.append({'fact_id':chosen['fact_id'],'value':chosen['value']})
        if not claims and facts:claims=[{'fact_id':facts[0]['fact_id'],'value':facts[0]['value']}]
        result={'summary':'Synthetic functional review of measured evidence; no generalization claim.',
            'evidence_claims':claims,'reviewed_trial_ids':required.get('reviewed_trial_ids',[]),
            'reviewed_research_ids':required.get('reviewed_research_ids',[])}
    elif len(records)>=3 and len(stages)<4:
        members=[r['trial_id'] for r in records[:2]]
        stage=['inspect_ensemble','fixed_blend','oof_blend','stack'][len(stages)]
        action={'tool':'inspect_ensemble' if stage=='inspect_ensemble' else 'propose_stack' if stage=='stack' else 'propose_blend',
            'member_ids':members,'reason':'Synthetic typed tool execution contract','evidence_claims':claims}
        if stage in {'fixed_blend','oof_blend'}:action['weights']=[1.,1.]
        if stage=='oof_blend':action.update(weight_mode='oof',folds=2)
        if stage=='stack':action.update(folds=2,meta={'kind':'logistic','C':10.} if classes else {'kind':'ridge','alpha':.01})
        result={'research_actions':[action]};stages.append(stage)
    else:
        result={'candidates':[]}
    # Fake transport accounting is explicitly identified in the receipt; no
    # production selection/validation/fit result is fabricated by this fixture.
    self.calls+=1;self.successful_calls+=1;self.http_successful_calls+=1
    self._last_successful_request={'call':self.calls,'request_id':f'offline_fake_{self.calls:03d}'}
    replies.append({'purpose':purpose,'reply':result,'visible_fact_ids':[f['fact_id'] for f in facts],
                    'observed_trial_ids':[r['trial_id'] for r in engine.records]})
    return result
original_thread_start=threading.Thread.start
def no_thread(thread,*args,**kwargs):
    target=getattr(thread,'_target',None)
    assert thread.name=='frankenml-process-supervisor' and getattr(target,'__module__','')=='frankenml_sandbox' and getattr(target,'__name__','')=='_supervise', 'Background planner/search thread started'
    watchdog_threads.append(thread.name)
    return original_thread_start(thread,*args,**kwargs)
def no_async(*args,**kwargs):raise AssertionError('Async Planner API entered')
with patch('frankenml_engine.Config.from_env',return_value=config),patch('frankenml_engine.load_task',return_value=task),\
        patch('frankenml_search.initial_portfolio',return_value=recipes),\
        patch.object(Planner,'_chat',fake_chat),patch.object(threading.Thread,'start',no_thread):
    engine=Engine(path,time.monotonic())
    if hasattr(engine.planner,'begin_async'):engine.planner.begin_async=no_async
    sys.setprofile(profiler)
    try:engine.run()
    finally:sys.setprofile(None)
(work/'execution_trace.json').write_text(json.dumps(trace,indent=2))
(work/'fake_planner_replies.json').write_text(json.dumps(replies,indent=2))
assert stages==['inspect_ensemble','fixed_blend','oof_blend','stack'],stages
assert any(r['module']=='frankenml_sequential' and r['function']=='run' and r['event']=='call' for r in trace)
assert any(r.get('ensemble_inspection') and r['status']=='ok' for r in engine.research_results),engine.research_results
atomic=[r for r in engine.records if r['candidate']['family']=='llm_ensemble']
assert len(atomic)==3,[(r['trial_id'],r['candidate']['family'],r['status']) for r in engine.records]
assert all(r['status']=='ok' and r['training_completed'] and r['worker_started'] for r in atomic),atomic
for row in atomic:
    result=json.loads((Path(row['path'])/'result.json').read_text())
    assert result['isolation']['network_isolated'] and result['isolation']['filesystem_isolated']
    assert result['actual_training_rows']==len(engine.train_idx)
    assert row['metadata']['fit_capacity_complete']
    assert not row['metadata']['primary_validation_labels_used_for_fit']
    if row['candidate']['ensemble'].get('weight_mode')=='oof' or row['candidate']['ensemble']['method']=='stack':
        assert row['metadata']['actual_oof_base_fits']==4
        assert row['metadata']['oof_complete']
feedback_ids=[row['trial_id'] for row in atomic if any(row['trial_id']+':score' in reply['visible_fact_ids'] for reply in replies)]
assert set(feedback_ids)=={row['trial_id'] for row in atomic}, 'Measured atomic outcomes missing from subsequent Planner payload'
assert engine.planner.final_review['status']=='accepted'
assert engine.best_state is not None
assert any(r['status']=='ok' and r['actual_training_rows']==n and r['actual_validation_rows']==0 for r in engine.refit_records),engine.refit_records
assert engine.submission_state['trained_prediction'] and engine.submission_state['full_refit_complete']
assert not {'frankenml_async','frankenml_harness'} & sys.modules.keys()
assert inputs=={name:hashlib.sha256((work/name).read_bytes()).hexdigest() for name in inputs}
selected={m['trial_id'] for m in engine.best_state['members']}
summary={'passed':True,'kernel_network_denied':True,'execution':'sequential_owner_thread',
    'task_type':task_type,'training_rows':n,'prediction_only_rows':nt,'test_targets_generated':False,
    'primary_trials':len(engine.records),'atomic_trials':len(atomic),'fake_reply_count':len(replies),
    'stages':stages,'api_calls':0,'fake_transport_accounting':True,'quality_benchmark':False,'worker_watchdog_threads':len(watchdog_threads),
    'planner_background_threads':0,'max_overlapping_owner_fits':1,
    'secondary_fits':engine.secondary_fits_attempted,'full_refits':len(engine.refit_records),
    'atomic_outcomes_delivered_to_later_fake_response':feedback_ids,'final_review_status':engine.planner.final_review['status'],
    'selected_atomic_ids':sorted(selected & {r['trial_id'] for r in atomic}),
    'atomic_validation':[{'trial_id':r['trial_id'],'method':r['candidate']['ensemble']['method'],
        'weight_mode':r['candidate']['ensemble'].get('weight_mode','fixed'),'status':r['status'],
        'oof_base_fits':r['metadata'].get('actual_oof_base_fits',0)} for r in atomic],
    'selection':engine.best_state,'submission_state':engine.submission_state,
    'run_directory':str(engine.directory),'source_unchanged':True,'input_sha256':inputs}
from frankenml_journal import json_default
(work/'verified.json').write_text(json.dumps(summary,indent=2,default=json_default))
'''


def launch(program, arguments, work, environment, *, timeout):
    start=time.monotonic(); log=work/'launch.log'
    with log.open('w') as stream:
        process=subprocess.Popen([sys.executable,'-u','-c',program,*map(str,arguments)],cwd=work,
            env=environment,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        expired=False
        try:code=process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            expired=True;os.killpg(process.pid,signal.SIGTERM)
            try:code=process.wait(timeout=5.)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGKILL);code=process.wait()
    return {'passed':code==0 and not expired,'returncode':code,'timeout':expired,
        'wall_seconds':time.monotonic()-start,'program_sha256':hashlib.sha256(program.encode()).hexdigest(),
        'log':str(log),'log_sha256':sha(log)}


def verify(args):
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    (output/'verifier_source.py').write_bytes(Path(__file__).read_bytes())
    receipt={'schema_version':1,'passed':False,'scope':'V28 sequential exact-package functional contract; synthetic only',
        'verifier_sha256':sha(__file__),'api_calls':0,'external_data_read':False,'attempts':[],
        'created_unix':time.time(),'smoke_requested':args.smoke}
    try:
        files,structural=read_archive(args.archive,args.sha256)
        receipt.update(archive=str(args.archive.resolve()),archive_sha256=args.sha256,structural=structural)
        package=output/'package';package.mkdir()
        for name,blob in files.items():(package/name).write_bytes(blob)
        if args.smoke:
            cpu=args.cpu if args.cpu is not None else min(os.sched_getaffinity(0))
            os.sched_setaffinity(0,{cpu});os.nice(max(0,19-os.getpriority(os.PRIO_PROCESS,0)))
            env={k:os.environ[k] for k in ('PATH','LANG','LC_ALL','LD_LIBRARY_PATH') if k in os.environ}
            env.update(PYTHONPATH=str(package),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',
                OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
            receipt['resources']={'cpus':[cpu],'threads':1,'nice':19,'child_timeout_seconds':args.timeout}
            for name,program,arguments in [('imports',IMPORTS,[]),('regression',SMOKE,['regression']),('classification',SMOKE,['classification'])]:
                work=output/name;work.mkdir()
                argv=[package,work/'verified.json'] if name=='imports' else [package,work,*arguments]
                current=launch(program,argv,work,dict(env,TMPDIR=str(work)),timeout=30 if name=='imports' else args.timeout)
                current['kind']=name;receipt['attempts'].append(current)
                if current['passed']:current['verified']=json.loads((work/'verified.json').read_text())
                else:raise RuntimeError(f'{name} functional verification failed; see launch.log')
        receipt['source_unchanged']=all((package/name).read_bytes()==blob for name,blob in files.items())
        receipt['archive_unchanged']=sha(args.archive)==args.sha256
        receipt['passed']=receipt['source_unchanged'] and receipt['archive_unchanged'] and all(r['passed'] for r in receipt['attempts'])
    except Exception as exc:
        receipt['failure']={'type':type(exc).__name__,'message':str(exc)}
    receipt['finished_unix']=time.time()
    receipt['artifact_sha256']={str(p.relative_to(output)):sha(p) for p in sorted(output.rglob('*')) if p.is_file()}
    write(output/'verification.json',receipt)
    print(json.dumps({'passed':receipt['passed'],'receipt':str(output/'verification.json'),'sha256':sha(output/'verification.json')}))
    return 0 if receipt['passed'] else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--sha256',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true',help='Run kernel-network-denied synthetic Engine tests after integration readiness')
    parser.add_argument('--cpu',type=int)
    parser.add_argument('--timeout',type=int,default=240)
    raise SystemExit(verify(parser.parse_args()))
