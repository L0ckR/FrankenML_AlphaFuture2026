"""Registered credential-free constructor preparation; never a model/API run.

The child waits for durable identity registration before exec of the exact
constructor-only runner. The wrapper records observed descendants and requires
an independent check of its own retirement after this process exits.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/v41_rev7_three_hour_20261025'
PREPARATION=OUT/'preparation_002'
REGISTRY=OUT/'prepare_registered_002'
PYTHON=Path('/home/lockr/.cache/frankenml_v29_validation_runtime_20261023/bin/python')
RUNNER=ROOT/'scripts/run_v41_rev7_comparison.py'
RUNNER_SHA='dabbfcf6ef6f15c204589a15358be4a659d40cfad6e68bf73150e8321170b163'
SAFETY=ROOT/'scripts/v41_rev7_monitor_safety_v2.py'
CANDIDATE=ROOT/'submissions/frankenml_solution_v41_rev13_parent_contract_candidate_flat.zip'
CANDIDATE_SHA='6513fe4e2b78b95da0e7140be57b6092a535e871a7093eb5628eb6d8d91fe179'
DEADLINE_SECONDS=600

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(v,m):
    if not v:raise ValueError(m)
def load(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def record(p):return {'path':str(Path(p).resolve()),'sha256':sha(p)}
def write_new(p,v):
    with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
def publish_grant(p,v):
    """Publish complete JSON atomically and refuse to replace any prior grant."""
    p=Path(p);fd,temporary=tempfile.mkstemp(prefix='.grant-',dir=p.parent)
    try:
        with os.fdopen(fd,'w') as f:
            json.dump(v,f,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
        os.link(temporary,p)
    finally:
        os.unlink(temporary)

def read(p):return json.loads(Path(p).read_text())
def full(row):return {k:row[k] for k in ('pid','start_ticks','boot_id','namespace')}
def clean_environment():
    allowed=('HOME','PATH','LANG','LC_ALL','LC_CTYPE','TMPDIR','XDG_CACHE_HOME')
    env={k:os.environ[k] for k in allowed if k in os.environ}
    env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    return env

def verify_sources():
    require(Path(sys.prefix).resolve()==PYTHON.parent.parent.resolve(),'Approved CPU runtime required')
    require(sha(RUNNER)==RUNNER_SHA and sha(CANDIDATE)==CANDIDATE_SHA,'Exact source/archive required')
    contract=read(OUT/'orchestration_draft_validation_001.json')
    require(contract.get('status')=='PASS' and contract.get('candidate_sha256')==CANDIDATE_SHA
        and contract.get('source_sha256',{}).get(str(SAFETY))==sha(SAFETY),'Reviewed safety source required')
    return load('_registered_prepare_runner',RUNNER),load('_registered_prepare_safety',SAFETY)

def child():
    runner,safety=verify_sources()
    started=read(REGISTRY/'actor_started.json')
    require(started['wrapper']==record(__file__) and started['runner']==record(RUNNER)
        and started['candidate']==record(CANDIDATE) and started['output']==str(PREPARATION), 'Registered child source scope differs')
    observed=full(safety.process(os.getpid()))
    until=time.monotonic()+10
    while not (REGISTRY/'permission_to_execute.json').exists():
        require(time.monotonic()<until,'Registration grant missing');time.sleep(.01)
    grant=read(REGISTRY/'permission_to_execute.json');registration=read(REGISTRY/'child_registered.json')
    require(grant.get('registration')==record(REGISTRY/'child_registered.json')
        and grant.get('child')==registration.get('child')==observed
        and registration.get('actor_started')==record(REGISTRY/'actor_started.json')
        and safety.same_identity(safety.process(started['actor']['pid']),started['actor']),
        'Child cannot execute before exact live parent registration')
    require(time.time()<started['absolute_preparation_deadline_epoch'],'Preparation grant expired')
    previous=runner.semantic_predecessor_plan()
    argv=[str(PYTHON),str(RUNNER),'prepare','--prior',previous['prior']['path'],
          '--candidate',str(CANDIDATE),'--candidate-sha256',CANDIDATE_SHA,
          '--runtime-seal',previous['runtime_seal']['path'],'--output',str(PREPARATION)]
    os.execve(str(PYTHON),argv,clean_environment())

def retire_owned(owner,child_process):
    """Freeze verified ownership before kill; never signal wrapper or unrelated PID."""
    actions=[];frozen=False
    for _ in range(200):
        current=owner.refresh(registrations=False)
        if not current:frozen=True;break
        for pid in sorted(current,key=lambda p:p not in owner.roots):
            if current[pid]['state'] not in ('T','t','Z') and owner.signal(pid,signal.SIGSTOP):actions.append({'pid':pid,'signal':'STOP'})
        time.sleep(.005);latest=owner.refresh(registrations=False)
        if set(latest)<=set(current) and all(v['state'] in ('T','t','Z') for v in latest.values()):frozen=True;break
    current=owner.refresh(registrations=False)
    for pid in sorted(current,key=lambda p:p in owner.roots):
        if owner.signal(pid,signal.SIGKILL):actions.append({'pid':pid,'signal':'KILL'})
    try:child_process.wait(timeout=2)
    except subprocess.TimeoutExpired:pass
    until=time.monotonic()+8
    while owner.refresh(registrations=False) and time.monotonic()<until:time.sleep(.05)
    return {'ownership_frozen':frozen,'signals':actions,'remaining':list(owner.refresh(registrations=False).values())}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=PREPARATION)
    parser.add_argument('--registered-child',action='store_true')
    args=parser.parse_args()
    require(args.output.resolve()==PREPARATION.resolve(),'One new preparation directory only')
    if args.registered_child:return child()
    runner,safety=verify_sources()
    require(not PREPARATION.exists() and not REGISTRY.exists(),'One new registered preparation, no retry')
    require(not runner.USER_EXTENSION_PATH.exists() and not runner.PROTOCOL_OUTPUT.exists()
        and not (OUT/'live_tracing').exists(),'Preapproval preparation only')
    # Pure metadata barrier, no model/data/API work.
    old=runner.load_module('_registered_prepare_old',ROOT/'scripts/run_v29_comparison.py')
    require(sha(ROOT/'scripts/run_v29_comparison.py')==runner.HELPER_SHA,'Old metadata helper changed')
    runner.semantic_cancelled_series_evidence(old)
    namespace=safety.host();actor=full(safety.process(os.getpid()))
    REGISTRY.mkdir(exist_ok=False)
    started={'schema':'v41_rev7_registered_prepare_actor_v1','actor':actor,'host_namespace':namespace,
             'created_epoch':time.time(),'absolute_preparation_deadline_epoch':time.time()+DEADLINE_SECONDS,
             'wrapper':record(__file__),'runner':record(RUNNER),'safety':record(SAFETY),'candidate':record(CANDIDATE),
             'output':str(PREPARATION),'models_fitted':0,'provider_calls':0,'credentials_passed':False,
             'full_run_authorized':False,'original_experiment_clock_modified':False}
    write_new(REGISTRY/'actor_started.json',started)
    digest=sha(REGISTRY/'actor_started.json')
    owner=safety.OwnedRun(REGISTRY,{'host_namespace':namespace},digest)
    process=None;error=None;cleanup=None;seen=set();result_code=None
    def observe():
        active=owner.refresh(registrations=False)
        with (REGISTRY/'observed_identities.jsonl').open('a') as f:
            for pid,item in owner.known.items():
                key=tuple(item[k] for k in safety.IDENTITY_KEYS)
                if key not in seen:
                    f.write(json.dumps({'observed_epoch':time.time(),'identity':item})+'\n');f.flush();seen.add(key)
        return active
    try:
        with (REGISTRY/'prepare.log').open('x') as log:
            process=subprocess.Popen([str(PYTHON),str(Path(__file__).resolve()),'--registered-child'],
                cwd=ROOT,env=clean_environment(),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            item=safety.process(process.pid)
            require(item is not None and item['boot_id']==namespace['boot_id'] and item['namespace']==namespace['pid_namespace'],
                'New child identity unavailable; execution grant withheld')
            identity=full(item);owner.roots[process.pid]=identity;owner.known[process.pid]=identity
            write_new(REGISTRY/'child_registered.json',{'schema':'v41_rev7_registered_prepare_child_v1','child':identity,
                'actor_started':record(REGISTRY/'actor_started.json'),'registered_epoch':time.time()})
            publish_grant(REGISTRY/'permission_to_execute.json',{'child':identity,'registration':record(REGISTRY/'child_registered.json')})
            while process.poll() is None:
                observe();require(time.time()<started['absolute_preparation_deadline_epoch'],'Preparation deadline exceeded');time.sleep(.05)
            result_code=process.wait();observe()
            require(result_code==0,'Constructor-only preparation failed')
            prepared=runner.read(PREPARATION/'started.json')
            require(prepared.get('models_fitted')==prepared.get('provider_calls')==0
                and prepared.get('outer_labels_read') is False,'Preparation scope changed')
            require((PREPARATION/'contracts.json').is_file(),'Constructor contracts missing')
    except BaseException as exc:
        error=type(exc).__name__
    finally:
        if process is not None:
            active=observe() if owner.roots else {}
            if active:cleanup=retire_owned(owner,process)
            if not owner.roots:
                # Without a grant the child cannot exec; it exits its bounded registration wait.
                try:process.wait(timeout=11)
                except subprocess.TimeoutExpired:error='UnregisteredChildDidNotExit'
            observe()
        remaining=list(owner.refresh(registrations=False).values())
        completed={'schema':'v41_rev7_registered_prepare_execution_v1','status':'PASS' if error is None and not remaining else 'FAIL',
            'candidate_sha256':CANDIDATE_SHA,'actor':actor,'child_returncode':result_code,
            'actor_started':record(REGISTRY/'actor_started.json'),'wrapper':record(__file__),'runner':record(RUNNER),
            'output':str(PREPARATION),'owned_identities':list(owner.known.values()),'remaining_owned_children':remaining,
            'cleanup':cleanup,'error_type':error,'finished_epoch':time.time(),
            'wrapper_actor_retirement_requires_independent_check':True,'models_fitted':0,'provider_calls':0,
            'credentials_passed':False,'full_run_authorized':False,'external_data_read':False,'no_automatic_retry':True}
        if (PREPARATION/'contracts.json').exists():completed['contracts']=record(PREPARATION/'contracts.json')
        if (PREPARATION/'started.json').exists():completed['started']=record(PREPARATION/'started.json')
        write_new(REGISTRY/'execution_completed.json',completed)
    print(json.dumps({'status':completed['status'],'execution':record(REGISTRY/'execution_completed.json')}))
    return 0 if completed['status']=='PASS' else 1

if __name__=='__main__':raise SystemExit(main())
