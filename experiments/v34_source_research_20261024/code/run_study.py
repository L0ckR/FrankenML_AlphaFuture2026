#!/usr/bin/env python3
"""Once-only, sealed CPU source research. No outer evaluator is invoked here."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone, timedelta
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
PRIOR=ROOT/'experiments/v30_rev1_hourly_20261024/comparison_hourly/comparison_plan.json'
PRIOR_SHA='fac22f3420246563abe010152ada4a6acaf04ba409c9d72ba03e6bf542f14dc8'
OLD=ROOT/'experiments/manual_deep_20261024/code/run_study.py'
OLD_SHA='2e806e0a4cf87d975fab10baea61328e845ed046e537ae1cd740b39fbc2c9862'
SOURCE=ROOT/'versions/v33_adaptive_evidence/src'
RELEASE=ROOT/'versions/v33_adaptive_evidence/release.json'
ARCHIVE_SHA='fe4b910a609af90038b2b9dd16d8c15c1e22bae65524e9fc833a634fb5e01ea0'
CASES=('original_regression','original_classification_shift')
PYTHON=Path('/home/lockr/.cache/frankenml_v29_validation_runtime_20261023/bin/python')

def read(p): return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def require(x,m):
    if not x: raise ValueError(m)
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:
        json.dump(d,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def now(): return datetime.now(timezone.utc).isoformat()
def host(): return dict(boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
    pid_namespace=os.readlink('/proc/self/ns/pid'),pid1_comm=Path('/proc/1/comm').read_text().strip())
def identity(pid):
    try:
        parts=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return dict(pid=pid,start_ticks=int(parts[19]),state=parts[0])
    except FileNotFoundError:return None
def old():
    require(sha(OLD)==OLD_SHA,'Historical containment helpers changed')
    spec=importlib.util.spec_from_file_location('_v34_readonly_containment',OLD)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def inventory():
    return {str(p.resolve()):sha(p) for p in sorted(HERE.rglob('*'))
        if p.is_file() and p.suffix in ('.py','.json') and '__pycache__' not in p.parts}
def freeze(output):
    require(not output.exists(),'Research protocol already exists')
    require(sha(PRIOR)==PRIOR_SHA,'V30 protocol changed')
    prior=read(PRIOR);release=read(RELEASE)
    require(host()==prior['host_namespace'],'Must freeze in actual registered host namespace')
    require(str(Path(sys.executable).absolute())==str(PYTHON),'Use approved CPU Python')
    require(release['archive']['sha256']==ARCHIVE_SHA and sha(release['archive']['path'])==ARCHIVE_SHA,'V33 archive differs')
    files={p.name:sha(p) for p in sorted(SOURCE.glob('*.py'))}
    require(files==release['source_sha256'],'V33 source inventory differs')
    modules={CASES[0]:str(HERE/'regression/research.py'),CASES[1]:str(HERE/'classification/research.py')}
    require(all(Path(p).is_file() for p in modules.values()),'Adapters are not ready')
    constructors={n:prior['contracts']['v30_rev1'][n] for n in CASES}
    splits={n:{k:read(constructors[n]['path'])['common_split'][k] for k in ('path','sha256')} for n in CASES}
    for name in CASES:
        require(sha(constructors[name]['path'])==constructors[name]['sha256'],'Constructor changed')
        require(sha(splits[name]['path'])==splits[name]['sha256'],'Split changed')
    plan=dict(schema_version=1,purpose='v34_source_reproduction_before_agent_freeze',created_utc=now(),
        settings=dict(seconds=7200,threads=8,memory_mb=24576,seed=20261028),concurrency=2,
        cpu_pools=[list(range(8)),list(range(8,16))],case_order=list(CASES),modules=modules,
        cases={n:prior['cases'][n] for n in CASES},constructors=constructors,splits=splits,
        source_path=str(SOURCE),source_files=files,code_root=str(HERE),study_code=str(HERE/'study.py'),
        python_executable=str(PYTHON),python_binary_sha256=sha(PYTHON),runtime_seal=prior['runtime_seal'],
        host_namespace=host(),frozen_sha256=inventory(),containment_helper=dict(path=str(OLD),sha256=OLD_SHA),
        automatic_retry=False,provider_calls=0,network_during_fits=False,
        outer_read_barrier='two_manual_plus_all_sixteen_agent_terminal_receipts',
        targets=dict(raw_rmse_max=30.,macro_f1_min=.68),first_cycle_machine_budget_seconds=43200,
        limitations=['Previously exposed development diagnostics; no independent holdout claim.',
            'Manual studies receive7200s each; agents3600s each. Time differs and is reported.',
            'No external labels or prediction contents are read by observer before whole series barrier.',
            'Regression uses chronological earlier-window checks, not independent confirmation.',
            'RSS/CPU process-tree observations are sampled, not kernel cgroup enforcement.'])
    write(output,plan)
    verify(output,full=True)
    print(json.dumps(dict(protocol=str(output),sha256=sha(output),frozen=True,fits_started=False)))
def verify(protocol,full=False):
    p=read(protocol)
    require(host()==p['host_namespace'],'Host boot/namespace changed')
    require(str(Path(sys.executable).absolute())==p['python_executable'] and sha(sys.executable)==p['python_binary_sha256'],'Wrong interpreter')
    require(inventory()==p['frozen_sha256'],'Source study code changed')
    require({x.name:sha(x) for x in SOURCE.glob('*.py')}==p['source_files'],'V33 source changed')
    require(p['settings']==dict(seconds=7200,threads=8,memory_mb=24576,seed=20261028),'Research budget changed')
    require(p['cpu_pools']==[list(range(8)),list(range(8,16))],'CPU pools changed')
    require(sha(p['runtime_seal']['path'])==p['runtime_seal']['sha256'],'Runtime seal changed')
    for n in CASES:
        require(sha(p['splits'][n]['path'])==p['splits'][n]['sha256'],'Split changed')
        require(sha(p['constructors'][n]['path'])==p['constructors'][n]['sha256'],'Constructor changed')
        for f,d in p['cases'][n]['input_sha256'].items():require(sha(Path(p['cases'][n]['path'])/f)==d,'Case changed')
    if full:
        m=old();modern=m.prior_module();modern.verify(PRIOR,full_runtime=True)
    return p
def completed(protocol):
    root=protocol.parent
    p=verify(protocol)
    result={}
    for n in CASES:
        d=root/'runs'/n
        status=read(d/'supervisor.json');receipt=read(d/'receipt.json')
        require(receipt.get('completed') and receipt['plan_sha256']==sha(protocol) and receipt.get('case')==n,'Missing terminal receipt')
        require(status.get('plan_sha256')==sha(protocol) and status.get('receipt_sha256')==sha(d/'receipt.json')
            and status.get('case')==n and status.get('host_namespace')==p['host_namespace'],'Supervisor receipt binding changed')
        ident=status['process'];actual=identity(ident['pid'])
        require(actual is None or actual['start_ticks']!=ident['start_ticks'] or actual['state']=='Z','Research process still live')
        require(isinstance(status.get('registered_processes'),list),'Missing descendant process registry')
        for proc in status['registered_processes']:
            current=identity(proc['pid'])
            require(current is None or current['start_ticks']!=proc['start_ticks'] or current['state']=='Z','Research descendant still live')
        result[n]=dict(receipt_path=str(d/'receipt.json'),receipt_sha256=sha(d/'receipt.json'),
            supervisor_sha256=sha(d/'supervisor.json'),passed=status['passed'])
    return result
def supervise(protocol):
    import psutil
    p=verify(protocol);root=protocol.parent;m=old()
    launch=read(root/'queued_launch.json')
    require(launch['process']['pid']==os.getpid() and identity(os.getpid())['start_ticks']==launch['process']['start_ticks'],'Unregistered supervisor')
    write(root/'all_phase_started.json',dict(plan_sha256=sha(protocol),started_utc=now(),outer_labels_read=False))
    active=[]
    try:
        for i,name in enumerate(CASES):
            d=root/'runs'/name;d.mkdir(parents=True,exist_ok=False)
            cpus=p['cpu_pools'][i];log=(d/'controller.log').open('xb')
            command=[p['python_executable'],p['study_code'],'--protocol',str(protocol),'--case',name]
            write(d/'launch_intent.json',dict(plan_sha256=sha(protocol),case=name,created_utc=now(),automatic_retry=False))
            process=subprocess.Popen(command,cwd=ROOT,env=m.child_environment(p),stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True,preexec_fn=lambda pool=cpus:m._child_setup(pool))
            item=dict(case=name,directory=d,cpus=cpus,process=process,identity=None,log=log,
                started=time.monotonic(),known_processes={},peak_rss_mb=0.,failure=None,cpu_seen={},identities={})
            active.append(item)
            ident=identity(process.pid);require(ident,'Worker died before registration')
            item['identity']=ident;item['identities'][process.pid]=ident
            write(d/'process_metadata.json',dict(process=ident,host_namespace=host(),cpu_affinity=cpus,created_utc=now()))
        while active:
            for item in list(active):
                live,rss=m.sample_tree(item,psutil)
                for proc in live:
                    try:
                        c=proc.cpu_times();key=str(proc.pid)+':'+str(proc.create_time())
                        item['cpu_seen'][key]=max(item['cpu_seen'].get(key,0.),c.user+c.system)
                        observed=identity(proc.pid)
                        if observed:item['identities'][(proc.pid,observed['start_ticks'])]=observed
                    except(psutil.NoSuchProcess,psutil.ZombieProcess):pass
                if item['process'].poll() is None:
                    if rss>p['settings']['memory_mb']:item['failure']='aggregate_rss_limit_exceeded'
                    elif time.monotonic()-item['started']>7200:item['failure']='wall_deadline_exceeded'
                    elif psutil.virtual_memory().available<8192*1024**2:item['failure']='host_available_ram_below8192MiB'
                    if item['failure']:m.terminate_tree(item,psutil)
                if item['process'].poll() is not None:
                    d=item['directory'];receipt=d/'receipt.json'
                    if not receipt.is_file():write(receipt,dict(completed=True,passed=False,case=item['case'],
                        plan_sha256=sha(protocol),error=item['failure'] or 'worker_exited_without_receipt',
                        automatic_retry=False,outer_labels_read=False,receipt_origin='supervisor'))
                    value=read(receipt)
                    good=item['process'].returncode==0 and value.get('passed') is True and item['failure'] is None
                    # Require every observed descendant to be gone before recording terminal resource metadata.
                    remaining,_=m.sample_tree(item,psutil)
                    if remaining:
                        m.terminate_tree(item,psutil);good=False;item['failure']='descendants_survived_controller'
                    write(d/'supervisor.json',dict(passed=good,case=item['case'],process=item['identity'],host_namespace=host(),
                        plan_sha256=sha(protocol),returncode=item['process'].returncode,failure=item['failure'],
                        wall_seconds=time.monotonic()-item['started'],peak_rss_mb=item['peak_rss_mb'],
                        cpu_seconds_lower_bound=sum(item['cpu_seen'].values()),receipt_sha256=sha(receipt),
                        registered_processes=list(item['identities'].values()),
                        automatic_retry=False,outer_labels_read=False))
                    item['log'].close();active.remove(item)
            if active:time.sleep(.5)
        outcomes=completed(protocol)
        write(root/'all_phase_completed.json',dict(plan_sha256=sha(protocol),completed_utc=now(),
            outcomes=outcomes,outer_labels_read=False,automatic_retry=False))
    except BaseException as exc:
        for item in active:
            try:m.terminate_tree(item,psutil)
            except Exception:pass
        write(root/'supervisor_failed.json',dict(error=m.safe_error(exc),created_utc=now(),automatic_retry=False))
        raise
def launch(protocol):
    p=verify(protocol,full=True);root=protocol.parent
    with (root/'.launch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not any((root/n).exists() for n in ('launch_intent.json','queued_launch.json','all_phase_started.json','supervisor_failed.json')),'Already registered; duplicate/retry forbidden')
        m=old()
        # Verify exact previous terminal metadata and registered identities; never inspect external metrics.
        for rel,expected in [('v32_hourly_20261024',2),('v32_rev1_hourly_20261024',2)]:
            directory=ROOT/'experiments'/rel/'comparison_hourly'
            require((directory/'all_phase_completed.json').is_file(),'Preceding series not complete')
            marker=read(directory/'all_phase_completed.json')
            require(marker.get('attempt_count')==expected and marker.get('all_phase_attempts_completed') is True,'Previous terminal barrier invalid')
            receipts=list(directory.glob('runs/*/*/harness_receipt.json'))
            require(len(receipts)==expected,'Previous terminal receipt count differs')
            previous_hash=sha(directory/'comparison_plan.json')
            for receipt in receipts:
                value=read(receipt)
                require(value.get('completed') is True and value.get('plan_sha256')==previous_hash,'Previous terminal receipt identity differs')
            for record in list(directory.glob('launch_records/*.json'))+list(directory.glob('detached_launch*.json')):
                row=read(record);ident=row.get('process') or row.get('identity')
                if ident and 'pid' in ident:
                    actual=identity(int(ident['pid']));require(actual is None or str(actual['start_ticks'])!=str(ident['start_ticks']) or actual['state']=='Z','Previous registered runner remains active')
        current=datetime.now(timezone.utc)
        write(root/'machine_budget_started.json',dict(machine_started_utc=current.isoformat(),
            deadline_utc=(current+timedelta(seconds=43200)).isoformat(),total_seconds=43200,host_namespace=host()))
        write(root/'launch_intent.json',dict(created_utc=now(),plan_sha256=sha(protocol),automatic_retry=False))
        with (root/'supervisor.log').open('xb') as log:
            process=subprocess.Popen([p['python_executable'],str(Path(__file__).resolve()),'supervise','--protocol',str(protocol)],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=m.child_environment(p))
        try:
            ident=identity(process.pid);require(ident,'Supervisor exited before registration')
            write(root/'queued_launch.json',dict(process=ident,host_namespace=host(),created_utc=now(),plan_sha256=sha(protocol)))
        except BaseException as exc:
            if process.poll() is None:
                process.terminate()
                try:process.wait(timeout=3)
                except subprocess.TimeoutExpired:process.kill();process.wait(timeout=3)
            write(root/'launch_failed.json',dict(created_utc=now(),error=m.safe_error(exc),automatic_retry=False))
            raise
    print(json.dumps(dict(started=True,process=ident,cases=CASES,seconds_per_case=7200,outer_labels_read=False)))
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=('freeze','verify','launch','supervise','status'))
    parser.add_argument('--protocol',type=Path,default=HERE.parent/'study_plan.json');args=parser.parse_args();path=args.protocol.resolve()
    if args.command=='freeze':freeze(path)
    elif args.command=='verify':verify(path,full=True);print('{"passed":true}')
    elif args.command=='launch':launch(path)
    elif args.command=='supervise':
        # Parent publishes registration before child enters any fitting phase.
        for _ in range(100):
            if (path.parent/'queued_launch.json').is_file():break
            time.sleep(.05)
        supervise(path)
    else:print(json.dumps(completed(path)))
if __name__=='__main__':main()
