"""Credential-free real-OS startup handshake with four explicitly fake actors.

No model, source/runtime inventory, dataset, API, benchmark or actual wave is
started. Root invokes this separately after source review. Only the late-clock
negative checks inject timestamps; the main handshake uses real shared clocks.
"""
import argparse
import copy
import datetime
import hashlib
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import queue
import time

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('startup_clock',HERE/'v41_rev14_startup_clock.py')
clock=importlib.util.module_from_spec(spec);spec.loader.exec_module(clock)
TASKS=['stub_regression','stub_classification']


def identity(pid=None):
    pid=pid or os.getpid();raw=Path('/proc',str(pid),'stat').read_text();fields=raw[raw.rfind(')')+2:].split()
    return {'pid':pid,'start_ticks':fields[19],'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            'namespace':os.readlink('/proc/'+str(pid)+'/ns/pid')}


def alive(record):
    try:return identity(record['pid'])==record
    except FileNotFoundError:return False


def publish(path,value):clock._publish(path,value)
def read(path):return json.loads(Path(path).read_text())
def pin(path):return {'path':str(Path(path).resolve()),'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest()}


def actor(role,root,send,receive,all_stop,watcher_stop,grant_event,publication_paused,allow_publication):
    root=Path(root);own=identity();registration={'role':role,'identity':own}
    if role=='watcher':registration['startup_clock']=clock.make_startup_clock(time.time(),time.monotonic())
    publish(root/(role+'_registered.json'),registration)
    send.put({'event':'registered','role':role,'identity':own})
    if role=='watcher':
        watcher_stop.wait(30);return
    context=receive.get(timeout=20);start,binding=context['clock'],context['binding']
    prepared=clock.make_prepared(start,binding,role,own,'f'*64,time.time(),time.monotonic())
    publish(root/(role+'_prepared.json'),prepared);send.put({'event':'prepared','role':role})
    if role=='supervisor':
        command=receive.get(timeout=20);assert command=='issue_grant'
        records=[read(root/(r+'_prepared.json')) for r in ['supervisor',*TASKS]]
        original_publish=clock._publish
        def paused(path,value):
            if Path(path)==root/'grant.json':
                publication_paused.set();assert allow_publication.wait(15)
            return original_publish(path,value)
        clock._publish=paused
        grant=clock.create_grant(root/'grant.json',start,binding,records,TASKS,time.time(),time.monotonic(),alive)
        send.put({'event':'grant_published','grant_sha256':grant['grant_sha256']});grant_event.set()
    else:
        try:clock.validate_dispatch({'status':'PENDING'},start,binding,TASKS,role,own,time.time(),time.monotonic(),alive)
        except clock.StartupError:send.put({'event':'blocked_before_grant','role':role})
        else:raise AssertionError('stub execution gate passed without grant')
        assert grant_event.wait(20)
        grant=read(root/'grant.json')
        claim=clock.claim_dispatch(root/(role+'_claim.json'),grant,start,binding,TASKS,role,own,time.time(),time.monotonic(),alive)
        # This is the only simulated execution marker. It performs no work.
        publish(root/(role+'_simulated_gate.json'),{'stub_only':True,'model_operations':0,'claim':claim})
        try:clock.claim_dispatch(root/(role+'_claim.json'),grant,start,binding,TASKS,role,own,time.time(),time.monotonic(),alive)
        except clock.StartupError:duplicate=True
        else:duplicate=False
        send.put({'event':'claimed','role':role,'claim':claim,'duplicate_rejected':duplicate})
    all_stop.wait(30)


def main(args):
    root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=False)
    own=identity();publish(root/'actor_started.json',{'identity':own,'stub_only':True,'api_calls':0,'fits':0,'constructors':0})
    # Do not propagate incidental local credential variables into spawned stubs.
    for key in list(os.environ):
        if any(part in key.upper() for part in ('API_KEY','AUTHORIZATION','CREDENTIAL','TOKEN')):os.environ.pop(key,None)
    context=multiprocessing.get_context('spawn');messages=context.Queue()
    all_stop=context.Event();watcher_stop=context.Event();grant_event=context.Event()
    paused=context.Event();allow=context.Event();processes={};inboxes={};registered={};launched={};checks={};claims={}
    failure=None;signals=0;started=time.monotonic()
    try:
        for role in ['watcher','supervisor',*TASKS]:
            inboxes[role]=context.Queue()
            process=context.Process(target=actor,args=(role,str(root),messages,inboxes[role],all_stop,watcher_stop,grant_event,paused,allow))
            process.start();processes[role]=process;launched[role]=identity(process.pid)
            publish(root/(role+'_launch.json'),{'role':role,'identity':launched[role]})
        while len(registered)<4:
            message=messages.get(timeout=15);assert message['event']=='registered'
            registered[message['role']]=message['identity'];assert alive(message['identity'])
            assert registered[message['role']]==launched[message['role']]
        start=read(root/'watcher_registered.json')['startup_clock']
        host={k:own[k] for k in ('boot_id','namespace')}
        binding={'protocol_sha256':'1'*64,'authorization_sha256':'2'*64,'candidate_sha256':'3'*64,
                 'host':host,'supervisor':registered['supervisor'],'watcher':registered['watcher']}
        publish(root/'stub_context.json',{'clock':start,'binding':binding,'injected_stub_hashes':True,'no_real_permission_or_protocol':True})
        for role in ['supervisor',*TASKS]:inboxes[role].put({'clock':start,'binding':binding})
        ready=set();blocked=set()
        while len(ready)<3 or len(blocked)<2:
            message=messages.get(timeout=15)
            if message['event']=='prepared':ready.add(message['role'])
            elif message['event']=='blocked_before_grant':blocked.add(message['role'])
            else:raise AssertionError('Unexpected readiness event')
        checks['both_wrappers_blocked_before_grant']=blocked==set(TASKS)
        assert not list(root.glob('*_simulated_gate.json'))
        inboxes['supervisor'].put('issue_grant');assert paused.wait(15)
        checks['exclusive_marker_exists_before_publication']=clock.claim_marker_path(root/'grant.json').exists()
        checks['public_grant_absent_while_writer_paused']=not (root/'grant.json').exists()
        assert all(checks.values())
        records=[read(root/(r+'_prepared.json')) for r in ['supervisor',*TASKS]]
        try:clock.create_grant(root/'grant.json',start,binding,records,TASKS,time.time(),time.monotonic(),alive)
        except clock.StartupError:checks['duplicate_grant_rejected_during_paused_publication']=True
        else:raise AssertionError('duplicate grant permitted')
        allow.set()
        while len(claims)<2:
            message=messages.get(timeout=15)
            if message['event']=='claimed':claims[message['role']]=message
            else:assert message['event']=='grant_published'
        grant=read(root/'grant.json');clock.validate_grant(grant,start,binding,TASKS)
        checks['same_fixed_grant_received_by_both']=all(v['claim']['grant_sha256']==grant['grant_sha256'] for v in claims.values())
        checks['both_claimed_once']=all(v['duplicate_rejected'] for v in claims.values())
        checks['both_keep_full_10800_budget']=all(v['claim']['task_deadline_monotonic']==v['claim']['claimed_monotonic']+10800 for v in claims.values())
        checks['dispatch_within_60']=all(v['claim']['claimed_monotonic']<=grant['dispatch_deadline_monotonic'] for v in claims.values())
        revoked=copy.deepcopy(binding);revoked['authorization_sha256']='a'*64
        try:clock.validate_grant(grant,start,revoked,TASKS)
        except clock.StartupError:checks['revoked_permission_rejected']=True
        else:raise AssertionError('revoked permission accepted')
        try:clock.validate_dispatch(grant,start,binding,TASKS,TASKS[0],registered[TASKS[0]],time.time(),grant['dispatch_deadline_monotonic']+.001,alive)
        except clock.StartupError:checks['injected_late_dispatch_rejected']=True
        else:raise AssertionError('late dispatch accepted')
        try:clock.create_grant(root/'late_grant_rejection.json',start,binding,records,TASKS,time.time(),start['startup_deadline_monotonic']+.001,alive)
        except clock.StartupError:checks['injected_late_grant_rejected']=True
        else:raise AssertionError('late grant accepted')
        watcher_stop.set();processes['watcher'].join(5);assert not alive(registered['watcher'])
        try:clock.validate_dispatch(grant,start,binding,TASKS,TASKS[0],registered[TASKS[0]],time.time(),grant['granted_monotonic']+1,alive)
        except clock.StartupError:checks['actually_retired_watcher_blocks_dispatch']=True
        else:raise AssertionError('dead watcher accepted')
        assert all(checks.values())
    except Exception as exc:failure={'error_type':type(exc).__name__,'safe_reason':str(exc)[:500]}
    finally:
        allow.set();all_stop.set();watcher_stop.set()
        for role,process in processes.items():
            process.join(5)
            if process.is_alive():
                record=launched.get(role)
                if record is not None and alive(record):process.terminate();signals+=1;process.join(5)
    remaining=[r for r in launched.values() if alive(r)]
    report={'schema':'v41_rev14_startup_handshake_smoke_v1','status':'PASS' if failure is None and len(registered)==4 and not remaining else 'FAIL',
        'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'actor':own,'registered_test_actors':registered,'launched_test_actors':launched,
        'remaining':remaining,'all_four_test_actors_retired':len(registered)==4 and not remaining,
        'exitcodes':{r:p.exitcode for r,p in processes.items()},'checks':checks,'failure':failure,'signals_sent':signals,
        'wall_seconds':time.monotonic()-started,'helper':pin(HERE/'v41_rev14_startup_clock.py'),'script':pin(__file__),
        'stub_payloads_only':True,'model_operations':0,'api_calls':0,'fits':0,'constructors':0,'data_files_read':False,
        'time_injection':'Only negative late-admission checks inject a future monotonic timestamp; main handshake uses actual wall and monotonic clocks.',
        'scope':'Real OS processes/files, readiness barrier and one grant/claims only. No model validation or real training wave.'}
    publish(root/'summary.json',report)
    print(json.dumps({'summary':pin(root/'summary.json'),'status':report['status']}))
    return 0 if report['status']=='PASS' else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True)
    raise SystemExit(main(parser.parse_args()))
