"""Fail-stop support for one source-bound V41 run; no launch, API or data evaluation."""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import threading
import time

CASES = ("original_regression", "original_classification_shift")
IDENTITY_KEYS = ("pid", "start_ticks", "boot_id", "namespace")
TRIAL = re.compile(r"(?:t\d+|research_\d+_f\d+_(?:candidate|baseline)|screen_\d+|refit_\w+)(?:_[a-f0-9]+)?\Z")
PLANNER_CONTRACT_REJECTIONS = frozenset({
    'planner_response_schema','research_action_schema','planner_batch_budget',
    'feature_request_schema','candidate_schema','ungrounded_evidence',
    'research_action_evidence','repair_ungrounded_evidence'})
SEMANTIC_ADMISSION_REASONS = frozenset({
    'planner_response_schema','planner_batch_budget','research_action_schema','research_action_evidence',
    'feature_request_schema','ensemble_requires_tool','features_disabled','feature_code_reference',
    'incompatible_recipe_semantics','unknown_feature_column','unsupported_task_family',
    'unsupported_unsupervised_features','ungrounded_evidence','invalid_execution_parameters',
    'candidate_schema','repair_ungrounded_evidence','repair_candidate_schema',
    'feature_hypothesis_candidate_schema','feature_ast_validation','review_evidence_invalid','invalid_candidate'})
SEMANTIC_ROLES = frozenset({'planner','review','feature_hypothesis','feature_coder','feature_code_repair','repair'})


def semantic_failure(row):
    """Safe marker metadata only; Scanner separately binds preceding wire events."""
    marker=row.get('failure')
    expected={'call','purpose','request_sha256','request_bound','stage','category','reason',
        'automatic_retry','proposal_index','proposal_sha256','error_sha256'}
    if (not isinstance(marker,dict) or set(marker)!=expected
            or type(marker.get('call')) is not int or marker['call']<=0
            or marker.get('purpose') not in SEMANTIC_ROLES
            or not isinstance(marker.get('request_sha256'),str)
            or re.fullmatch(r'[0-9a-f]{64}',marker['request_sha256']) is None
            or marker.get('request_bound') is not True
            or marker.get('category')!='semantic_admission'
            or marker.get('stage') not in {'parser','queue','review','code_validation'}
            or marker.get('reason') not in SEMANTIC_ADMISSION_REASONS
            or marker.get('automatic_retry') is not False
            or not (marker.get('proposal_index') is None or type(marker['proposal_index']) is int
                and marker['proposal_index']>=0)
            or not (marker.get('proposal_sha256') is None or isinstance(marker['proposal_sha256'],str)
                and re.fullmatch(r'[0-9a-f]{64}',marker['proposal_sha256']))
            or not isinstance(marker.get('error_sha256'),str)
            or re.fullmatch(r'[0-9a-f]{64}',marker['error_sha256']) is None
            or not isinstance(row.get('error'),str) or len(row['error'])>1600
            or row.get('quality_measured') is not False
            or row.get('transport_outcome_modified') is not False):
        return {'code':'semantic_failure_marker_invalid','source':'llm_events.jsonl',
            'event':'semantic_admission_failure'}
    return {'code':'semantic_admission_failure','source':'llm_events.jsonl','event':'semantic_admission_failure',
        'call':marker['call'],'purpose':marker['purpose'],'request_sha256':marker['request_sha256'],
        'reason':marker['reason'],'stage':marker['stage'],'automatic_retry':False}


def host():
    return {"boot_id": Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            "pid_namespace": os.readlink('/proc/self/ns/pid'), "pid1_comm": Path('/proc/1/comm').read_text().strip()}


def process(pid):
    if type(pid) is not int or pid <= 0: return None
    try:
        parts=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return {"pid":pid,"start_ticks":parts[19],"state":parts[0],"ppid":int(parts[1]),
                "boot_id":host()['boot_id'],"namespace":os.readlink(f'/proc/{pid}/ns/pid')}
    except (OSError,ValueError,IndexError): return None


def same_identity(observed, expected):
    return isinstance(observed,dict) and isinstance(expected,dict) and all(
        observed.get(k) == expected.get(k) for k in IDENTITY_KEYS)


def strict(raw):
    def pairs(values):
        result={}
        for k,v in values:
            if k in result: raise ValueError('duplicate_metadata_key')
            result[k]=v
        return result
    def finite_float(value):
        number=float(value)
        if not math.isfinite(number): raise ValueError('nonfinite_metadata')
        return number
    return json.loads(raw,object_pairs_hook=pairs,parse_float=finite_float,
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite_metadata')))


def new_file(path, value):
    with Path(path).open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False); f.write('\n')


def failure(row, source):
    """A poor score or policy/admission rejection is never an execution failure."""
    event=row.get('event'); code=None
    if source=='llm_events.jsonl':
        if event=='semantic_admission_failure': return semantic_failure(row)
        elif event in {'proposal_rejected','proposal_rejection_feedback'} and row.get('reason') in PLANNER_CONTRACT_REJECTIONS:
            code='planner_contract_rejection'
        elif event in {'context_integrity_rejected','context_budget_rejected'}: code=event
        elif event in {'error','parse_error','validation_error'}: code='request_or_schema_error'
        elif event in {'response','request_outcome'} and row.get('status') in {'error','failed','timeout'}:
            code='request_or_schema_error'
    elif source=='events.jsonl':
        if event in {'trial_failed','screen_fit_failed'}: code='worker_execution_failure'
        elif event=='research_action_complete' and isinstance(row.get('result'),dict) \
                and row['result'].get('status') in {'error','failed','timeout','cancelled'}:
            code='research_execution_failure'
        elif event in {'coding_phase_failed','llm_review_failed'}: code='request_or_schema_error'
    if code is None: return None
    result={'code':code,'source':source,'event':event}
    if code=='planner_contract_rejection': result['reason']=row['reason']
    if type(row.get('call')) is int and row['call']>0: result['call']=row['call']
    if isinstance(row.get('trial_id'),str) and TRIAL.fullmatch(row['trial_id']): result['trial_id']=row['trial_id']
    if type(row.get('api_called')) is bool: result['api_called']=row['api_called']
    if isinstance(row.get('purpose'),str) and row['purpose'] in {'planner','reviewer','coder','repair','inspector'}:
        result['purpose']=row['purpose']
    return result


class Scanner:
    def __init__(self, root):
        self.root=Path(root).resolve(); self.offsets={}; self.wire_states={}

    def bind_semantic_marker(self, row, key, issue):
        """Track only safe request identities while consuming newly appended lines."""
        state=self.wire_states.setdefault(key,{'requests':{},'responses':{}})
        call=row.get('call');event=row.get('event')
        if event in {'request','response'} and type(call) is int and call>0:
            identity=(row.get('purpose'),row.get('request_sha256'))
            if event=='request':
                if call in state['requests']:state['requests'][call]=None
                else:state['requests'][call]=identity
            elif row.get('status')=='ok' and state['requests'].get(call)==identity:
                if call in state['responses']:state['responses'][call]=None
                else:state['responses'][call]=identity
        if issue and issue['code']=='semantic_admission_failure':
            identity=(issue['purpose'],issue['request_sha256'])
            if not (state['requests'].get(issue['call'])==identity
                    and state['responses'].get(issue['call'])==identity):
                issue={**issue,'code':'semantic_failure_marker_provenance_invalid'}
        return issue

    def scan(self):
        failures=[]
        for case in CASES:
            parent=self.root/'runs'/'s20261028'/'v41'/case/'task'/'frankenml_runs'
            works=[p for p in parent.glob('*') if p.is_dir()]
            if len(works)>1: failures.append({'case':case,'code':'ambiguous_workdir'}); continue
            for work in works:
                if not work.resolve().is_relative_to(parent.resolve()) or not parent.resolve().is_relative_to(self.root):
                    failures.append({'case':case,'code':'metadata_path_escapes_run'}); continue
                for name in ('llm_events.jsonl','events.jsonl'):
                    path=work/name
                    if not path.exists(): continue
                    if path.is_symlink() or not path.resolve().is_relative_to(work.resolve()):
                        failures.append({'case':case,'code':'metadata_path_escapes_run'}); continue
                    stat=path.stat(); key=str(path); old=self.offsets.get(key)
                    offset=old[2] if old else 0
                    if old and ((stat.st_dev,stat.st_ino)!=old[:2] or stat.st_size<offset):
                        failures.append({'case':case,'code':'metadata_replaced_or_truncated'}); continue
                    with path.open('rb') as stream:
                        stream.seek(offset); raw=stream.read()
                    lines=raw.splitlines(keepends=True)
                    if lines and not lines[-1].endswith(b'\n'): lines.pop()
                    consumed=0
                    for line in lines:
                        start=offset+consumed; consumed+=len(line)
                        if not line.strip(): continue
                        try:
                            row=strict(line)
                            if not isinstance(row,dict): raise ValueError('invalid_event')
                            issue=failure(row,name)
                            if name=='llm_events.jsonl': issue=self.bind_semantic_marker(row,key,issue)
                        except (ValueError,UnicodeError): issue={'code':'malformed_complete_metadata','source':name}
                        if issue:
                            failures.append({**issue,'case':case,'metadata_path':str(path),
                                'byte_offset':start,'line_sha256':hashlib.sha256(line).hexdigest()})
                    self.offsets[key]=(stat.st_dev,stat.st_ino,offset+consumed)
        return failures


class ChainScanner:
    """Consume only immutable reports published by this plan-bound watcher.

    The observer performs its full audit every 30 seconds. This scanner reacts
    within the two-second safety poll after that audit publishes a finding.
    A snapshot may legitimately precede later appends to live metadata.
    """
    def __init__(self, root, plan, digest, output):
        self.root=Path(root).resolve();self.plan=plan;self.digest=digest
        self.output=Path(output).resolve();self.seen={}
        if self.output != self.root.parent/'live_tracing': raise ValueError('chain_output_path_differs')

    def scan(self):
        failures=[]
        scripts=Path(__file__).resolve().parent
        for case in CASES:
            directory=self.output/case;path=directory/'chain_binding.json'
            if not path.exists(): continue
            try:
                expected_sources={str((scripts/name).resolve()):self.plan['dependency_sha256'].get(str((scripts/name).resolve()))
                    for name in ('observe_v41_rev14_early_chain.py','audit_v41_rev18_tools.py')}
                if path.is_symlink() or not path.resolve().is_relative_to(self.output): raise ValueError('chain_binding_path_invalid')
                stat=path.stat(); key=(stat.st_dev,stat.st_ino,stat.st_mtime_ns,stat.st_size)
                if self.seen.get(case)==key: continue
                if stat.st_size>65536: raise ValueError('chain_binding_oversize')
                binding=strict(path.read_bytes())
                if binding.get('schema')!='v41_rev14_chain_binding_v1' or binding.get('protocol_sha256')!=self.digest \
                    or binding.get('archive_sha256')!=self.plan['archives']['v41']['sha256'] \
                    or binding.get('case')!=case or binding.get('source_sha256')!=expected_sources \
                    or any(not digest or hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest
                           for name,digest in expected_sources.items()):
                    raise ValueError('chain_binding_source_or_plan_differs')
                parent=self.root/'runs'/'s20261028'/'v41'/case/'task'/'frankenml_runs'
                work=Path(binding['workdir'])
                if not work.is_absolute() or work.resolve()!=work or work.parent!=parent \
                    or not work.is_dir() or not work.resolve().is_relative_to(self.root):
                    raise ValueError('chain_workdir_differs')
                record=binding['report'];report_path=Path(record['path'])
                if report_path.is_symlink() or report_path.parent!=directory/'chain_reports' \
                    or not report_path.resolve().is_relative_to(directory.resolve()) \
                    or report_path.stat().st_size>8*1024*1024:
                    raise ValueError('chain_report_path_invalid')
                raw=report_path.read_bytes()
                if hashlib.sha256(raw).hexdigest()!=record['sha256']: raise ValueError('chain_report_hash_differs')
                report=strict(raw)
                if report.get('schema')!='v41_rev14_early_live_chain_observer_v1' \
                    or report.get('archive_sha256')!=binding['archive_sha256'] \
                    or report.get('workdir')!=str(work) or not isinstance(report.get('issues'),list) \
                    or report.get('status') not in {'pending','chain_observed','needs_review'} \
                    or report.get('api_calls')!=0 or report.get('fits')!=0 or report.get('external_data_read') is not False:
                    raise ValueError('chain_report_contract_differs')
                self.seen[case]=key
                if report['issues'] or report['status']=='needs_review':
                    failures.append({'code':'early_chain_integrity_failure','case':case,
                        'issue_count':len(report['issues']),'report_sha256':record['sha256']})
            except (KeyError,TypeError,ValueError,OSError):
                failures.append({'code':'early_chain_binding_invalid','case':case})
        return failures


class OwnedRun:
    def __init__(self, root, plan, digest):
        self.root=Path(root).resolve();self.plan=plan;self.digest=digest;self.known={};self.roots={}
        if host()!=plan['host_namespace']: raise ValueError('monitor_host_namespace_differs')

    def refresh(self, *, registrations=True):
        if host()!=self.plan['host_namespace']: raise ValueError('monitor_host_namespace_changed')
        paths=[self.root/'detached_launch_000.json',*(self.root/'launch_records'/f's20261028__v41__{case}.json' for case in CASES)]
        for path in paths if registrations else ():
            if not path.exists(): continue
            if path.is_symlink() or not path.resolve().is_relative_to(self.root): raise ValueError('registration_path_invalid')
            try: row=strict(path.read_bytes())
            except json.JSONDecodeError: continue # incomplete initial write; no ownership inferred
            if row.get('plan_sha256')!=self.digest or row.get('host_namespace')!=self.plan['host_namespace']:
                raise ValueError('registration_plan_or_host_differs')
            identity=row.get('process',{})
            if set(identity)!={'pid','start_ticks'} or type(identity['pid']) is not int or identity['pid']<=1 or not isinstance(identity['start_ticks'],str) or not identity['start_ticks'].isdigit():
                raise ValueError('registration_identity_invalid')
            full={**identity,'boot_id':self.plan['host_namespace']['boot_id'],'namespace':self.plan['host_namespace']['pid_namespace']}
            if full['pid']==os.getpid(): raise ValueError('watcher_cannot_own_itself')
            prior=self.roots.get(full['pid'])
            if prior is not None and prior!=full: raise ValueError('registration_changed')
            self.roots[full['pid']]=full; self.known[full['pid']]=full
        snapshot={}
        for p in Path('/proc').iterdir():
            if not p.name.isdigit(): continue
            item=process(int(p.name))
            if item and item['namespace']==self.plan['host_namespace']['pid_namespace']:
                snapshot[item['pid']]=item
        owned={pid for pid,x in self.known.items() if same_identity(snapshot.get(pid),x)}
        while True:
            grown=owned|{pid for pid,x in snapshot.items() if x['ppid'] in owned}
            if grown==owned: break
            owned=grown
        for pid in owned:
            if pid==os.getpid(): raise ValueError('ownership_closure_contains_watcher')
            self.known[pid]={k:snapshot[pid][k] for k in IDENTITY_KEYS}
        return {pid:snapshot[pid] for pid in owned}

    def signal(self,pid,sig):
        if host()!=self.plan['host_namespace']: raise ValueError('monitor_host_namespace_changed')
        expected=self.known.get(pid)
        if pid==os.getpid() or expected is None: return False
        if not hasattr(os,'pidfd_open') or not hasattr(signal,'pidfd_send_signal'):
            raise ValueError('race_free_pidfd_signal_unavailable')
        descriptor=None
        try:
            # Open a kernel handle first, then revalidate identity. PID reuse
            # after validation cannot redirect the signal to a different task.
            descriptor=os.pidfd_open(pid,0)
            if not same_identity(process(pid),expected): return False
            signal.pidfd_send_signal(descriptor,sig,None,0)
            return True
        except ProcessLookupError: return False
        finally:
            if descriptor is not None: os.close(descriptor)

    def stop(self,output,causes):
        output=Path(output)
        try: self.refresh()
        except (ValueError, OSError):
            # Retire only previously verified ownership if a new registry is malformed.
            self.refresh(registrations=False)
        if not self.roots: raise ValueError('no_verified_registered_roots_to_stop')
        new_file(output/'fail_stop_intent.json',{'schema':'v41_fail_stop_intent_v1','epoch':time.time(),
            'plan_sha256':self.digest,'host_namespace':self.plan['host_namespace'],'causes':causes,
            'registered_roots':list(self.roots.values()),'automatic_retry':False,'receipts_modified':False,'external_data_read':False})
        frozen=False; signals=[]
        try:
            for _ in range(200):
                members=self.refresh(registrations=False)
                for pid in sorted(members,key=lambda p:p not in self.roots):
                    if members[pid]['state'] not in {'T','t','Z'} and self.signal(pid,signal.SIGSTOP): signals.append({'pid':pid,'signal':'STOP'})
                time.sleep(.005); latest=self.refresh(registrations=False)
                if set(latest)<=set(members) and all(x['state'] in {'T','t','Z'} for x in latest.values()): frozen=True;break
        finally:
            # KILL frozen descendants before roots; no resume/fork window.
            members=self.refresh(registrations=False)
            for pid in sorted(members,key=lambda p:p in self.roots):
                if self.signal(pid,signal.SIGKILL): signals.append({'pid':pid,'signal':'KILL'})
        until=time.monotonic()+8
        while time.monotonic()<until:
            remaining=self.refresh(registrations=False)
            if not remaining: break
            time.sleep(.05)
        remaining=self.refresh(registrations=False)
        result={'schema':'v41_fail_stop_retirement_v1','epoch':time.time(),'plan_sha256':self.digest,
            'host_namespace':self.plan['host_namespace'],'registered_roots':list(self.roots.values()),
            'owned_processes':list(self.known.values()),'ownership_frozen':frozen,'signals':signals,
            'remaining':list(remaining.values()),'all_owned_processes_retired':not remaining,
            'automatic_retry':False,'resume_forbidden':True,'receipts_modified':False,'external_data_read':False}
        new_file(output/'fail_stop_retired.json',result)
        if remaining or not frozen: raise ValueError('owned_process_retirement_incomplete')
        return result


class Monitor:
    """Independent two-second scanner; expensive trace exports cannot delay it."""
    def __init__(self, root, plan, digest, output, atomic, max_seconds, startup_clock, clock):
        self.root=Path(root);self.plan=plan;self.digest=digest;self.output=Path(output)
        self.atomic=atomic;self.max_seconds=max_seconds;self.scanner=Scanner(root)
        self.clock=clock;self.startup_clock=clock.validate_startup_clock(startup_clock)
        if max_seconds!=clock.MAX_TOTAL_SECONDS:raise ValueError("Exact bounded monitor lifetime required")
        self.chain_scanner=ChainScanner(root,plan,digest,output)
        self.owner=OwnedRun(root,plan,digest); self.active_count=0
        self.shutdown=threading.Event();self.armed=threading.Event();self.failed=threading.Event()
        self.thread=threading.Thread(target=self.run,name='v41-owned-fail-stop',daemon=False)

    def start(self):
        self.thread.start()
        if not self.armed.wait(5) or self.failed.is_set():
            self.close();raise ValueError('fail_stop_monitor_could_not_arm')

    def clock_causes(self):
        now=time.monotonic();path=self.root/'timed_dispatch_grant.json'
        if now>=self.startup_clock['started_monotonic']+self.clock.MAX_TOTAL_SECONDS:
            return [{'code':'monitor_absolute_deadline'}]
        if not path.exists():
            return [{'code':'startup_budget_exhausted'}] if now>=self.startup_clock['startup_deadline_monotonic'] else []
        grant=strict(path.read_bytes());supervisor=strict((self.root/'detached_launch_000.json').read_bytes())
        watcher=strict((self.output/'registration.json').read_bytes())
        namespace=self.plan['host_namespace'];binding={'protocol_sha256':self.digest,
            'authorization_sha256':self.plan['user_extension']['record']['sha256'],
            'candidate_sha256':self.plan['archives']['v41']['sha256'],
            'host':{'boot_id':namespace['boot_id'],'namespace':namespace['pid_namespace']},
            'supervisor':{**supervisor['process'],'boot_id':namespace['boot_id'],'namespace':namespace['pid_namespace']},
            'watcher':watcher['process']}
        tasks=[job['attempt_id'] for job in self.plan['schedule']]
        self.clock.validate_grant(grant,self.startup_clock,binding,tasks)
        if now>=grant['hard_deadline_monotonic']:return [{'code':'fixed_dispatch_hard_deadline'}]
        claims=[]
        for task in tasks:
            q=self.root/'dispatch_claims'/(task.replace('/','__')+'.json')
            if q.exists():
                claim=strict(q.read_bytes())
                if claim.get('status')!='CLAIMED':return [{'code':'task_dispatch_claim_rejected'}]
                process=next(row['process'] for row in grant['prepared'] if row['role']==task)
                expected=self.clock.validate_dispatch(grant,self.startup_clock,binding,tasks,task,process,
                    claim['claimed_at'],claim['claimed_monotonic'],lambda identity:True)
                if claim!=expected:return [{'code':'task_dispatch_claim_changed'}]
                claims.append(claim)
        if now>grant['dispatch_deadline_monotonic'] and len(claims)!=2:return [{'code':'task_dispatch_deadline'}]
        return []

    def run(self):
        start=time.monotonic(); reason='shutdown'; iterations=0
        try:
            while not self.shutdown.is_set():
                iterations+=1; self.active_count=len(self.owner.refresh())
                causes=self.scanner.scan()+self.chain_scanner.scan()+self.clock_causes()
                launch_failure=self.root/'launch_failed.json'
                if launch_failure.exists():
                    try: failure_record=strict(launch_failure.read_bytes())
                    except json.JSONDecodeError: failure_record={}
                    if failure_record.get('plan_sha256')==self.digest:
                        causes.append({'code':'launch_or_probe_failed','source_sha256':hashlib.sha256(launch_failure.read_bytes()).hexdigest()})
                if causes:
                    self.failed.set();reason='failure_observed'
                    if not self.owner.roots and any(x['code']=='launch_or_probe_failed' for x in causes):
                        # The launcher refused dispatch. No experiment-owned
                        # identity exists and the monitor must not infer one.
                        new_file(self.output/'fail_stop_intent.json',{'schema':'v41_fail_stop_intent_v1',
                            'epoch':time.time(),'plan_sha256':self.digest,'causes':causes,'registered_roots':[],
                            'automatic_retry':False,'receipts_modified':False,'external_data_read':False})
                        new_file(self.output/'fail_stop_retired.json',{'schema':'v41_fail_stop_retirement_v1',
                            'epoch':time.time(),'plan_sha256':self.digest,'reason':'not_dispatched',
                            'registered_roots':[],'owned_processes':[],'signals':[],'remaining':[],
                            'all_owned_processes_retired':True,'automatic_retry':False,'receipts_modified':False})
                        break
                    self.owner.stop(self.output,causes);break
                self.atomic(self.output/'armed.json',{'armed':True,'epoch':time.time(),
                    'protocol_sha256':self.digest,'poll_seconds':2.,'iterations':iterations,'monotonic':time.monotonic()})
                self.armed.set()
                self.shutdown.wait(2.)
        except Exception as exc:
            self.failed.set();reason='monitor_failure'
            self.atomic(self.output/'monitor_error.json',{'epoch':time.time(),
                'exception_type':type(exc).__name__,'protocol_sha256':self.digest,'automatic_retry':False})
            # A monitor fault must not allow training to continue unobserved.
            if not (self.output/'fail_stop_intent.json').exists():
                try: self.owner.stop(self.output,[{'code':'fail_stop_monitor_fault','exception_type':type(exc).__name__}])
                except Exception as retirement:
                    self.atomic(self.output/'monitor_retirement_error.json',{'epoch':time.time(),
                        'exception_type':type(retirement).__name__,'manual_action_required':True})
        finally:
            self.atomic(self.output/'fast_monitor_completed.json',{'epoch':time.time(),
                'reason':reason,'iterations':iterations,'models_fitted':0,'api_calls':0})

    def close(self):
        self.shutdown.set()
        if self.thread.ident is not None: self.thread.join(12)
        if self.thread.is_alive(): raise ValueError('monitor_thread_did_not_retire')
