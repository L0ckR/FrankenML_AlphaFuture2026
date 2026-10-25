#!/usr/bin/env python3
"""Four exact V27 live-LLM runs after V26; one combined twenty-attempt barrier.

Frozen V26 helpers are imported into private module instances. Their files,
archives, attempts and protocol are never modified by this additive harness.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PRIOR_RUNNER_SHA = '34ea06abe6fa1c812762482f2ba09944a02cfea7043c7c3d4b10ce9bb99f3516'
PRIOR_PLAN_SHA = 'd60e817140290bfee7a9b564d0849394d49e61a02f414a4fbd4c6db3909c4058'
CANDIDATE_SHA = '0cceae49b9bc2bcee4e41f8da9b5c049c61c88c44b3e4d0d4eab0bd529f3c93a'
PURPOSE = 'exact_v27_live_mimo_four_hourly_tasks_after_frozen_v26'
CASES = ('original_regression','original_classification_shift','sgemm_runtime','twenty_newsgroups_text')
ARMS = ('v27',)
SETTINGS = {'seconds':3600,'threads':8,'memory_mb':24576,'seed':20261028,
    'policy':'portfolio','refit':True,'trial_seconds':720,'trials':10000,
    'secondary_fits':40000,'llm_max_calls':1000,'llm_max_tokens':16000000}
PURPOSE_ADAPTER = 'private_v26_executor_projection_v27_to_modern_v26_slot'
LIMITATIONS = [
    'Four V27 attempts, one seed and one split each; exact V26 outputs are reused, with no additional control fits. This is a sequential integrated-release comparison, not a randomized causal test of ensembles.',
    'The new protocol is frozen before observing V26 outer outcomes. Originals are previously exposed diagnostics. SGEMM and20Newsgroups are reused preregistered V26 tasks, not newly introduced V27 holdouts.',
    'The unchanged predecessor may execute its already authorized sixteen-attempt evaluator. This new runner reads no predecessor quality or outer arrays until all16 predecessor and all4 V27 attempts are terminal and sealed.',
    'Each attempt has one3600-second ceiling including imports/API/search/refit/prediction,8 logical CPUs and24576MiB sampled aggregate RSS. Two disjoint pools each contain4physical SMT cores. Shared-host/provider timing and the sequential version order remain confounds; release memory default is32GiB.',
    'V27 runs the exact submitted async/time/portfolio implementation with common nonbinding emergency caps10000 primary/40000 secondary/1000 API/16M output tokens and720-second per-trial ceiling. No retries, model fallback, source retuning or dataset-specific version routing.',
    'Context65536 tokens and8192 reply reservation use the bundled Qwen reference counter, not verified native MiMo tokenization. Source/native/distribution runtime bytes are sealed; excluded mutable bytecode is not completely frozen.',
    'Assigned live, valid replies, actual trained LLM hypotheses, measured feedback, ensemble proposals, executed OOF/fixed ensembles and final selected ancestry are separate outcomes. Ensemble use or positive final LLM weight is not forced.',
    'Inner OOF weight/meta scores and selected model ancestry are adaptive diagnostics, not independent gains or causal attribution. Only structurally valid trained publications receive outer diagnostic metrics; strict integrity/treatment eligibility remains separate.',
    'Per-task differences and dimensionless error gains versus frozen V26 are reported; no raw RMSE/F1 averaging, global SOTA or Boosters-point claim. No quality threshold changes the attempt schedule.',
]


def read(path): return json.loads(Path(path).read_text())
def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024**2),b''): digest.update(block)
    return digest.hexdigest()
def require(condition,message):
    if not condition: raise ValueError(message)
def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def legacy():
    path=ROOT/'scripts/run_v26_comparison.py'
    require(sha(path)==PRIOR_RUNNER_SHA,'Frozen V26 runner changed')
    return load_module('_v27_exact_v26_helpers',path)


def predecessor(protocol, *, full_runtime=False):
    protocol=Path(protocol).resolve()
    require(sha(protocol)==PRIOR_PLAN_SHA,'Predecessor protocol differs from exact frozen V26')
    old=legacy();plan,base=old.verify(protocol,full_runtime=full_runtime)
    require(plan['attempt_count']==16 and set(plan['cases'])==set(CASES)
        and plan['settings']==SETTINGS,'Predecessor design differs')
    return old,plan,base


def schedule():
    return [{'arm':'v27','case':name,'batch':index//2,'seed':SETTINGS['seed'],
             'cpus':list(range((index%2)*8,(index%2+1)*8))} for index,name in enumerate(CASES)]


def archive_record(path):
    path=Path(path).resolve();require(sha(path)==CANDIDATE_SHA,'Not the exact approved V27 ZIP')
    files=legacy().archive_files(path)
    require(all(name.endswith('.py') for name in files),'V27 must be the approved Python-only release')
    return {'path':str(path),'sha256':CANDIDATE_SHA,
            'source_files':{name:hashlib.sha256(data).hexdigest() for name,data in files.items()}}


def projected_plan(plan):
    result=copy.deepcopy(plan)
    result['archives']={'v26':plan['archives']['v27']}
    result['contracts']={'v26':plan['contracts']['v27']}
    old=legacy();result['arm_context']={'v26':old.ARM_CONTEXT['v26']}
    return result


def environment(plan,directory,arm,*,provider_env=None,constructor=False):
    require(arm=='v27','Unknown V27 arm')
    old=legacy()
    projected={'provider':plan['provider'],'arm_context':{'v26':old.ARM_CONTEXT['v26']}}
    return old.environment(projected,directory,'v26',provider_env=provider_env,constructor=constructor)


def constructor_contracts(path, archive, cases):
    contracts=read(path)
    require(set(contracts)=={'v27'} and set(contracts['v27'])==set(CASES),'Exactly four V27 constructors required')
    worker=ROOT/'scripts/prepare_v26_constructor.py'
    for name in CASES:
        item=contracts['v27'][name];report=read(item['path'])
        require(sha(item['path'])==item['sha256'],'Constructor report changed')
        require(report['case']==name and report['arm']=='v27'
            and report['archive_sha256']==archive['sha256']
            and report['source_files']==archive['source_files']
            and report['input_sha256']==cases[name]['input_sha256'],'Constructor identity differs')
        require(report['worker_sha256']==sha(worker) and report['models_fitted']==report['provider_calls']==0
            and report['outer_labels_read'] is False and report['credential_free'] is True
            and report['network_blocked'] is True,'Constructor scope differs')
        common=report['common_split'];split=read(common['path'])
        require(sha(common['path'])==common['sha256'],'Constructor partition changed')
        require(split['seed']==SETTINGS['seed'] and split['source_train_sha256']==cases[name]['input_sha256']['data/train.csv'],
                'Constructor seed/data differs')
        indices=[split[k] for k in ('train_indices','valid_indices','confirmation_indices','excluded_indices')]
        flattened=sum(indices,[])
        require(indices[0] and indices[1] and all(type(i) is int and i>=0 for i in flattened)
            and sorted(flattened)==list(range(report['canonical_metadata']['train_rows'])),'Invalid constructor partition')
        digest=hashlib.sha256(b''.join(struct.pack('<'+str(len(row))+'q',*row) for row in indices[:3])).hexdigest()
        require(digest==common['engine_split_hash'],'Constructor split hash differs')
        expected={'seconds':3600,'threads':8,'memory_mb':24576,'seed':20261028,'policy':'portfolio',
            'refit':True,'llm':True,'llm_features':True,'max_trials':10000,'max_secondary_fits':40000,
            'llm_execution':'async','budget_mode':'time'}
        require(all(report['effective_config'].get(k)==v for k,v in expected.items()),'Constructor effective config differs')
        require(report['planner_limits']['max_calls']==1000 and report['planner_limits']['max_output_tokens']==16000000,
                'Constructor LLM emergency caps differ')
        require(all(report['canonical_metadata'][k]==cases[name]['metadata'][k] for k in
            ('task_type','metric','target','id_columns','train_rows','test_rows','output_columns')),'Constructor canonical task differs')
    return contracts


def prepare(args):
    old,prior,base=predecessor(args.prior)
    archive=archive_record(args.candidate)
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    base.write_new(output/'started.json',{'predecessor_plan_sha256':PRIOR_PLAN_SHA,'archive':archive,
        'settings':SETTINGS,'models_fitted':0,'provider_calls':0,'outer_labels_read':False})
    source=output/'source';source.mkdir()
    for name,data in old.archive_files(archive['path']).items():(source/name).write_bytes(data)
    contracts={'v27':{}}
    for name in CASES:
        request={'source':str(source),'source_files':archive['source_files'],'case':name,'arm':'v27',
            'case_directory':prior['cases'][name]['path'],'seed':SETTINGS['seed'],'archive_sha256':CANDIDATE_SHA,
            'input_sha256':prior['cases'][name]['input_sha256'],'probe':str(output/'probes'/name),
            'output':str(output/'contracts'/name)}
        request_path=output/(name+'.request.json');base.write_new(request_path,request)
        env=environment({'provider':prior['provider']},output/name,'v27',constructor=True)
        env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
        with request_path.with_suffix('.log').open('x') as stream:
            result=subprocess.run([sys.executable,str(ROOT/'scripts/prepare_v26_constructor.py'),
                '--request',str(request_path)],env=env,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=240)
        require(result.returncode==0,'Constructor failed; retain immutable log '+str(request_path))
        path=Path(request['output'])/'constructor.json';contracts['v27'][name]={'path':str(path),'sha256':sha(path)}
    base.write_new(output/'contracts.json',contracts)
    constructor_contracts(output/'contracts.json',archive,prior['cases'])
    print(json.dumps({'contracts':str(output/'contracts.json'),'sha256':sha(output/'contracts.json'),'fits':0,'api':0}))
    return 0


def dependencies(prior):
    result=dict(prior['dependency_sha256'])
    for path in (Path(__file__),ROOT/'scripts/audit_v27_ensembles.py',ROOT/'scripts/audit_v27_failure_feedback.py',
                 ROOT/'tests/test_v27_comparison.py',ROOT/'tests/test_audit_v27_ensembles.py',
                 ROOT/'tests/test_audit_v27_failure_feedback.py'):
        require(path.is_file(),'Missing new sealed dependency '+str(path))
        result[str(path.resolve())]=sha(path)
    return result


def freeze(args):
    old,prior,base=predecessor(args.prior,full_runtime=True)
    require(not args.output.exists(),'New immutable protocol directory required')
    require(not (Path(args.prior).parent/'evaluation_started.json').exists(),
            'Predecessor outer evaluation already started; this preregistration must precede outcomes')
    archive=archive_record(args.candidate)
    contracts=constructor_contracts(args.contracts,archive,prior['cases'])
    provider=old.public_provider_identity(old.credential_environment(args.credentials_env_file))
    require(provider==prior['provider'],'Provider differs from frozen V26 route')
    require(Path(read(prior['runtime_seal']['path'])['base_venv']).resolve()==Path(sys.prefix).resolve(),'Wrong interpreter')
    host=old.host_resources()
    namespace=namespace_identity()
    assert_process_namespace({'host_namespace':namespace})
    plan={'schema_version':1,'purpose':PURPOSE,'adapter':PURPOSE_ADAPTER,'settings':SETTINGS,
        'archives':{'v27':archive},'cases':copy.deepcopy(prior['cases']),'provider':provider,
        'arm_mode':{'v27':copy.deepcopy(old.ARM_MODE['v26'])},'arm_context':{'v27':copy.deepcopy(old.ARM_CONTEXT['v26'])},
        'requested_caps':copy.deepcopy(old.REQUESTED_CAPS),'schedule':schedule(),'attempt_count':4,'concurrency':2,
        'cpu_pools':copy.deepcopy(prior['cpu_pools']),'contracts':contracts,
        'contracts_path':str(args.contracts.resolve()),'contracts_sha256':sha(args.contracts),
        'predecessor':{'protocol':str(args.prior.resolve()),'plan_sha256':PRIOR_PLAN_SHA,
            'runner':str(ROOT/'scripts/run_v26_comparison.py'),'runner_sha256':PRIOR_RUNNER_SHA,'attempt_count':16},
        'runtime_seal':copy.deepcopy(prior['runtime_seal']),'python_binary_sha256':sha(sys.executable),
        'dependency_sha256':dependencies(prior),'host_at_freeze':host,'host_namespace':namespace,'created_utc':base.legacy.utc(),
        'freeze_precedes_predecessor_evaluation':True,'outer_read_barrier':{'predecessor':16,'current':4},
        'no_retry':True,'model_fallback':False,'credentials_saved':False,'selected_llm_weight_required':False,
        'ensemble_use_required':False,'control_fits_requested':0,'limitations':LIMITATIONS}
    args.output.mkdir(parents=True);base.write_new(args.output/'comparison_plan.json',plan)
    verify(args.output/'comparison_plan.json')
    print(json.dumps({'protocol':str(args.output/'comparison_plan.json'),'sha256':sha(args.output/'comparison_plan.json'),'fits_started':False}))
    return 0


def verify(path,*,require_candidate=True,full_runtime=False):
    plan=read(path);old,prior,base=predecessor(plan['predecessor']['protocol'],full_runtime=full_runtime)
    expected={'schema_version':1,'purpose':PURPOSE,'adapter':PURPOSE_ADAPTER,'settings':SETTINGS,
        'schedule':schedule(),'attempt_count':4,'concurrency':2,'outer_read_barrier':{'predecessor':16,'current':4},
        'freeze_precedes_predecessor_evaluation':True,'no_retry':True,'model_fallback':False,'credentials_saved':False,
        'selected_llm_weight_required':False,'ensemble_use_required':False,'control_fits_requested':0,'limitations':LIMITATIONS}
    require(all(plan.get(k)==v for k,v in expected.items()),'Frozen V27 design differs')
    require(plan['predecessor']=={'protocol':str(Path(plan['predecessor']['protocol']).resolve()),'plan_sha256':PRIOR_PLAN_SHA,
        'runner':str(ROOT/'scripts/run_v26_comparison.py'),'runner_sha256':PRIOR_RUNNER_SHA,'attempt_count':16},'Predecessor binding differs')
    require(plan['dependency_sha256']==dependencies(prior),'Frozen dependency changed')
    require(plan['cases']==prior['cases'] and plan['provider']==prior['provider']
        and plan['runtime_seal']==prior['runtime_seal'] and plan['cpu_pools']==prior['cpu_pools'],'Shared source/data/runtime settings changed')
    require(plan['arm_context']=={'v27':old.ARM_CONTEXT['v26']} and plan['arm_mode']=={'v27':old.ARM_MODE['v26']}
        and plan['requested_caps']==old.REQUESTED_CAPS,'Execution policy changed')
    require(plan['archives']=={'v27':archive_record(plan['archives']['v27']['path'])},'Archive inventory changed')
    require(sha(plan['contracts_path'])==plan['contracts_sha256'] and
        constructor_contracts(plan['contracts_path'],plan['archives']['v27'],plan['cases'])==plan['contracts'],'Constructor seal changed')
    require(sha(sys.executable)==plan['python_binary_sha256'],'Interpreter changed')
    return plan,base


def namespace_identity():
    return {'pid_namespace':os.readlink('/proc/self/ns/pid'),
            'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            'pid1_comm':Path('/proc/1/comm').read_text().strip()}


def assert_process_namespace(plan):
    current=namespace_identity()
    require(not any(token in current['pid1_comm'].lower() for token in ('codex','sandbox','bwrap')),
            'Freeze and execution require host PID visibility, not a Codex sandbox PID1')
    require(current==plan.get('host_namespace'),
            'Host PID namespace or boot identity differs from frozen host; no automatic restart')
    require(int(Path('/proc/self/stat').read_text().split()[0])==os.getpid(),
            'Proc mount and process namespace disagree')


def predecessor_ready(plan,*,verify_artifacts=True):
    """Metadata/process-only readiness; successful and failed receipts both count."""
    assert_process_namespace(plan)
    protocol=Path(plan['predecessor']['protocol']);require(sha(protocol)==PRIOR_PLAN_SHA,'Predecessor plan changed')
    old=legacy();prior=read(protocol);root=protocol.parent
    supervisors=[read(p) for p in root.glob('detached_launch_*.json')]
    require(bool(supervisors),'Predecessor has no registered supervisor')
    jobs=[read(p) for p in (root/'launch_records').glob('*.json') if '.intent.' not in p.name]
    require(all(row.get('plan_sha256')==PRIOR_PLAN_SHA for row in supervisors+jobs),'Predecessor process record changed')
    require(all(row.get('job') in prior['schedule'] for row in jobs),'Predecessor job outside frozen schedule')
    if any(old.active_process(row) for row in supervisors+jobs): return False
    marker=root/'all_phase_completed.json'
    require(marker.is_file(),'Predecessor exited incomplete; no automatic retry or bypass')
    done=read(marker)
    require(done.get('all_phase_attempts_completed') is True and done.get('attempt_count')==16,'Predecessor completion marker incomplete')
    for job in prior['schedule']:
        receipt=read(root/'runs'/job['arm']/job['case']/'harness_receipt.json')
        require(receipt.get('completed') is True and receipt.get('plan_sha256')==PRIOR_PLAN_SHA
            and receipt.get('job')==job,'Predecessor terminal receipt mismatch')
    if verify_artifacts:
        _,verified,base=predecessor(protocol)
        old.completed(protocol,verified,base)
    return True


def audit_module(): return load_module('_v27_ensemble_audit',ROOT/'scripts/audit_v27_ensembles.py')


def agent_evidence(directory,job,plan,base):
    old=legacy()
    audit=old.agent_evidence(directory,{**job,'arm':'v26'},projected_plan(plan),base)
    work=base.safe_work(audit['report'],directory/'task')
    additional=audit_module().audit_run(work)
    audit=audit_module().supplement_frozen_audit(audit,additional)
    audit['ensemble_audit']=additional
    audit['checks']['ensemble_evidence_integrity']=additional['integrity']['passed'] is True
    trials=base.optional_json(work/'trials.json',[]);events=base.legacy.jsonl(work/'llm_events.jsonl')
    treatment=old.treatment_audit(trials,events,audit['llm_audit'])
    audit['llm_treatment_audit']=treatment
    audit['activity'].update(actual_llm_treatment=treatment,trained_llm_treatment_received=treatment['passed'],
        ensemble_audit=additional,arm_mode=plan['arm_mode']['v27'])
    return audit


def completed(protocol,plan,base):
    outcomes=base.completed(protocol,plan)
    for saved in outcomes.values():
        require(saved['receipt']['archive']==plan['archives']['v27'],'Completed attempt archive differs')
    return outcomes


def executor():
    """Adapt globals of one private module; old helper bytes stay untouched."""
    module=legacy()
    module.__file__=str(Path(__file__).resolve())
    module.ARMS=ARMS
    module.verify=verify
    module.selected_archive=lambda plan,arm: plan['archives'][arm]
    module.environment=environment
    module.agent_evidence=agent_evidence
    module.completed=completed
    module.evaluate=evaluate
    return module


def run(args):
    plan,_=verify(args.protocol)
    assert_process_namespace(plan)
    require(predecessor_ready(plan),'Predecessor still active; V27 model start forbidden')
    return executor().run(args)


def suite(args):
    plan,_=verify(args.protocol)
    assert_process_namespace(plan)
    require(predecessor_ready(plan),'Predecessor still active; V27 suite start forbidden')
    return executor().suite(args)


def queue(args):
    import fcntl
    root=args.protocol.resolve().parent
    with (root/'.queue.lock').open('a') as lease:
        fcntl.flock(lease.fileno(),fcntl.LOCK_EX)
        plan,base=verify(args.protocol)
        assert_process_namespace(plan)
        old=legacy();record=read(root/'queued_launch.json')
        require(record.get('process')==old.process_identity(os.getpid()) and
            record.get('plan_sha256')==sha(args.protocol) and record.get('runner_sha256')==sha(__file__),
            'Only the registered unchanged queue worker may execute')
        require(not any((root/name).exists() for name in ('queue_attempt_started.json','queue_failed.json','queue_completed.json')),
                'Queue already attempted; no automatic retries')
        env={}
        try:
            base.write_new(root/'queue_wait_started.json',{'plan_sha256':sha(args.protocol),
                'process':old.process_identity(os.getpid()),'predecessor_plan_sha256':PRIOR_PLAN_SHA,
                'predecessor_terminal_receipts_required':16,'created_utc':base.legacy.utc(),
                'model_fits_started':0,'outer_labels_read':False})
            while not predecessor_ready(plan,verify_artifacts=False):time.sleep(30)
            require(predecessor_ready(plan),'Predecessor receipt barrier not satisfied')
            verify(args.protocol,full_runtime=True)
            old.resource_preflight()
            env=old.credential_environment(args.credentials_env_file)
            require(old.public_provider_identity(env)==plan['provider'],'Provider differs before model launch')
            base.write_new(root/'queue_attempt_started.json',{'plan_sha256':sha(args.protocol),
                'process':old.process_identity(os.getpid()),'created_utc':base.legacy.utc(),
                'prior16_terminal':True,'outer_labels_read':False,'automatic_retry':False})
            command=[sys.executable,str(Path(__file__).resolve()),'suite','--protocol',str(args.protocol.resolve()),'--phase','all']
            # This queue owns the sole supervisor attempt. Credentials live only
            # in memory/environment, never in the command or saved metadata.
            process=subprocess.Popen(command,cwd=ROOT,env=env,start_new_session=True,stdin=subprocess.DEVNULL)
            base.write_new(root/'detached_launch_000.json',{'process':old.process_identity(process.pid),
                'plan_sha256':sha(args.protocol),'phase':'all','started_utc':base.legacy.utc(),
                'resume':False,'credentials_saved':False})
            code=process.wait()
            require((root/'all_phase_completed.json').is_file() and (root/'comparison.json').is_file(),
                    'Suite exited without terminal comparison; no retry')
            base.write_new(root/'queue_completed.json',{'plan_sha256':sha(args.protocol),
                'suite_returncode':code,'comparison_sha256':sha(root/'comparison.json'),
                'completed_utc':base.legacy.utc(),'automatic_retry':False})
            return code
        except Exception as exc:
            cause=base.safe_error(exc)
            if env.get('OPENAI_API_KEY'):
                cause=base.legacy.redactor([env['OPENAI_API_KEY']])(cause)
            base.write_new(root/'queue_failed.json',{'plan_sha256':sha(args.protocol),'error_type':type(exc).__name__,
                'reason':'Queue prerequisite, suite or evaluation failed; inspect immutable metadata','cause':cause,
                'automatic_retry':False,'requires_manual_inspection':True})
            raise RuntimeError('V27 queue failed; no retry; inspect retained metadata') from None


def launch(args):
    import fcntl
    plan,base=verify(args.protocol)
    old=legacy();env=old.credential_environment(args.credentials_env_file)
    require(old.public_provider_identity(env)==plan['provider'],'Credential envmap differs; no process or attempt created')
    assert_process_namespace(plan)
    root=args.protocol.resolve().parent
    with (root/'.queue_start.lock').open('a') as lease:
        fcntl.flock(lease.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not any((root/name).exists() for name in ('queued_launch.json','queue_launch_intent.json',
            'all_phase_started.json','evaluation_started.json')),'Already launched or unresolved launch intent; no retry')
        with (root/'.queue.lock').open('a') as worker_lease:
            fcntl.flock(worker_lease.fileno(),fcntl.LOCK_EX)
            base.write_new(root/'queue_launch_intent.json',{'plan_sha256':sha(args.protocol),
                'runner_sha256':sha(__file__),'created_utc':base.legacy.utc(),'automatic_retry':False})
            command=[sys.executable,str(Path(__file__).resolve()),'queue','--protocol',str(args.protocol.resolve()),
                     '--credentials-env-file',str(args.credentials_env_file.resolve())]
            with (root/'queue.log').open('xb') as log:
                process=subprocess.Popen(command,cwd=ROOT,start_new_session=True,stdin=subprocess.DEVNULL,
                    stdout=log,stderr=subprocess.STDOUT)
            base.write_new(root/'queued_launch.json',{'plan_sha256':sha(args.protocol),'runner_sha256':sha(__file__),
                'process':old.process_identity(process.pid),'predecessor_plan_sha256':PRIOR_PLAN_SHA,
                'created_utc':base.legacy.utc(),'credentials_saved':False,'outer_labels_read':False,'automatic_retry':False})
    print(json.dumps({'queued':True,'pid':process.pid,'attempts':4,'waits_for_predecessor':16,'automatic_evaluation_after_total':20}))
    return 0


def require_combined_barrier(protocol,plan,base):
    require(predecessor_ready(plan),'Predecessor sixteen-attempt barrier incomplete')
    outcomes=completed(protocol,plan,base)
    require(len(outcomes)==4,'All four V27 terminal receipts required')
    return outcomes


def load_control_comparison(plan):
    prior=Path(plan['predecessor']['protocol']);path=prior.parent/'comparison.json'
    if not path.is_file():
        return None,{'available':False,'integrity_passed':True,'path':str(path),
            'reason':'predecessor_comparison_absent_no_control_rescoring'}
    result=read(path)
    require(result.get('plan_sha256')==PRIOR_PLAN_SHA and result.get('attempt_count')==16
        and result.get('all_sixteen_attempts_completed_before_labels') is True,'Predecessor comparison identity differs')
    require({row['case'] for row in result['cases']}==set(CASES),'Predecessor comparison task mismatch')
    old,prior_plan,base=predecessor(prior);saved=old.completed(prior,prior_plan,base)
    marker=read(prior.parent/'evaluation_started.json')
    require(marker['plan_sha256']==PRIOR_PLAN_SHA and marker['receipt_sha256']=={
        key:value['receipt_sha256'] for key,value in saved.items()},'Predecessor evaluation receipt binding differs')
    for row in result['cases']:
        for arm,value in row['arms'].items():
            reference=saved[arm+'/'+row['case']]
            require(value['receipt_sha256']==reference['receipt_sha256'] and
                value['prediction_sha256']==reference['receipt']['prediction_sha256'],'Control comparison receipt/prediction binding differs')
    return result,{'available':True,'integrity_passed':True,'path':str(path),'sha256':sha(path),
        'evaluation_marker_sha256':sha(prior.parent/'evaluation_started.json')}


def comparison_gain(current,control,metric):
    raw_current={'passed':metric in current.get('outer_metrics',{}),'outer_metrics':current.get('outer_metrics',{})}
    raw_control={'passed':metric in control.get('outer_metrics',{}),'outer_metrics':control.get('outer_metrics',{})}
    gain=legacy().normalized_gain(raw_current,raw_control,metric)
    gain['qualified_live_pair']=current.get('metrics_status')=='qualified_live_llm' and control.get('metrics_status')=='qualified_live_llm'
    gain['scope']='whole-release diagnostic; no causal attribution to ensembles'
    return gain


def evaluate(args):
    plan,base=verify(args.protocol,full_runtime=True)
    outcomes=require_combined_barrier(args.protocol,plan,base)
    root=args.protocol.resolve().parent
    base.write_new(root/'evaluation_started.json',{'plan_sha256':sha(args.protocol),'created_utc':base.legacy.utc(),
        'predecessor_plan_sha256':PRIOR_PLAN_SHA,'all_twenty_attempts_terminal_before_new_outer_read':True,
        'receipt_sha256':{key:value['receipt_sha256'] for key,value in outcomes.items()}})
    try:
        control,control_binding=load_control_comparison(plan)
    except Exception as exc:
        control=None
        control_binding={'available':False,'integrity_passed':False,
            'reason':'predecessor_comparison_integrity_failure','cause':base.safe_error(exc)}
    # No outer arrays, predictions or predecessor quality are opened before the
    # combined barrier and exclusive evaluation marker above.
    import numpy as np
    import pandas as pd
    rows=[];old=legacy();controls={r['case']:r for r in control['cases']} if control else {}
    for name in CASES:
        case=plan['cases'][name];meta=case['metadata'];saved=outcomes['v27/'+name]
        receipt,evidence=saved['receipt'],saved['evidence']
        result={'passed_pre_outer':receipt['passed'],'outer_metrics':{},'error':None,'failure':receipt['error'],
            'failed_checks':[k for k,v in receipt['checks'].items() if not v],'activity':evidence.get('activity'),
            'ensemble_audit':evidence.get('ensemble_audit'),'trial_failures':evidence.get('trial_failures'),
            'resource_usage':receipt['resource_usage'],'receipt_sha256':saved['receipt_sha256'],
            'prediction_sha256':receipt['prediction_sha256'],'split':evidence.get('split')}
        allowed=old.diagnostic_scoring_allowed(receipt,evidence)
        result['diagnostic_scoring_allowed']=allowed
        if allowed:
            try:
                with np.load(case['evaluator_path'],allow_pickle=False) as labels:
                    truth,ids=labels['y_true'],labels['row_ids'].astype(str)
                train=pd.read_csv(Path(case['path'])/'data/train.csv')
                pred,test,_,columns=base.scoring.prediction_frame(receipt['prediction_path'],case)
                require(np.array_equal(test[meta['id_columns'][0]].astype(str).to_numpy(),ids),'Evaluator rows differ')
                result['outer_metrics']=base.scoring.metric_values(meta,truth,pred[columns].to_numpy(),train,test)
                require(all(math.isfinite(value) for value in result['outer_metrics'].values()),'Nonfinite outer metric')
            except Exception as exc:result['error']=base.safe_error(exc)
        result['passed']=receipt['passed'] and result['error'] is None and meta['metric'] in result['outer_metrics']
        qualified=result['passed'] and (evidence.get('activity') or {}).get('actual_llm_treatment',{}).get('passed') is True
        result['metrics_status']=('qualified_live_llm' if qualified else 'diagnostic_unqualified') if result['outer_metrics'] else 'unavailable'
        prior=controls[name]['arms']['v26'] if name in controls else {
            'passed':False,'outer_metrics':{},'metrics_status':'unavailable','error':control_binding['reason']}
        rows.append({'case':name,'metric':meta['metric'],'arms':{'v27':result,'v26':prior},
            'control_result_reused':name in controls,'normalized_error_gain_vs_v26':comparison_gain(result,prior,meta['metric'])})
    gains=[row['normalized_error_gain_vs_v26'] for row in rows]
    qualified=all(g['qualified_live_pair'] and g['available'] for g in gains)
    output={'schema_version':1,'purpose':PURPOSE,'plan_sha256':sha(args.protocol),'archive_sha256':CANDIDATE_SHA,
        'attempt_count':4,'control_fits_added':0,'all_twenty_attempts_terminal_before_new_outer_read':True,
        'control_comparison':control_binding,'comparison_integrity_passed':control_binding['integrity_passed'],'cases':rows,'settings':SETTINGS,'limitations':LIMITATIONS,
        'passed_attempts':sum(row['arms']['v27']['passed'] for row in rows),
        'aggregate':{'all_pairs_qualified_live':qualified,'mean_normalized_error_gain_vs_v26':
            sum(g['gain'] for g in gains)/4 if all(g['available'] for g in gains) else None,
            'per_dataset_routing':False,'ensemble_causal_gain_claimed':False}}
    base.write_new(root/'comparison.json',output)
    print(json.dumps({'comparison':str(root/'comparison.json'),'passed_attempts':output['passed_attempts']}))
    return 0 if output['passed_attempts']==4 and output['comparison_integrity_passed'] else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    for command in ('prepare','freeze'):
        item=sub.add_parser(command);item.add_argument('--prior',type=Path,required=True)
        item.add_argument('--candidate',type=Path,required=True);item.add_argument('--output',type=Path,required=True)
        if command=='freeze':
            item.add_argument('--contracts',type=Path,required=True);item.add_argument('--credentials-env-file',type=Path,required=True)
    for command in ('verify','run','suite','launch','queue','evaluate'):
        item=sub.add_parser(command);item.add_argument('--protocol',type=Path,required=True)
        if command in ('launch','queue'):item.add_argument('--credentials-env-file',type=Path,required=True)
        if command=='run':
            item.add_argument('--arm',choices=ARMS,required=True);item.add_argument('--case',choices=CASES,required=True)
        if command=='suite':item.add_argument('--phase',choices=['all'],default='all');item.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if args.command=='verify':
        verify(args.protocol,full_runtime=True);print(json.dumps({'verified':True,'fits_started':False}));return 0
    return globals()[args.command](args)


if __name__=='__main__':raise SystemExit(main())
