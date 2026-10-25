#!/usr/bin/env python3
"""Freeze six ten-minute selection comparisons; one evaluation after all six.

Agent-only runs: current live/current offline/previous v21 live on two fixed
classification tasks. Freeze/preflight never deserialize outer labels or fit.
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
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
FROZEN=ROOT/'.local_setup/v21_threadfix_release'
AUDITS=ROOT/'.local_setup/v21_audit_compat'
ORIGINAL_PLAN=ROOT/'experiments/v21_rev1_quick_20261022/comparison_plan.json'
CASES=('original_classification_shift','waveform_v1')
ARMS=('current_llm','current_offline','previous_v21_llm')
PREVIOUS_SHA='b7928c6cb0f0a932176ef73a97a6fa685876be9fe2824df7f2102d9ec25f5a10'
MODEL='minimax-m3.1-flash-free'
SETTINGS={'seconds':600,'trials':72,'threads':8,'memory_mb':32768,'seed':20261028,
    'llm_max_calls':8,'llm_max_tokens':48000,'llm_context_chars':18000,'secondary_fits':8,'policy':'portfolio'}
PURPOSE='v22_llm_selection_current_live_offline_previous_v21_live'
LIMITATIONS=[
    'Six fixed attempts, one seed and one outer split per case. Original classification is a previously exposed diagnostic; Waveform was prepared but not fitted/scored before this registration.',
    'Ten minutes is a common ceiling including startup, imports, LLM, search, refits and prediction, not the 177-minute experiment. Both source releases use explicit portfolio policy matching their declared default policy.',
    'Two concurrent jobs use disjoint eight-CPU pools. Each has a 32768 MiB aggregate process-tree RSS ceiling; 65536 MiB is NOT reserved or physically guaranteed. The shared host has about 60824 MiB total RAM and about 55418 MiB available at design time. Memory pressure/competition can affect timing; this is not a strict dedicated-resource benchmark.',
    'The existing V21 runtime source/native/distribution inventory is reused; V22 source ZIP is separately sealed. Excluded bytecode is not fully sealed. Sampled aggregate RSS may miss short peaks and conservatively counts shared pages.',
    'Both releases receive identical public inputs and must reproduce the sealed V21 canonical train/validation/confirmation positions. The old loader contract supplies a train-side reference, not an external target.',
    'Assigned-live, successful responses, actually trained novel LLM recipes, generated-code execution, selected ancestry and selected exact code are separate reported outcomes. A zero selected weight is legitimate, not an infrastructure failure.',
    'Only the frozen MiniMax free route is allowed; no model/paid fallback or failed-attempt retry. Provider failures and unknown token usage remain visible.',
    'Inner selection/confirmation diagnostics and recipe/code ancestry do not prove causal contribution. Whole-mode comparisons include adaptive search order and API time. No quality win or selected LLM weight is required for a technical pass.',
    'All six final receipts, including failures, precede one external evaluation. No outer-driven retuning, seed replacement or rerun is provided. No Boosters, SOTA or statistical-significance claim.',
]


def read(path):return json.loads(Path(path).read_text())
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024**2),b''):h.update(block)
    return h.hexdigest()
def require(value,message):
    if not value:raise ValueError(message)
def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def helpers():
    original=read(ORIGINAL_PLAN)
    for relative,digest in original['dependency_sha256'].items():
        require(sha(FROZEN/relative)==digest,'Measured V21 executor dependency changed: '+relative)
    base=load_module('_v22_v21_executor',FROZEN/'scripts/run_v21_agent_comparison.py')
    sys.path.insert(0,str(AUDITS))
    corrected=load_module('_v22_corrected_evidence',AUDITS/'v20_adapter.py')
    # Uses predeclared fixes to verified bounded failure feedback and optional
    # research-memory fields. Successful/citation checks remain strict.
    base.evidence=corrected
    return base


def dependencies(base):
    paths=[Path(__file__).resolve(),ROOT/'tests/test_v22_llm_selection.py',ORIGINAL_PLAN]
    paths += [FROZEN/name for name in base.DEPENDENCIES]
    paths += [AUDITS/name for name in ('legacy_adapter.py','research_adapter.py','v20_adapter.py')]
    return {str(path.resolve()):sha(path) for path in paths}


def schedule():
    # Each case keeps the same CPU pool across all three modes.
    return [{'arm':arm,'case':case,'batch':batch,'seed':SETTINGS['seed'],
        'cpus':list(range(index*8,(index+1)*8))}
        for batch,arm in enumerate(ARMS) for index,case in enumerate(CASES)]


def host_resources():
    values={key:int(value.split()[0]) for key,value in (line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())}
    return {'total_mib':values['MemTotal']/1024,'available_mib':values['MemAvailable']/1024,
        'affinity_cpus':sorted(os.sched_getaffinity(0)),
        'cgroup_memory_max':Path('/sys/fs/cgroup/memory.max').read_text().strip(),
        'cgroup_cpu_max':Path('/sys/fs/cgroup/cpu.max').read_text().strip(),
        'parallel_memory_ceiling_mib':65536,'physical_reservation_claimed':False}


def resource_preflight():
    host=host_resources()
    require(set(range(16))<=set(host['affinity_cpus']),'Both disjoint eight-CPU pools are required')
    require(host['available_mib']>=SETTINGS['memory_mb'],'Less than one full per-run memory ceiling is currently available; do not launch the pair')
    # Deliberate declared overcommit: never claim two guaranteed 32-GiB hosts.
    return host


def reference_cases(base,manifest):
    old=read(ORIGINAL_PLAN)['archives']['current']
    prior=base.exposure_snapshot(manifest)
    all_cases=base.manifest_cases(manifest,old['sha256'],prior)
    cases={name:all_cases[name] for name in CASES}
    require(all(c['metadata']['task_type']=='classification' and c['metadata']['metric']=='macro_f1' for c in cases.values()),'Only the two preregistered classifications are supported')
    require(cases['waveform_v1'].get('prior_pilot_exposure') is not True,'Waveform reference was already in the pilot exposure marker')
    return cases


def preflight(args):
    base=helpers();cases=reference_cases(base,args.manifest)
    sizes={}
    for name,case in cases.items():
        contract=read(case['input_contract']['path']);signature=contract['matrix_signature'];split=read(case['common_split']['path'])
        sizes[name]={'bundle_bytes':Path(contract['matrix_bundle']['path']).stat().st_size,
            'training_rows':signature['X']['rows'],'predictors':len(signature['X']['columns']),
            'test_rows':signature['X_test']['rows'],'partition_rows':{k:len(split[k]) for k in ('train_indices','valid_indices','confirmation_indices')}}
    result={'host':resource_preflight(),'cases':sizes,'fits':0,'provider_calls':0,'outer_arrays_read':False}
    print(json.dumps(result,indent=2));return 0


def default_policy(archive,base):
    files=base.legacy.release_files(archive)
    text=files['frankenml_config.py'].decode()
    require('policy: str = "portfolio"' in text and 'os.environ.get("FRANKEN_POLICY", "portfolio")' in text,
        'Release default policy is not the predeclared portfolio policy')
    return 'portfolio'


def freeze(args):
    base=helpers();output=args.output.resolve()
    require(not output.exists(),'Output already exists; use an unused directory')
    current=args.archive.resolve();previous=args.previous_archive.resolve()
    require(sha(current)==args.archive_sha256,'Current archive differs from explicitly supplied reviewed SHA')
    require(sha(previous)==PREVIOUS_SHA,'Previous control must be exact measured V21rev1')
    defaults={key:default_policy(path,base) for key,path in [('current',current),('previous_v21',previous)]}
    cases=reference_cases(base,args.manifest);old=read(ORIGINAL_PLAN)
    provider=base.legacy.provider_identity(require_key=False)
    require(provider.get('model')==MODEL and provider.get('provider_headers')=='opencode_go','Only the fixed MiniMax free route is allowed')
    base.verify_runtime(args.runtime_seal)
    base.runtime_identity(args.runtime_seal,{'path':str(previous),'sha256':PREVIOUS_SHA},args.deps_path)
    plan={'schema_version':1,'purpose':PURPOSE,'created_utc':base.legacy.utc(),'settings':SETTINGS,
        'schedule':schedule(),'attempt_count':6,'concurrency':2,'cases':cases,
        'archives':{'current':{'path':str(current),'sha256':sha(current)},'previous_v21':{'path':str(previous),'sha256':PREVIOUS_SHA}},
        'archive_default_policies':defaults,'provider':provider,'deps_path':str(args.deps_path.resolve()),
        'runtime_seal':{'path':str(args.runtime_seal.resolve()),'sha256':sha(args.runtime_seal)},
        'runtime_seal_archive_scope':'Previously sealed V21 source/native/distributions; V22 source archive is additionally hashed above.',
        'manifest':str(args.manifest.resolve()),'manifest_sha256':sha(args.manifest),
        'reference_input_archive_sha256':PREVIOUS_SHA,'python_binary_sha256':sha(sys.executable),
        'python_executable':str(Path(sys.executable).absolute()),'dependency_sha256':dependencies(base),
        'host_at_freeze':resource_preflight(),'quality_gain_required':False,'selected_llm_weight_required':False,
        'no_retry':True,'model_fallback':False,'credentials_saved':False,'limitations':LIMITATIONS}
    output.mkdir(parents=True);base.write_new(output/'comparison_plan.json',plan)
    print(json.dumps({'protocol':str(output/'comparison_plan.json'),'sha256':sha(output/'comparison_plan.json'),'attempts':6,'fits_started':False}))
    return 0


def verify(path,full_runtime=True):
    plan=read(path);base=helpers()
    expected={'schema_version':1,'purpose':PURPOSE,'settings':SETTINGS,'schedule':schedule(),'attempt_count':6,'concurrency':2,
        'reference_input_archive_sha256':PREVIOUS_SHA,'quality_gain_required':False,'selected_llm_weight_required':False,
        'no_retry':True,'model_fallback':False,'credentials_saved':False,'limitations':LIMITATIONS}
    require(all(plan.get(k)==v for k,v in expected.items()),'Frozen design/settings changed')
    require(plan.get('dependency_sha256')==dependencies(base),'Frozen executor/auditor source changed')
    require(sha(plan['manifest'])==plan['manifest_sha256'] and sha(sys.executable)==plan['python_binary_sha256'],'Manifest or Python changed')
    require(reference_cases(base,Path(plan['manifest']))==plan['cases'],'Reference input/split hashes changed')
    require(set(plan['archives'])=={'current','previous_v21'},'Archive set changed')
    for label,archive in plan['archives'].items():
        require(sha(archive['path'])==archive['sha256'],'Archive changed: '+label)
        require(default_policy(archive['path'],base)==plan['archive_default_policies'][label],'Default policy changed')
    require(plan['archives']['previous_v21']['sha256']==PREVIOUS_SHA,'Previous archive changed')
    require(plan['provider'].get('model')==MODEL and plan['provider'].get('provider_headers')=='opencode_go','Provider route changed')
    require(sha(plan['runtime_seal']['path'])==plan['runtime_seal']['sha256'],'Runtime seal changed')
    if full_runtime:base.verify_runtime(plan['runtime_seal']['path'])
    base.runtime_identity(plan['runtime_seal']['path'],plan['archives']['previous_v21'],plan['deps_path'])
    return plan,base


def shadow(plan,job):
    live=job['arm']!='current_offline'
    projected=copy.deepcopy(plan)
    projected['archives']['current']=plan['archives']['previous_v21' if job['arm']=='previous_v21_llm' else 'current']
    return projected,{**job,'arm':'optuna_llm' if live else 'optuna_offline'}


def environment(plan,job,directory,base):
    projected,proxy=shadow(plan,job)
    env=base.clean_environment(proxy,projected,directory)
    env['FRANKEN_POLICY']=SETTINGS['policy']
    return env


def agent_evidence(plan,job,directory,base):
    projected,proxy=shadow(plan,job)
    audit=base.agent_evidence(directory,proxy,projected)
    # The reusable executor's Optuna-only requirement is explicitly replaced
    # by this protocol's portfolio policy, not silently treated as a pass.
    audit['checks'].pop('optuna_enabled',None)
    audit['checks']['requested_portfolio_policy']=audit['report'].get('policy')==SETTINGS['policy']
    llm=audit['llm_audit'];activity=audit['activity']
    trained=llm.get('trained_llm_trials',0);novel=llm.get('novel_relative_to_observed_builtin_trials',0)
    activity.update(trained_llm_trials=trained,trained_novel_llm_trials=novel,
        generated_feature_trained_trials=llm.get('generated_feature_trained_trials'),
        changed_generated_feature_trained_trials=llm.get('changed_generated_feature_trained_trials'),
        trained_llm_treatment_received=llm.get('provider_success_observed') is True and trained>0 and novel>0,
        selected_llm_provenance_scope='Final member lineage and exact code SHA; direct origin alone excludes builtin descendants; not causal attribution')
    return audit


def run_attempt(args,plan,base):
    jobs=[j for j in plan['schedule'] if (j['arm'],j['case'])==(args.arm,args.case)]
    require(len(jobs)==1,'Attempt outside frozen schedule');job=jobs[0]
    if job['arm']!='current_offline':
        require(base.legacy.provider_identity(require_key=True)==plan['provider'],'Live provider differs from frozen MiniMax')
    directory=args.protocol.resolve().parent/'runs'/base.job_id(job);directory.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();deadline=started+SETTINGS['seconds']
    base.write_new(directory/'attempt_started.json',{'job':job,'plan_sha256':sha(args.protocol),'started_utc':base.legacy.utc(),
        'attempt':1,'retry':False,'wall_limit_seconds':SETTINGS['seconds'],'host_snapshot':host_resources()})
    target=directory/'task';prediction=target/'submission.csv';resource={};outcome={};error=None;checks={}
    try:
        target.mkdir();case=plan['cases'][job['case']]
        for name in base.legacy.INPUTS:
            dest=target/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(Path(case['path'])/name,dest)
        archive=plan['archives']['previous_v21' if job['arm']=='previous_v21_llm' else 'current']
        for name,content in base.legacy.release_files(archive['path']).items():(target/name).write_bytes(content)
        env=environment(plan,job,directory,base)
        base.write_new(directory/'environment.json',{k:v for k,v in env.items() if k.startswith(('FRANKEN_','OMP_','OPENBLAS_','MKL_','NUMEXPR_','PYTHON'))})
        command=['taskset','-c',','.join(map(str,job['cpus'])),sys.executable,'solution.py','task.md']
        resource=base.supervise(command,target,env,directory/'launch.log',deadline,job['cpus'],SETTINGS['memory_mb'])
        base.write_new(directory/'resource_usage.json',{**resource,'execution_wall_seconds':time.monotonic()-started,'host_after':host_resources()})
        outcome=agent_evidence(plan,job,directory,base);checks.update(outcome['checks'])
        base.scoring.prediction_frame(prediction,case);checks['prediction_contract']=True
    except Exception as exc:error=base.safe_error(exc)
    checks.update(exit_zero=resource.get('returncode')==0,shared_deadline=resource.get('deadline_exceeded') is False,
        aggregate_rss=resource.get('memory_exceeded') is False,resources_enforced=resource.get('samples',0)>0 and resource.get('resource_violation') is None,
        cpu_affinity=resource.get('affinity_verified') is True,all_audits_completed=error is None)
    base.write_new(directory/'evidence.json',outcome)
    receipt={'schema_version':1,'completed':True,'completed_utc':base.legacy.utc(),'job':job,'plan_sha256':sha(args.protocol),
        'checks':checks,'passed':all(checks.values()),'failure_retained':not all(checks.values()),'error':error,'resource_usage':resource,
        'wall_seconds_including_audit':round(time.monotonic()-started,3),'prediction_path':str(prediction),
        'prediction_sha256':sha(prediction) if prediction.is_file() else None,'artifact_sha256':base.artifacts(directory),
        'outer_labels_opened':False,'retry_or_fallback':False}
    base.write_new(directory/'harness_receipt.json',receipt)
    print(json.dumps({'job':base.job_id(job),'passed':receipt['passed'],'error':error}))
    return 0 if receipt['passed'] else 1


def run(args):
    import fcntl
    plan,base=verify(args.protocol)
    require(args.case in CASES and args.arm in ARMS,'Attempt outside frozen schedule')
    # A direct run command cannot exceed the two jobs or overlap one case's
    # CPU pool with another arm; lock lifetime spans all child work and audit.
    lease=args.protocol.resolve().parent/f'.cpu_pool_{CASES.index(args.case)}.lock'
    with lease.open('a') as stream:
        fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        return run_attempt(args,plan,base)


def suite(args):
    plan,base=verify(args.protocol);root=args.protocol.resolve().parent
    base.write_new(root/'suite_started.json',{'plan_sha256':sha(args.protocol),'started_utc':base.legacy.utc(),'attempts':6})
    for batch in range(3):
        host=resource_preflight();base.write_new(root/f'batch_{batch}_resources.json',host)
        active=[]
        for job in [j for j in plan['schedule'] if j['batch']==batch]:
            command=[sys.executable,str(Path(__file__).resolve()),'run','--protocol',str(args.protocol.resolve()),'--arm',job['arm'],'--case',job['case']]
            active.append((job,subprocess.Popen(command,cwd=ROOT)))
        for job,process in active:
            code=process.wait();receipt=root/'runs'/base.job_id(job)/'harness_receipt.json'
            require(receipt.is_file() and read(receipt).get('completed') is True,f'Attempt {base.job_id(job)} exited {code} without final receipt; no retry')
    base.completed(args.protocol,plan)
    base.write_new(root/'suite_completed.json',{'all_six_attempts_completed':True,'attempt_count':6,'outer_labels_opened':False,'completed_utc':base.legacy.utc()})
    return 0


def compare(a,b,*,llm_required=False):
    if not a['passed'] or not b['passed']:return {'available':False,'outcome':'unavailable_failed_attempt','quality_gain':None}
    if llm_required and not (a.get('activity') or {}).get('trained_llm_treatment_received'):
        return {'available':False,'outcome':'unavailable_without_successful_novel_llm_training','quality_gain':None}
    gain=a['outer_metrics']['macro_f1']-b['outer_metrics']['macro_f1']
    return {'available':True,'quality_gain':gain,'outcome':'win' if gain>0 else 'loss' if gain<0 else 'tie'}


def evaluate(args):
    plan,base=verify(args.protocol);outcomes=base.completed(args.protocol,plan);root=args.protocol.resolve().parent
    base.write_new(root/'evaluation_started.json',{'plan_sha256':sha(args.protocol),'started_utc':base.legacy.utc(),
        'all_six_attempts_completed_before_labels':True,'receipt_sha256':{k:v['receipt_sha256'] for k,v in outcomes.items()}})
    import numpy as np
    import pandas as pd
    cases=[]
    for name in CASES:
        case=plan['cases'][name];meta=case['metadata'];row={'case':name,'metric':'macro_f1','diagnostic_original':name==CASES[0],'arms':{}}
        outer_error=None;truth=None;ids=None;train=None
        try:
            with np.load(case['evaluator_path'],allow_pickle=False) as labels:truth,ids=labels['y_true'],labels['row_ids'].astype(str)
            train=pd.read_csv(Path(case['path'])/'data/train.csv')
        except Exception as exc:outer_error=base.safe_error(exc)
        for arm in ARMS:
            saved=outcomes[arm+'/'+name];r,e=saved['receipt'],saved['evidence']
            result={'passed_pre_outer':r['passed'],'outer_metrics':{},'error':outer_error,'failure':r['error'],
                'failed_checks':[k for k,v in r['checks'].items() if not v],'activity':e.get('activity'),'split':e.get('split'),
                'resource_usage':r['resource_usage'],'receipt_sha256':saved['receipt_sha256'],'prediction_sha256':r['prediction_sha256']}
            if r['passed'] and outer_error is None:
                try:
                    pred,test,_,columns=base.scoring.prediction_frame(r['prediction_path'],case)
                    require(np.array_equal(test[meta['id_columns'][0]].astype(str).to_numpy(),ids),'Evaluator ID ordering differs')
                    result['outer_metrics']=base.scoring.metric_values(meta,truth,pred[columns].to_numpy(),train,test)
                    require(all(math.isfinite(v) for v in result['outer_metrics'].values()),'Nonfinite metric')
                except Exception as exc:result['error']=base.safe_error(exc)
            result['passed']=r['passed'] and result['error'] is None and 'macro_f1' in result['outer_metrics']
            row['arms'][arm]=result
        live,off,old=(row['arms'][k] for k in ARMS)
        row['assigned_live_vs_offline']=compare(live,off)
        row['trained_llm_vs_offline']=compare(live,off,llm_required=True)
        row['current_live_vs_previous_live']=compare(live,old)
        row['both_releases_trained_llm']=all((item.get('activity') or {}).get('trained_llm_treatment_received') is True for item in (live,old))
        cases.append(row)
    output={'schema_version':1,'purpose':PURPOSE,'plan_sha256':sha(args.protocol),'attempt_count':6,
        'all_six_attempts_completed_before_labels':True,'cases':cases,'settings':SETTINGS,
        'passed_attempts':sum(r['passed'] for c in cases for r in c['arms'].values()),'limitations':LIMITATIONS,'quality_gain_required':False}
    base.write_new(root/'comparison.json',output)
    base.write_new(root/'waveform_exposure.json',{'case':CASES[1],'comparison_sha256':sha(root/'comparison.json'),
        'evaluator_sha256':plan['cases'][CASES[1]]['evaluator_sha256'],'outer_labels_read':True,'future_scope':'previously exposed diagnostic'})
    print(json.dumps({'comparison':str(root/'comparison.json'),'passed_attempts':output['passed_attempts']}))
    return 0 if output['passed_attempts']==6 else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('preflight');p.add_argument('--manifest',type=Path,required=True)
    p=sub.add_parser('freeze')
    for name in ('archive','previous-archive','manifest','runtime-seal','deps-path','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--archive-sha256',required=True)
    for command in ('verify','run','suite','evaluate'):
        p=sub.add_parser(command);p.add_argument('--protocol',type=Path,required=True)
        if command=='run':p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--case',choices=CASES,required=True)
    args=parser.parse_args()
    if args.command=='verify':verify(args.protocol);print(json.dumps({'verified':True,'fits_started':False}));return 0
    return globals()[args.command](args)


if __name__=='__main__':raise SystemExit(main())
