#!/usr/bin/env python3
"""Twelve fresh V22/V28/V29 live hourly attempts on one sealed CPU runtime."""
from __future__ import annotations
import argparse
import copy
from datetime import datetime, timezone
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
ROOT=Path('/home/lockr/projects/FrankenML_AlphaFuture2026')
HERE=Path(__file__).resolve().parent
PRIOR_RUNNER_SHA='34ea06abe6fa1c812762482f2ba09944a02cfea7043c7c3d4b10ce9bb99f3516'
PRIOR_PLAN_SHA='c54e046c2cc93f30cae3b283207f7049b9e45cee2884a71825a5ab89fd88cdfa'
V28_RUNNER_SHA='4358892eb4669b3e49a7d857fcf39f0b1286baf622fbdb361109ac7bf6db3bc6'
CANDIDATE_SHA='c0a268c17227048f8c7a52c201ad569f958d319f5348b0f6b8517df7d47998d7'
V28_SHA='c0c40d26978e544e15a7f5897478256ab054e8549ab106c2e03f8275c7efeee3'
V22_SHA='ea042b34314b010f1a8d7f8241155468fb9ecf8fee90a885c578c7e4500b235a'
RUNTIME=Path('/home/lockr/.cache/frankenml_v29_validation_runtime_20261023')
PROBE_SOURCE_SHA='22038deaeae72072c2ce9b6865bcd146aa0f2ddb0657c9adddacf3bc801eb499'
PURPOSE='v29_v28_v22_live_mimo_twelve_new_hourly_attempts_shared_cpu_runtime'
CASES=('original_regression','original_classification_shift','sgemm_runtime','twenty_newsgroups_text')
ARMS=('v22','v28','v29')
SETTINGS={'seconds':3600,'threads':8,'memory_mb':24576,'seed':20261028,
 'policy':'portfolio','refit':True,'trial_seconds':720,'trials':10000,
 'secondary_fits':40000,'llm_max_calls':1000,'llm_max_tokens':16000000}
ARM_MODE={a:{'execution':'sync','budget_mode':'count' if a=='v22' else 'time'} for a in ARMS}
LIMITATIONS=[
 'All four tasks were already evaluated in previous studies; every result here is an exposed diagnostic, not a fresh holdout. One seed and one split per exact release; inner partitions may differ by release, outer rows are identical.',
 'Twelve new attempts, four per release; no reused predictions or quality-selected reruns. A deterministic rotated three-arm order keeps each case on the same CPU pool; order-position counts differ by at most one across four cases.',
 'Each attempt has3600seconds including imports/API/fits/refit/prediction,8 logical CPUs and24576MiB aggregate sampled RSS. Two disjoint pools each have4physical SMT cores; shared host/provider latency remains a confound and release default memory is32GiB.',
 'V28/V29 use exact sequential sync/time releases; V22 uses its unchanged sync architecture. All request10000 primary/40000 secondary/1000 API/16M output caps; V22 hard clamps primary200/secondary8/output1M. An hour is a ceiling, not a required busy duration.',
 'V28/V29 use65536 reference Qwen tokens with8192 reply reserve; V22 retains18000 payload characters. Integrated release differences are not a causal isolation of a single feature. Qwen tokens are not verified native MiMo tokens.',
 'All three releases use the same newly sealed CPU-torch runtime, including fresh constructor preflights. No downloads or dependency installations occur during attempts. Optional TabM use is not forced and no LLM-free control is introduced.',
 'Source/native/distribution runtime files are sealed; excluded mutable bytecode is not a complete runtime-bit freeze. No dependencies are installed at execution.',
 'Actual provider responses, trained provenance-verified LLM hypotheses, measured later feedback, atomic ensembles and selected LLM ancestry are separately reported. Neither selected ancestry nor ensemble use is forced.',
 'Only structurally valid model-backed publications receive diagnostic scores. Technical/treatment failures remain visible and disqualify global recommendations. Bounded prose-only research-audit corrections preserve the original audit and all executable action fields.',
 'One fixed four-task mean normalized error gain versusV22 is used; positive ties retain V28 before V29, otherwise retain eligibleV22. No raw RMSE/F1 averaging, per-dataset routing, SOTA or Boosters-point claim. No outer labels are read until all12 immutable terminal receipts validate.'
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
    require(sha(protocol)==PRIOR_PLAN_SHA,'Predecessor protocol differs from exact frozen V28')
    require(sha(HERE/'run_v28_comparison.py')==V28_RUNNER_SHA,'Frozen V28 runner changed')
    old=legacy();plan=read(protocol);_,base=old.helpers()
    # The predecessor's runtime/interpreter/boot are historical metadata, not
    # requirements on this fresh study. Revalidate frozen code and public inputs.
    require(plan['attempt_count']==8 and set(plan['cases'])==set(CASES)
        and plan['settings']==SETTINGS,'Predecessor design differs')
    require(all(sha(p)==digest for p,digest in plan['dependency_sha256'].items()),'Predecessor helper changed')
    for arm,digest in (('v22',V22_SHA),('v28',V28_SHA)):
        item=plan['archives'][arm]
        require(item['sha256']==digest and sha(item['path'])==digest,'Historical release changed: '+arm)
        require(item['source_files']=={k:hashlib.sha256(v).hexdigest() for k,v in old.archive_files(item['path']).items()},
                'Historical source inventory changed: '+arm)
    for case in plan['cases'].values():
        require(all(sha(Path(case['path'])/p)==digest for p,digest in case['input_sha256'].items()),'Frozen public input changed')
        require(not Path(case['evaluator_path']).resolve().is_relative_to(Path(case['path']).resolve()),'Outer evaluator inside model input')
    return old,plan,base

def schedule():
    return [{'arm':ARMS[(wave+slot+group)%3], 'case':pair[slot], 'batch':group*3+wave,
             'seed':SETTINGS['seed'], 'cpus':list(range(slot*8,(slot+1)*8))}
            for group,pair in enumerate((CASES[:2],CASES[2:])) for wave in range(3) for slot in range(2)]

def archive_record(path):
    path=Path(path).resolve();require(sha(path)==CANDIDATE_SHA,'Not exact approved V29 ZIP')
    files=legacy().archive_files(path)
    require(all(name.endswith('.py') for name in files),'V29 release must be Python-only')
    require(not {'frankenml_async.py','frankenml_harness.py'} & files.keys(),'Excluded architecture packaged')
    require({'frankenml_sequential.py','frankenml_sequential_validation.py','frankenml_tabm.py'} <= files.keys(),'Missing sequential/TabM source')
    return {'path':str(path),'sha256':CANDIDATE_SHA,'source_files':{k:hashlib.sha256(v).hexdigest() for k,v in files.items()}}

def arm_context():
    old=legacy();return {arm:copy.deepcopy(old.ARM_CONTEXT['v22' if arm=='v22' else 'v26']) for arm in ARMS}

def projected_plan(plan,arm):
    require(arm in ARMS,'Unknown comparison arm')
    result=copy.deepcopy(plan)
    result['archives']={'v22':plan['archives']['v22'],'v26':plan['archives'][arm]}
    result['contracts']={'v22':plan['contracts']['v22'],'v26':plan['contracts'][arm]}
    result['arm_context']={'v22':arm_context()['v22'],'v26':arm_context()['v29']}
    return result

def environment(plan,directory,arm,*,provider_env=None,constructor=False):
    require(arm in ARMS,'Unknown comparison arm')
    old=legacy();slot='v22' if arm=='v22' else 'v26'
    old.ARM_MODE=copy.deepcopy(old.ARM_MODE);old.ARM_MODE[slot]=ARM_MODE[arm]
    projected={'provider':plan['provider'],'arm_context':{slot:old.ARM_CONTEXT[slot]}}
    return old.environment(projected,Path(directory),slot,provider_env=provider_env,constructor=constructor)

def runtime_identity(path,base,*,full=False):
    manifest=read(path)
    require(Path(manifest['base_venv']).resolve()==RUNTIME.resolve()==Path(sys.prefix).resolve(),
            'All arms and constructors require the approved shared CPU runtime interpreter')
    require(manifest.get('deps_path') is None,'Undeclared extra dependency root')
    require(manifest['source_archive']['sha256']==CANDIDATE_SHA,'Runtime seal must bind exact V29 archive')
    if full:base.verify_runtime(path)
    return {'path':str(Path(path).resolve()),'sha256':sha(path),'base_venv':str(RUNTIME)}


def constructor_contracts(path, archives, cases, prior):
    contracts=read(path)
    require(set(contracts)==set(ARMS) and all(set(contracts[a])==set(CASES) for a in ARMS),'Exactly twelve fresh constructor contracts required')
    worker=ROOT/'scripts/prepare_v26_constructor.py'
    for arm,name in ((a,c) for a in ARMS for c in CASES):
        archive=archives[arm];item=contracts[arm][name]
        expected_path=Path(path).resolve().parent/'contracts'/arm/name/'constructor.json'
        require(Path(item['path']).resolve()==expected_path.resolve()
            and Path(item['path']).resolve().is_relative_to(Path(path).resolve().parent),
            'Constructor must be freshly prepared inside this study: '+arm+'/'+name)
        report=read(item['path'])
        require(sha(item['path'])==item['sha256'],'Constructor report changed')
        require(report['case']==name and report['arm']==arm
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
            'refit':True,'llm':True,'llm_features':True,'trial_seconds':720,
            'max_trials':200 if arm=='v22' else 10000,'max_secondary_fits':8 if arm=='v22' else 40000}
        if arm!='v22':expected.update(llm_execution='sync',budget_mode='time')
        require(all(report['effective_config'].get(k)==v for k,v in expected.items()),'Constructor effective config differs')
        require(report['planner_limits']['max_calls']==1000 and report['planner_limits']['max_output_tokens']==(1000000 if arm=='v22' else 16000000),
                'Constructor LLM emergency caps differ')
        require(all(report['canonical_metadata'][k]==cases[name]['metadata'][k] for k in
            ('task_type','metric','target','id_columns','train_rows','test_rows','output_columns')),'Constructor canonical task differs')
    return contracts

def prepare(args):
    old,prior,base=predecessor(args.prior)
    runtime=runtime_identity(args.runtime_seal,base,full=True)
    archives={**copy.deepcopy(prior['archives']),'v29':archive_record(args.candidate)}
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    base.write_new(output/'started.json',{'predecessor_plan_sha256':PRIOR_PLAN_SHA,'archives':archives,'runtime_seal':runtime,
        'settings':SETTINGS,'models_fitted':0,'provider_calls':0,'outer_labels_read':False})
    contracts={a:{} for a in ARMS}
    for arm in ARMS:
        source=output/'source'/arm;source.mkdir(parents=True)
        for name,data in old.archive_files(archives[arm]['path']).items():(source/name).write_bytes(data)
    for arm,name in ((a,c) for a in ARMS for c in CASES):
        archive=archives[arm]
        request={'source':str(output/'source'/arm),'source_files':archive['source_files'],'case':name,'arm':arm,
            'case_directory':prior['cases'][name]['path'],'seed':SETTINGS['seed'],'archive_sha256':archive['sha256'],
            'input_sha256':prior['cases'][name]['input_sha256'],'probe':str(output/'probes'/arm/name),
            'output':str(output/'contracts'/arm/name)}
        request_path=output/(arm+'__'+name+'.request.json');base.write_new(request_path,request)
        env=environment({'provider':prior['provider']},output/arm/name,arm,constructor=True)
        env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
        with request_path.with_suffix('.log').open('x') as stream:
            result=subprocess.run([sys.executable,str(ROOT/'scripts/prepare_v26_constructor.py'),
                '--request',str(request_path)],env=env,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=240)
        require(result.returncode==0,'Constructor failed; retain immutable log '+str(request_path))
        path=Path(request['output'])/'constructor.json';contracts[arm][name]={'path':str(path),'sha256':sha(path)}
    base.write_new(output/'contracts.json',contracts)
    constructor_contracts(output/'contracts.json',archives,prior['cases'],prior)
    print(json.dumps({'contracts':str(output/'contracts.json'),'sha256':sha(output/'contracts.json'),'fits':0,'api':0}))
    return 0

def dependencies(prior):
    result=dict(prior['dependency_sha256'])
    for path in (Path(__file__),HERE/'test_v29_comparison.py',HERE/'audit_v29_tools.py',HERE/'test_v29_tools.py',
                 HERE/'audit_v29_compatibility.py',HERE/'test_v29_compatibility.py',HERE/'seal_v21_runtime.py',
                 HERE/'prepare_v26_constructor.py'):
        require(path.is_file(),'Missing dependency '+str(path));result[str(path.resolve())]=sha(path)
    return result

def design():
    return {'schema_version':1,'purpose':PURPOSE,'settings':SETTINGS,'schedule':schedule(),
      'attempt_count':12,'concurrency':2,'outer_read_barrier':12,'no_retry':True,'model_fallback':False,
      'credentials_saved':False,'selected_llm_weight_required':False,'ensemble_use_required':False,
      'exposure_status':{name:'previously_evaluated_diagnostic' for name in CASES},
      'global_selection_rule':'fixed_four_task_mean_normalized_error_gain_vs_v22; technical_and_treatment_all4; positive_ties_v28_before_v29; otherwise_retain_v22',
      'arm_mode':ARM_MODE,'arm_context':arm_context(),'limitations':LIMITATIONS}

def freeze(args):
    old,prior,base=predecessor(args.prior)
    require(not args.output.exists(),'New immutable directory required')
    archives={**copy.deepcopy(prior['archives']),'v29':archive_record(args.candidate)}
    require(archives['v22']['sha256']==V22_SHA,'Exact V22 release differs')
    contracts=constructor_contracts(args.contracts,archives,prior['cases'],prior)
    provider=old.public_provider_identity(old.credential_environment(args.credentials_env_file))
    require(provider==prior['provider'],'Provider differs from approved route')
    runtime=runtime_identity(args.runtime_seal,base,full=True)
    preparation=read(args.contracts.parent/'started.json')
    require(preparation['runtime_seal']==runtime and preparation['archives']==archives,
            'Constructor/runtime binding differs')
    namespace=namespace_identity();assert_process_namespace({'host_namespace':namespace})
    plan={**design(),'archives':archives,'cases':copy.deepcopy(prior['cases']),'provider':provider,
      'requested_caps':copy.deepcopy(old.REQUESTED_CAPS),'cpu_pools':copy.deepcopy(prior['cpu_pools']),
      'contracts':contracts,'contracts_path':str(args.contracts.resolve()),'contracts_sha256':sha(args.contracts),
      'predecessor':{'protocol':str(args.prior.resolve()),'plan_sha256':PRIOR_PLAN_SHA,
        'runner':str(HERE/'run_v28_comparison.py'),'runner_sha256':V28_RUNNER_SHA},
      'preparation_path':str((args.contracts.parent/'started.json').resolve()),
      'preparation_sha256':sha(args.contracts.parent/'started.json'),
      'runtime_seal':runtime,'python_binary_sha256':sha(sys.executable),
      'dependency_sha256':dependencies(prior),'host_at_freeze':old.resource_preflight(),
      'host_namespace':namespace,'created_utc':base.legacy.utc()}
    args.output.mkdir(parents=True);base.write_new(args.output/'comparison_plan.json',plan)
    verify(args.output/'comparison_plan.json')
    print(json.dumps({'protocol':str(args.output/'comparison_plan.json'),'sha256':sha(args.output/'comparison_plan.json'),'fits_started':False}))
    return 0

def verify(path,*,require_candidate=True,full_runtime=False):
    plan=read(path);old,prior,base=predecessor(plan['predecessor']['protocol'])
    require(all(plan.get(k)==v for k,v in design().items()),'Frozen V29 study design differs')
    require(plan['predecessor']=={'protocol':str(Path(plan['predecessor']['protocol']).resolve()),'plan_sha256':PRIOR_PLAN_SHA,
      'runner':str(HERE/'run_v28_comparison.py'),'runner_sha256':V28_RUNNER_SHA},'Helper binding differs')
    require(plan['dependency_sha256']==dependencies(prior),'Frozen dependency changed')
    require(plan['cases']==prior['cases'] and plan['provider']==prior['provider']
       and plan['cpu_pools']==prior['cpu_pools'],'Data/provider/CPU pools changed')
    require(runtime_identity(plan['runtime_seal']['path'],base,full=full_runtime)==plan['runtime_seal'],'Runtime changed')
    require(plan['requested_caps']==old.REQUESTED_CAPS,'Requested caps changed')
    require(plan['archives']=={**prior['archives'],'v29':archive_record(plan['archives']['v29']['path'])},'Archives differ')
    require(plan['archives']['v22']['sha256']==V22_SHA,'Wrong V22 archive')
    require(sha(plan['contracts_path'])==plan['contracts_sha256'] and constructor_contracts(
        plan['contracts_path'],plan['archives'],plan['cases'],prior)==plan['contracts'],'Constructor seal changed')
    require(sha(plan['preparation_path'])==plan['preparation_sha256'],'Preparation seal changed')
    preparation=read(plan['preparation_path'])
    require(preparation['runtime_seal']==plan['runtime_seal'] and preparation['archives']==plan['archives'],
            'Fresh constructor runtime binding changed')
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

def audit_module():
    scripts=str(ROOT/'scripts')
    if scripts not in sys.path:sys.path.insert(0,scripts)
    return load_module('_v28_exact_ensemble_audit',ROOT/'scripts/audit_v27_ensembles.py')

def synchronous_audit(work,report,config,arm):
    require(arm in ('v28','v29'),'Sequential audit requires a sequential release')
    summary=read(work/'sequential_search.json') if (work/'sequential_search.json').is_file() else {}
    required={'architecture':'sequential_'+arm,'execution':'sync','concurrent_planning':False}
    checks={'effective_sync':config.get('llm_execution')=='sync',
       'report_architecture':report.get('architecture')==required['architecture'],
       'harness_disabled':report.get('harness')=={'execution':'sync','enabled':False},
       'controller_completed':all(summary.get(k)==v for k,v in required.items()) and bool(summary.get('stop_reason')),
       'report_controller_identity':all((report.get('sequential_search') or {}).get(k)==summary.get(k)
            for k in (*required,'stop_reason','phase_counts')),
       'no_async_harness_artifacts':not any((work/n).exists() for n in ('harness_events.jsonl','harness_state.json'))}
    return {'passed':all(checks.values()),'checks':checks,'summary':summary,
       'scope':'Exact Python-only source inventory plus completed synchronous controller report; sandbox watchdog thread allowed.'}

def agent_evidence(directory,job,plan,base):
    old=legacy();slot='v22' if job['arm']=='v22' else 'v26'
    audit=old.agent_evidence(directory,{**job,'arm':slot},projected_plan(plan,job['arm']),base)
    work=base.safe_work(audit['report'],directory/'task')
    ensemble_module=audit_module()
    tools_module=load_module('_v29_frozen_tools_audit',HERE/'audit_v29_tools.py')
    if job['arm'] in ('v28','v29'):
        additional=ensemble_module.audit_run(work)
        if job['arm']=='v29':
            additional=tools_module.audit_ensembles(work,archive_sha256=plan['archives']['v29']['sha256'],
                raw_audit=additional)
        audit=ensemble_module.supplement_frozen_audit(audit,additional)
        audit['ensemble_audit']=additional
        audit['checks']['ensemble_evidence_integrity']=additional['integrity']['passed'] is True
        # A changed architecture needs affirmative proof, never a silently removed gate.
        audit['raw_legacy_asynchronous_check']=audit['checks'].pop('asynchronous_execution',None)
        sequential=synchronous_audit(work,audit['report'],read(work/'config.json'),job['arm'])
        audit['sequential_audit']=sequential;audit['checks']['synchronous_sequential_execution']=sequential['passed']
    supplement=load_module('_v28_bounded_prose_audit',HERE/'audit_v28_integrity.py')
    audit=supplement.supplement_frozen_audit(audit,work)
    compatibility=load_module('_v29_exact_compatibility_audit',HERE/'audit_v29_compatibility.py')
    audit=compatibility.supplement_frozen_audit(audit,work,arm=job['arm'])
    tools_audit=tools_module.audit_run(work)
    audit['v29_tools_audit']=tools_audit
    audit['checks']['tool_trace_integrity']=tools_audit['integrity']['passed'] is True
    trials=base.optional_json(work/'trials.json',[]);events=base.legacy.jsonl(work/'llm_events.jsonl')
    treatment=old.treatment_audit(trials,events,audit['llm_audit'])
    audit['llm_treatment_audit']=treatment
    audit['activity'].update(actual_llm_treatment=treatment,trained_llm_treatment_received=treatment['passed'],
        ensemble_audit=audit.get('ensemble_audit'),tool_audit=tools_audit,arm_mode=ARM_MODE[job['arm']])
    return audit

def completed(protocol,plan,base):
    outcomes=base.completed(protocol,plan)
    for saved in outcomes.values():
        arm=saved['receipt']['job']['arm']
        require(saved['receipt']['archive']==plan['archives'][arm],'Completed attempt archive differs')
    return outcomes

def executor():
    module=legacy();module.__file__=str(Path(__file__).resolve());module.ARMS=ARMS
    module.verify=verify;module.selected_archive=lambda plan,arm:plan['archives'][arm]
    module.environment=environment;module.agent_evidence=agent_evidence
    module.completed=completed;module.evaluate=evaluate
    return module

def run(args):
    plan,_=verify(args.protocol);assert_process_namespace(plan)
    return executor().run(args)

def suite(args):
    plan,_=verify(args.protocol);assert_process_namespace(plan)
    require(not args.resume,'Automatic resume/retry is not permitted in this new study')
    return executor().suite(args)

def provider_probe(path,plan,credentials_path,*,now=None):
    """Bind a successful, recent non-benchmark probe to the exact launch envmap."""
    probe=read(path)
    require(probe.get('passed') is True,'A successful live provider probe is required; no attempt created')
    require(all(probe.get(k)==v for k,v in plan['provider'].items()),'Provider probe route/model differs')
    require(probe.get('response_model')==plan['provider']['model'],'Provider probe response model differs')
    require(probe.get('probe_source_sha256')==PROBE_SOURCE_SHA,'Provider probe source differs')
    require(probe.get('credential_envmap_sha256')==sha(credentials_path),'Provider probe credential envmap differs')
    require(probe.get('benchmark_rows_sent') is False and probe.get('credentials_saved') is False
            and type(probe.get('attempts')) is int and probe['attempts']==1,'Provider probe scope differs')
    completed=datetime.fromisoformat(probe.get('completed_utc',''))
    require(completed.tzinfo is not None,'Provider probe needs an explicit UTC offset')
    age=(datetime.now(timezone.utc).timestamp() if now is None else now)-completed.timestamp()
    require(-60.<=age<=3600.,'Provider probe is stale or future-dated; obtain one fresh probe')
    return {'path':str(Path(path).resolve()),'sha256':sha(path),'completed_utc':probe['completed_utc'],
            'credential_envmap_sha256':probe['credential_envmap_sha256'],
            'provider':copy.deepcopy(plan['provider']),'passed':True}

def launch(args):
    import fcntl
    plan,base=verify(args.protocol,full_runtime=True);old=legacy()
    env=old.credential_environment(args.credentials_env_file)
    require(old.public_provider_identity(env)==plan['provider'],'Credential envmap differs; no attempt created')
    assert_process_namespace(plan);old.resource_preflight()
    root=args.protocol.resolve().parent
    with (root/'.launch.lock').open('a') as lease:
        fcntl.flock(lease.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not any((root/name).exists() for name in ('launch_intent.json','detached_launch_000.json',
            'all_phase_started.json','evaluation_started.json')),'Already launched or unresolved intent; no retry')
        probe=provider_probe(args.provider_probe,plan,args.credentials_env_file)
        base.write_new(root/'launch_intent.json',{'plan_sha256':sha(args.protocol),'runner_sha256':sha(__file__),
            'created_utc':base.legacy.utc(),'automatic_retry':False,'provider_probe':probe})
        command=[sys.executable,str(Path(__file__).resolve()),'suite','--protocol',str(args.protocol.resolve()),'--phase','all']
        with (root/'detached_000.log').open('xb') as log:
            process=subprocess.Popen(command,cwd=ROOT,env=env,start_new_session=True,stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT)
        base.write_new(root/'detached_launch_000.json',{'plan_sha256':sha(args.protocol),
            'runner_sha256':sha(__file__),'process':old.process_identity(process.pid),'phase':'all',
            'started_utc':base.legacy.utc(),'resume':False,'credentials_saved':False,'provider_probe':probe})
    print(json.dumps({'detached':True,'pid':process.pid,'attempts':12,'automatic_evaluation_after_all_twelve':True}))
    return 0

def require_barrier(protocol,plan,base):
    outcomes=completed(protocol,plan,base)
    require(len(outcomes)==12 and set(outcomes)=={a+'/'+c for a in ARMS for c in CASES},'All twelve terminal receipts required')
    return outcomes

def selection(rows):
    require(len(rows)==4 and {r['case'] for r in rows}==set(CASES),'All four tasks required')
    eligibility={arm:all(row['arms'][arm].get('metrics_status')=='qualified_live_llm' for row in rows) for arm in ARMS}
    aggregates={}
    for arm in ARMS:
        gains=[row['normalized_error_gain_vs_v22'][arm] for row in rows]
        aggregates[arm]=sum(g['gain'] for g in gains)/4 if all(g['available'] for g in gains) else None
    positive={a:aggregates[a] for a in ('v28','v29') if eligibility['v22'] and eligibility[a]
              and aggregates[a] is not None and aggregates[a]>1e-12}
    maximum=max(positive.values(),default=None)
    winners=[a for a in ('v28','v29') if a in positive and abs(positive[a]-maximum)<=1e-12]
    recommended=winners[0] if winners else 'v22' if eligibility['v22'] else None
    return {'eligible':eligibility,'mean_normalized_error_gain_vs_v22':aggregates,'global_winners':winners,
        'recommended_arm':recommended,'single_winner':winners[0] if len(winners)==1 else None,
        'per_dataset_routing':False,'ensemble_causal_gain_claimed':False}

def evaluate(args):
    plan,base=verify(args.protocol,full_runtime=True)
    outcomes=require_barrier(args.protocol,plan,base);root=args.protocol.resolve().parent
    base.write_new(root/'evaluation_started.json',{'plan_sha256':sha(args.protocol),'created_utc':base.legacy.utc(),
        'all_twelve_terminal_before_outer_read':True,'receipt_sha256':{k:v['receipt_sha256'] for k,v in outcomes.items()}})
    import numpy as np
    import pandas as pd
    old=legacy();rows=[]
    for name in CASES:
        case=plan['cases'][name];meta=case['metadata'];row={'case':name,'metric':meta['metric'],
            'scope':'previously_evaluated_diagnostic','arms':{}}
        outer_error=None
        try:
            require(sha(case['evaluator_path'])==case['evaluator_sha256'],'Sealed evaluator bytes changed')
            with np.load(case['evaluator_path'],allow_pickle=False) as labels:
                truth,ids=labels['y_true'],labels['row_ids'].astype(str)
            train=pd.read_csv(Path(case['path'])/'data/train.csv')
        except Exception as exc:outer_error=base.safe_error(exc)
        for arm in ARMS:
            saved=outcomes[arm+'/'+name];receipt,evidence=saved['receipt'],saved['evidence']
            result={'passed_pre_outer':receipt['passed'],'outer_metrics':{},'error':outer_error,'failure':receipt['error'],
                'failed_checks':[k for k,v in receipt['checks'].items() if not v],'activity':evidence.get('activity'),
                'ensemble_audit':evidence.get('ensemble_audit'),'trial_failures':evidence.get('trial_failures'),
                'resource_usage':receipt['resource_usage'],'receipt_sha256':saved['receipt_sha256'],
                'prediction_sha256':receipt['prediction_sha256'],'split':evidence.get('split'),
                'diagnostic_scoring_allowed':old.diagnostic_scoring_allowed(receipt,evidence)}
            if result['diagnostic_scoring_allowed'] and outer_error is None:
                try:
                    pred,test,_,columns=base.scoring.prediction_frame(receipt['prediction_path'],case)
                    require(np.array_equal(test[meta['id_columns'][0]].astype(str).to_numpy(),ids),'Evaluator row identities differ')
                    result['outer_metrics']=base.scoring.metric_values(meta,truth,pred[columns].to_numpy(),train,test)
                    require(all(math.isfinite(v) for v in result['outer_metrics'].values()),'Nonfinite metric')
                except Exception as exc:result['error']=base.safe_error(exc)
            result['passed']=receipt['passed'] and result['error'] is None and meta['metric'] in result['outer_metrics']
            qualified=result['passed'] and (evidence.get('activity') or {}).get('actual_llm_treatment',{}).get('passed') is True
            result['metrics_status']=('qualified_live_llm' if qualified else 'diagnostic_unqualified') if result['outer_metrics'] else 'unavailable'
            row['arms'][arm]=result
        # Descriptive gains remain visible even when strict treatment eligibility fails.
        def gain(left,right):
            current,control=(row['arms'][a] for a in (left,right))
            return old.normalized_gain(
                {'passed':meta['metric'] in current['outer_metrics'],'outer_metrics':current['outer_metrics']},
                {'passed':meta['metric'] in control['outer_metrics'],'outer_metrics':control['outer_metrics']},meta['metric'])
        row['normalized_error_gain_vs_v22']={a:gain(a,'v22') for a in ARMS}
        row['v29_normalized_error_gain_vs_v28']=gain('v29','v28')
        rows.append(row)
    output={'schema_version':1,'purpose':PURPOSE,'plan_sha256':sha(args.protocol),'attempt_count':12,
        'all_twelve_terminal_before_outer_read':True,'cases':rows,'settings':SETTINGS,'arm_context':arm_context(),
        'passed_attempts':sum(r['passed'] for row in rows for r in row['arms'].values()),
        'archive_sha256':{a:plan['archives'][a]['sha256'] for a in ARMS},'limitations':LIMITATIONS,'global_selection':selection(rows)}
    base.write_new(root/'comparison.json',output)
    print(json.dumps({'comparison':str(root/'comparison.json'),'passed_attempts':output['passed_attempts']}))
    return 0 if output['passed_attempts']==12 else 1

def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    for command in ('prepare','freeze'):
        p=sub.add_parser(command);p.add_argument('--prior',type=Path,required=True)
        p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
        if command=='freeze':
            p.add_argument('--contracts',type=Path,required=True);p.add_argument('--credentials-env-file',type=Path,required=True)
        p.add_argument('--runtime-seal',type=Path,required=True)
    for command in ('verify','run','attempt','suite','launch','evaluate'):
        p=sub.add_parser(command);p.add_argument('--protocol',type=Path,required=True)
        if command=='launch':
            p.add_argument('--credentials-env-file',type=Path,required=True)
            p.add_argument('--provider-probe',type=Path,required=True)
        if command in ('run','attempt'):
            p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--case',choices=CASES,required=True)
        if command=='suite':p.add_argument('--phase',choices=['all'],default='all');p.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if args.command=='verify':
        verify(args.protocol,full_runtime=True);print(json.dumps({'verified':True,'fits_started':False}));return 0
    if args.command=='attempt':return run(args)
    return globals()[args.command](args)

if __name__=='__main__':raise SystemExit(main())

