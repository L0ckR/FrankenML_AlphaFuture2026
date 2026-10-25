#!/usr/bin/env python3
"""Four immutable V30 rev1 hourly attempts after the sealed V29 twelve-run series.

Existing V22/V28 predictions are historical controls. Frozen predecessor
helpers are loaded privately; no predecessor files, attempts or outputs change.
"""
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
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
PRIOR_RUNNER_SHA='68911dba5c9da0a592be4f8ebec5ac60627779185014368ca8a4749c430037a0'
PRIOR_PLAN_SHA='d549ac22701ad8667058dca1f9b530ec38fc6b1f229ad5b891fe7c24f26641ec'
CANDIDATE_SHA='d26357c67e1a90a4ec03757f56146088b4162c901fd7d6d3546e5975c2349542'
PROBE_SOURCE_SHA='98acb2ce4d2985b294b71af65d8bf5e97b14c4bc6d2fc900354acc30b46ff058'
PURPOSE='v30_rev1_four_live_mimo_hourly_attempts_after_frozen_v29_with_historical_v22_v28_controls'
CASES=('original_regression','original_classification_shift','sgemm_runtime','twenty_newsgroups_text')
ARMS=('v30_rev1',)
CONTROL_ARMS=('v22','v28')
COMPARISON_ARMS=CONTROL_ARMS+ARMS
SETTINGS={'seconds':3600,'threads':8,'memory_mb':24576,'seed':20261028,
 'policy':'portfolio','refit':True,'trial_seconds':720,'trials':10000,
 'secondary_fits':40000,'llm_max_calls':1000,'llm_max_tokens':16000000}
ARM_MODE={'v30_rev1':{'execution':'sync','budget_mode':'time'}}
LIMITATIONS=[
 'Four new V30 rev1 attempts use the eight immutable V22/V28 attempts from the preceding V29 series as historical controls; no control fits are added. Controls and treatment are nonconcurrent: host/provider latency and version order confound release differences.',
 'All four tasks are previously exposed diagnostics, one seed and one split per release. Outer rows match the predecessor; inner partitions may differ by release. This is not a fresh holdout or causal isolation of TabM, ensembles or any single change.',
 'The predecessor evaluator remains unchanged and may write its twelve-run results. This runner reads no predecessor outer quality, comparison result or outer label array until all twelve predecessor and four new attempts are terminal and sealed. Internal status/validation monitoring is distinct from outer evaluation.',
 'Each new attempt has a3600-second wall ceiling,8 logical CPUs and24576MiB aggregate sampled RSS. Two disjoint8-CPU pools run at most two attempts; the hour is a ceiling, not a required busy duration.',
 'Exact V30 rev1 sync/time/portfolio source requests10000 primary/40000 secondary/1000 API/16M output caps and720-second trial ceilings,65536 reference Qwen context tokens and8192 reply reserve. No retry, fallback, source retuning or per-task version routing.',
 'All attempts share the unchanged sealed CPU-torch runtime previously bound to V29. This is explicit runtime reuse, not a V30 reseal. No installs/downloads; excluded mutable bytecode is not a full runtime-bit freeze.',
 'One benign live MiMo request using the exact V30 wire policy is made only after the predecessor process/receipt barrier immediately before the new suite. Assigned replies, trained hypotheses, feedback, ensembles and selected ancestry remain separate outcomes; none is forced.',
 'Diagnostic metrics remain visible for structurally valid publications even when technical/treatment checks fail. Original audit failures remain retained; strict qualification gates global recommendations.',
 'One fixed four-task mean normalized error gain versusV22 selects only arms qualified on all four tasks. Positive ties retain V28 before V30 rev1; otherwise retain eligibleV22. No raw RMSE/F1 averaging, per-dataset routing, SOTA or Boosters-point claim.'
]

def read(path):return json.loads(Path(path).read_text())
def sha(path):
 digest=hashlib.sha256()
 with Path(path).open('rb') as stream:
  for block in iter(lambda:stream.read(1024**2),b''):digest.update(block)
 return digest.hexdigest()
def require(condition,message):
 if not condition:raise ValueError(message)
def load_module(name,path):
 spec=importlib.util.spec_from_file_location(name,path)
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def modern():
 path=HERE/'run_v29_comparison.py'
 require(sha(path)==PRIOR_RUNNER_SHA,'Frozen V29 runner changed')
 return load_module('_v30_private_v29_helpers',path)
def legacy():return modern().legacy()
def predecessor(protocol,*,full_runtime=False):
 protocol=Path(protocol).resolve()
 require(sha(protocol)==PRIOR_PLAN_SHA,'Predecessor is not the exact frozen V29 protocol')
 old=modern();plan,base=old.verify(protocol,full_runtime=full_runtime)
 require(plan['attempt_count']==12 and plan['settings']==SETTINGS and tuple(plan['cases']) and set(plan['cases'])==set(CASES),'Predecessor design differs')
 return old,plan,base

def adapted():
 module=modern();module.ARMS=ARMS;module.ARM_MODE=copy.deepcopy(ARM_MODE)
 return module

def environment(plan,directory,arm,*,provider_env=None,constructor=False):
 require(arm in ARMS,'Unknown V30 rev1 arm')
 return adapted().environment(plan,directory,arm,provider_env=provider_env,constructor=constructor)

def schedule():
 return [{'arm':'v30_rev1','case':name,'batch':i//2,'seed':SETTINGS['seed'],
          'cpus':list(range((i%2)*8,(i%2+1)*8))} for i,name in enumerate(CASES)]

def archive_record(path):
 path=Path(path).resolve();require(sha(path)==CANDIDATE_SHA,'Not the exact approved V30 rev1 ZIP')
 files=legacy().archive_files(path)
 require(all(name.endswith('.py') for name in files),'V30 rev1 must be the flat Python-only release')
 require(not {'frankenml_async.py','frankenml_harness.py'} & files.keys(),'Excluded architecture packaged')
 require({'frankenml_sequential.py','frankenml_tabm.py','frankenml_llm_recovery.py'}<=files.keys(),'Missing sequential/TabM/request-policy source')
 return {'path':str(path),'sha256':CANDIDATE_SHA,'source_files':{name:hashlib.sha256(data).hexdigest() for name,data in files.items()}}

def constructor_contracts(path,archives,cases,prior):
 return adapted().constructor_contracts(path,archives,cases,prior)

def _constructor_limits():
 os.sched_setaffinity(0,{0});os.nice(19)

def prepare(args):
 old,prior,base=predecessor(args.prior)
 runtime=old.runtime_identity(args.runtime_seal,base,full=True)
 require(runtime==prior['runtime_seal'],'Reuse the exact predecessor runtime seal; no reseal')
 archives={'v30_rev1':archive_record(args.candidate)}
 output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
 base.write_new(output/'started.json',{'predecessor_plan_sha256':PRIOR_PLAN_SHA,'archives':archives,'runtime_seal':runtime,
  'settings':SETTINGS,'models_fitted':0,'provider_calls':0,'outer_labels_read':False})
 source=output/'source'/'v30_rev1';source.mkdir(parents=True)
 for name,data in old.legacy().archive_files(archives['v30_rev1']['path']).items():(source/name).write_bytes(data)
 contracts={'v30_rev1':{}}
 for name in CASES:
  archive=archives['v30_rev1']
  request={'source':str(source),'source_files':archive['source_files'],'case':name,'arm':'v30_rev1',
   'case_directory':prior['cases'][name]['path'],'seed':SETTINGS['seed'],'archive_sha256':CANDIDATE_SHA,
   'input_sha256':prior['cases'][name]['input_sha256'],'probe':str(output/'probes'/'v30_rev1'/name),
   'output':str(output/'contracts'/'v30_rev1'/name)}
  path=output/('v30_rev1__'+name+'.request.json');base.write_new(path,request)
  env=environment({'provider':prior['provider']},output/'v30_rev1'/name,'v30_rev1',constructor=True)
  env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
  with path.with_suffix('.log').open('x') as stream:
   result=subprocess.run([sys.executable,str(HERE/'prepare_v26_constructor.py'),'--request',str(path)],env=env,
    cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=240,preexec_fn=_constructor_limits)
  require(result.returncode==0,'Constructor failed; retain immutable log '+str(path))
  report=Path(request['output'])/'constructor.json';contracts['v30_rev1'][name]={'path':str(report),'sha256':sha(report)}
 base.write_new(output/'contracts.json',contracts)
 constructor_contracts(output/'contracts.json',archives,prior['cases'],prior)
 print(json.dumps({'contracts':str(output/'contracts.json'),'sha256':sha(output/'contracts.json'),'fits':0,'api':0}))
 return 0

def arm_context():return {'v30_rev1':copy.deepcopy(legacy().ARM_CONTEXT['v26'])}
def dependencies(prior):
 result=dict(prior['dependency_sha256'])
 for name in ('run_v30_comparison.py','test_v30_comparison.py','audit_v30_tools.py','test_v30_tools.py',
              'probe_v30_provider.py','test_v30_probe.py'):
  path=HERE/name;require(path.is_file(),'Missing new sealed dependency '+str(path));result[str(path.resolve())]=sha(path)
 return result

def design():
 return {'schema_version':1,'purpose':PURPOSE,'settings':SETTINGS,'schedule':schedule(),'attempt_count':4,
  'concurrency':2,'outer_read_barrier':{'predecessor':12,'current':4},'no_retry':True,'model_fallback':False,
  'credentials_saved':False,'selected_llm_weight_required':False,'ensemble_use_required':False,'control_fits_requested':0,
  'historical_control_arms':list(CONTROL_ARMS),'controls_nonconcurrent':True,'predecessor_outer_results_read_for_design':False,
  'global_selection_rule':'fixed_four_task_mean_normalized_error_gain_vs_v22; technical_and_treatment_all4; positive_ties_v28_before_v30_rev1; otherwise_retain_v22',
  'arm_mode':ARM_MODE,'arm_context':arm_context(),'limitations':LIMITATIONS}

def freeze(args):
 old,prior,base=predecessor(args.prior,full_runtime=True)
 require(not args.output.exists(),'New immutable protocol directory required')
 archives={'v30_rev1':archive_record(args.candidate)}
 contracts=constructor_contracts(args.contracts,archives,prior['cases'],prior)
 preparation_path=args.contracts.parent/'started.json';preparation=read(preparation_path)
 runtime=old.runtime_identity(args.runtime_seal,base,full=True)
 require(runtime==prior['runtime_seal']==preparation['runtime_seal'],'Shared original runtime seal differs')
 require(preparation['archives']==archives and preparation['predecessor_plan_sha256']==PRIOR_PLAN_SHA,'Preparation identity differs')
 provider=old.legacy().public_provider_identity(old.legacy().credential_environment(args.credentials_env_file))
 require(provider==prior['provider'],'Provider differs from the current V29 study')
 namespace=old.namespace_identity();old.assert_process_namespace({'host_namespace':namespace})
 require(namespace==prior['host_namespace'],'Predecessor host boot/namespace differs; no cross-boot continuation')
 plan={**design(),'archives':archives,'cases':copy.deepcopy(prior['cases']),'provider':provider,
  'cpu_pools':copy.deepcopy(prior['cpu_pools']),'requested_caps':copy.deepcopy(prior['requested_caps']),
  'contracts':contracts,'contracts_path':str(args.contracts.resolve()),'contracts_sha256':sha(args.contracts),
  'preparation_path':str(preparation_path.resolve()),'preparation_sha256':sha(preparation_path),
  'predecessor':{'protocol':str(args.prior.resolve()),'plan_sha256':PRIOR_PLAN_SHA,
    'runner':str(HERE/'run_v29_comparison.py'),'runner_sha256':PRIOR_RUNNER_SHA,'attempt_count':12},
  'runtime_seal':runtime,'runtime_reuse':{'resealed':False,'source_archive_sha256':prior['archives']['v29']['sha256'],
    'new_execution_archive_sha256':CANDIDATE_SHA},'python_binary_sha256':sha(sys.executable),
  'dependency_sha256':dependencies(prior),'host_at_freeze':old.legacy().host_resources(),
  'host_namespace':namespace,'created_utc':base.legacy.utc()}
 args.output.mkdir(parents=True);base.write_new(args.output/'comparison_plan.json',plan)
 verify(args.output/'comparison_plan.json')
 print(json.dumps({'protocol':str(args.output/'comparison_plan.json'),'sha256':sha(args.output/'comparison_plan.json'),'fits_started':False}))
 return 0

def verify(path,*,require_candidate=True,full_runtime=False):
 plan=read(path);old,prior,base=predecessor(plan['predecessor']['protocol'],full_runtime=full_runtime)
 require(all(plan.get(k)==v for k,v in design().items()),'Frozen V30 rev1 design differs')
 require(plan['predecessor']=={'protocol':str(Path(plan['predecessor']['protocol']).resolve()),'plan_sha256':PRIOR_PLAN_SHA,
  'runner':str(HERE/'run_v29_comparison.py'),'runner_sha256':PRIOR_RUNNER_SHA,'attempt_count':12},'Predecessor binding differs')
 require(plan['dependency_sha256']==dependencies(prior),'Frozen dependency changed')
 require(plan['cases']==prior['cases'] and plan['provider']==prior['provider'] and plan['cpu_pools']==prior['cpu_pools']
  and plan['requested_caps']==prior['requested_caps'],'Shared public data/provider/resources differ')
 require(plan['runtime_seal']==prior['runtime_seal'] and old.runtime_identity(plan['runtime_seal']['path'],base,full=False)==plan['runtime_seal'],'Shared runtime changed')
 require(plan['runtime_reuse']=={'resealed':False,'source_archive_sha256':prior['archives']['v29']['sha256'],
  'new_execution_archive_sha256':CANDIDATE_SHA},'Runtime reuse provenance differs')
 require(plan['host_namespace']==prior['host_namespace'],'Frozen host identity differs')
 require(plan['archives']=={'v30_rev1':archive_record(plan['archives']['v30_rev1']['path'])},'New release inventory differs')
 require(sha(plan['contracts_path'])==plan['contracts_sha256'] and constructor_contracts(plan['contracts_path'],
  plan['archives'],plan['cases'],prior)==plan['contracts'],'Constructor seal changed')
 require(sha(plan['preparation_path'])==plan['preparation_sha256'],'Preparation seal changed')
 preparation=read(plan['preparation_path'])
 require(preparation['archives']==plan['archives'] and preparation['runtime_seal']==plan['runtime_seal']
  and preparation['predecessor_plan_sha256']==PRIOR_PLAN_SHA,'Preparation provenance changed')
 require(sha(sys.executable)==plan['python_binary_sha256'],'Interpreter changed')
 return plan,base

def namespace_identity():return modern().namespace_identity()
def assert_process_namespace(plan):return modern().assert_process_namespace(plan)

def predecessor_ready(plan,*,verify_artifacts=True):
 """Only process/terminal metadata; never opens comparison.json or label arrays."""
 assert_process_namespace(plan)
 protocol=Path(plan['predecessor']['protocol']);require(sha(protocol)==PRIOR_PLAN_SHA,'Predecessor plan changed')
 prior=read(protocol);require(prior['host_namespace']==plan['host_namespace'],'Predecessor boot/namespace changed')
 require(prior['attempt_count']==12 and len(prior['schedule'])==12,'Predecessor must contain twelve attempts')
 root=protocol.parent;old=legacy();_,base=old.helpers()
 supervisors=[read(p) for p in root.glob('detached_launch_*.json')]
 require(bool(supervisors),'Predecessor has no registered supervisor')
 jobs=[read(p) for p in (root/'launch_records').glob('*.json') if '.intent.' not in p.name]
 registered=supervisors+jobs
 require(all(row.get('plan_sha256')==PRIOR_PLAN_SHA for row in registered),'Predecessor registry plan mismatch')
 require(all(row.get('job') in prior['schedule'] for row in jobs),'Predecessor job outside schedule')
 for row in registered:
  identity=row.get('process')
  require(isinstance(identity,dict) and type(identity.get('pid')) is int and identity['pid']>0
   and isinstance(identity.get('start_ticks'),str) and identity['start_ticks'].isdigit(),'Missing PID/start-tick identity')
 if any(old.active_process(row) for row in registered):return False
 require(len(jobs)==12 and len({(r['job']['arm'],r['job']['case']) for r in jobs})==12,'Predecessor launch registry incomplete')
 marker=root/'all_phase_completed.json';require(marker.is_file(),'Predecessor exited incomplete; no retry or bypass')
 done=read(marker)
 require(done.get('all_phase_attempts_completed') is True and done.get('attempt_count')==12,'Predecessor completion marker differs')
 for job in prior['schedule']:
  directory=root/'runs'/job['arm']/job['case'];receipt=read(directory/'harness_receipt.json')
  require(receipt.get('completed') is True and receipt.get('plan_sha256')==PRIOR_PLAN_SHA and receipt.get('job')==job,
   'Predecessor terminal receipt mismatch')
  require(receipt.get('archive')==prior['archives'][job['arm']],'Predecessor terminal release mismatch')
  require(receipt.get('outer_labels_opened') is False and receipt.get('retry_or_fallback') is False
   and receipt.get('passed')==all(receipt.get('checks',{'missing':False}).values()),'Invalid predecessor terminal scope')
  if verify_artifacts:
   # Hash files without parsing stored reports, scores or model predictions.
   require(base.artifacts(directory)==receipt.get('artifact_sha256'),'Predecessor artifact inventory changed')
   if receipt.get('prediction_path') is not None:
    prediction=Path(receipt['prediction_path']).resolve()
    require(prediction.is_relative_to(directory.resolve()),'Predecessor prediction escapes attempt')
    require((sha(prediction) if prediction.is_file() else None)==receipt.get('prediction_sha256'),'Predecessor prediction changed')
 return True

def projected_plan(plan):
 result=copy.deepcopy(plan);result['archives']={'v26':plan['archives']['v30_rev1']}
 result['contracts']={'v26':plan['contracts']['v30_rev1']};result['arm_context']={'v26':legacy().ARM_CONTEXT['v26']}
 return result

def synchronous_audit(work,report,config):
 summary=read(work/'sequential_search.json') if (work/'sequential_search.json').is_file() else {}
 required={'architecture':'sequential_v30','execution':'sync','concurrent_planning':False}
 checks={'effective_sync':config.get('llm_execution')=='sync','report_architecture':report.get('architecture')=='sequential_v30',
  'harness_disabled':report.get('harness')=={'execution':'sync','enabled':False},
  'controller_completed':all(summary.get(k)==v for k,v in required.items()) and bool(summary.get('stop_reason')),
  'report_controller_identity':all((report.get('sequential_search') or {}).get(k)==summary.get(k) for k in (*required,'stop_reason','phase_counts')),
  'no_async_harness_artifacts':not any((work/name).exists() for name in ('harness_events.jsonl','harness_state.json'))}
 return {'passed':all(checks.values()),'checks':checks,'summary':summary,'scope':'Exact V30 rev1 archive uses sequential_v30 controller identity; affirmative synchronous proof.'}

def compact_base_evidence(old,directory,job,plan,base,tools):
 """Retain the original audit; replay its exact wire digest in a private reader."""
 archive=plan['archives']['v30_rev1']['sha256'];projected=projected_plan(plan)
 projected_job={**job,'arm':'v26'}
 raw=old.agent_evidence(directory,projected_job,projected,base)
 original=base.evidence
 try:
  base.evidence=tools.compact_payload_module(original,archive_sha256=archive)
  audit=old.agent_evidence(directory,projected_job,projected,base)
 finally:base.evidence=original
 audit['raw_before_v30_compact_wire_audit']=raw
 audit['v30_compact_wire_policy']={'archive_sha256':archive,'payload_separators':[',',':'],
  'source_pinned_private_readers':True,'original_audit_retained':True,
  'recipe_fact_and_request_hash_rules_unchanged':True}
 return audit

def compact_bounded_evidence(audit,work,tools,archive_sha256):
 source=HERE/'audit_v28_integrity.py'
 raw=load_module('_v30_raw_bounded_prose_audit',source).supplement_frozen_audit(audit,work)
 reader=tools.compact_payload_module(source,archive_sha256=archive_sha256)
 revised=reader.supplement_frozen_audit(audit,work)
 revised['raw_before_v30_compact_bounded_prose_audit']={
  'research_audit':raw['research_audit'],'v28_bounded_prose_audit':raw['v28_bounded_prose_audit'],
  'research_evidence_integrity':raw['checks'].get('research_evidence_integrity')}
 return revised

def agent_evidence(directory,job,plan,base):
 require(job['arm']=='v30_rev1','Unknown audited arm')
 old=legacy();tools=load_module('_v30_exact_tools_audit',HERE/'audit_v30_tools.py')
 audit=compact_base_evidence(old,directory,job,plan,base,tools)
 work=base.safe_work(audit['report'],directory/'task');ensemble=modern().audit_module()
 raw=ensemble.audit_run(work)
 additional=tools.audit_ensembles(work,archive_sha256=plan['archives']['v30_rev1']['sha256'],raw_audit=raw)
 audit=ensemble.supplement_frozen_audit(audit,additional);audit['ensemble_audit']=additional
 audit['checks']['ensemble_evidence_integrity']=additional['integrity']['passed'] is True
 audit['raw_legacy_asynchronous_check']=audit['checks'].pop('asynchronous_execution',None)
 sequential=synchronous_audit(work,audit['report'],read(work/'config.json'))
 audit['sequential_audit']=sequential;audit['checks']['synchronous_sequential_execution']=sequential['passed']
 audit=compact_bounded_evidence(audit,work,tools,plan['archives']['v30_rev1']['sha256'])
 tool_audit=tools.audit_run(work);audit['v30_tools_audit']=tool_audit
 audit['checks']['tool_trace_integrity']=tool_audit['integrity']['passed'] is True
 trials=base.optional_json(work/'trials.json',[]);events=base.legacy.jsonl(work/'llm_events.jsonl')
 treatment=old.treatment_audit(trials,events,audit['llm_audit']);audit['llm_treatment_audit']=treatment
 audit['activity'].update(actual_llm_treatment=treatment,trained_llm_treatment_received=treatment['passed'],
  ensemble_audit=additional,tool_audit=tool_audit,arm_mode=ARM_MODE['v30_rev1'])
 return audit

def completed(protocol,plan,base):
 outcomes=base.completed(protocol,plan)
 for saved in outcomes.values():require(saved['receipt']['archive']==plan['archives']['v30_rev1'],'Completed release differs')
 return outcomes

def executor():
 module=legacy();module.__file__=str(Path(__file__).resolve());module.ARMS=ARMS
 module.verify=verify;module.environment=environment;module.agent_evidence=agent_evidence
 module.selected_archive=lambda plan,arm:plan['archives'][arm]
 module.completed=completed;module.evaluate=evaluate
 return module

def run(args):
 plan,_=verify(args.protocol);assert_process_namespace(plan)
 require(predecessor_ready(plan),'Predecessor still active; new model start forbidden')
 require((args.protocol.parent/'queue_attempt_started.json').is_file(),'No authorized one-shot queue attempt')
 return executor().run(args)

def suite(args):
 require(not args.resume,'Automatic resume/retry is forbidden')
 plan,_=verify(args.protocol);assert_process_namespace(plan)
 require(predecessor_ready(plan),'Predecessor still active; new suite forbidden')
 require((args.protocol.parent/'queue_attempt_started.json').is_file(),'No authorized one-shot queue attempt')
 return executor().suite(args)

def provider_probe(path,plan,credentials_path,*,now=None):
 probe=read(path)
 require(probe.get('passed') is True,'Successful fresh exact-wire provider probe required')
 require(all(probe.get(k)==v for k,v in plan['provider'].items()) and probe.get('response_model')==plan['provider']['model'],'Provider probe route/model differs')
 require(probe.get('probe_source_sha256')==PROBE_SOURCE_SHA==sha(HERE/'probe_v30_provider.py'),'Provider probe source differs')
 require(probe.get('credential_envmap_sha256')==sha(credentials_path),'Probe credential envmap differs')
 expected={'candidate_sha256':CANDIDATE_SHA,'wire_limit_parameter':'max_completion_tokens','wire_limit':8192,
  'provider_source_sha256':'2c28536e2e3dc0caf6844269236ee90884237c37bbaefef475b4b9b0f315d994',
  'timeout_seconds':120.,'sdk_max_retries':0,'benchmark_rows_sent':False,'credentials_saved':False,'attempts':1}
 require(all(type(probe.get(k)) is type(v) and probe.get(k)==v for k,v in expected.items()),'Probe wire contract/scope differs')
 ended=datetime.fromisoformat(probe.get('completed_utc',''));require(ended.tzinfo is not None,'Probe timestamp has no zone')
 age=(datetime.now(timezone.utc).timestamp() if now is None else now)-ended.timestamp()
 require(-60.<=age<=3600.,'Probe is stale or future dated')
 return {'path':str(Path(path).resolve()),'sha256':sha(path),'completed_utc':probe['completed_utc'],
  'credential_envmap_sha256':probe['credential_envmap_sha256'],'candidate_sha256':CANDIDATE_SHA,'passed':True}

def queue(args):
 import fcntl
 root=args.protocol.resolve().parent
 with (root/'.queue.lock').open('a') as lease:
  fcntl.flock(lease.fileno(),fcntl.LOCK_EX)
  plan,base=verify(args.protocol);assert_process_namespace(plan);old=legacy();record=read(root/'queued_launch.json')
  require(record.get('process')==old.process_identity(os.getpid()) and record.get('plan_sha256')==sha(args.protocol)
   and record.get('runner_sha256')==sha(__file__),'Only the registered queue process may execute')
  require(not any((root/name).exists() for name in ('queue_wait_started.json','queue_attempt_started.json','queue_failed.json','queue_completed.json')),'Queue already attempted; no retry')
  env={}
  try:
   base.write_new(root/'queue_wait_started.json',{'plan_sha256':sha(args.protocol),'process':old.process_identity(os.getpid()),
    'created_utc':base.legacy.utc(),'predecessor_terminal_receipts_required':12,'model_fits_started':0,'provider_calls':0,'outer_labels_read':False})
   while not predecessor_ready(plan,verify_artifacts=False):time.sleep(30)
   require(predecessor_ready(plan),'Predecessor barrier incomplete')
   verify(args.protocol,full_runtime=True);old.resource_preflight()
   env=old.credential_environment(args.credentials_env_file)
   require(old.public_provider_identity(env)==plan['provider'],'Provider identity differs before launch')
   probe_path=root/'preflight/provider.json';probe_path.parent.mkdir(exist_ok=False)
   base.write_new(root/'provider_probe_started.json',{'plan_sha256':sha(args.protocol),'prior12_terminal_and_processes_exited':True,
    'created_utc':base.legacy.utc(),'probe_source_sha256':PROBE_SOURCE_SHA,'attempts':1,'automatic_retry':False})
   with (root/'preflight/provider.log').open('x') as log:
    result=subprocess.run([sys.executable,str(HERE/'probe_v30_provider.py'),'--candidate',plan['archives']['v30_rev1']['path'],
     '--credentials-env-file',str(args.credentials_env_file.resolve()),'--output',str(probe_path)],cwd=ROOT,env=env,
     stdout=log,stderr=subprocess.STDOUT,timeout=150)
   require(result.returncode==0,'Exact-wire provider probe failed; no study attempt created')
   probe=provider_probe(probe_path,plan,args.credentials_env_file)
   require(predecessor_ready(plan),'Predecessor process state changed before suite')
   base.write_new(root/'queue_attempt_started.json',{'plan_sha256':sha(args.protocol),'process':old.process_identity(os.getpid()),
    'created_utc':base.legacy.utc(),'prior12_terminal':True,'outer_labels_read':False,'automatic_retry':False,'provider_probe':probe})
   command=[sys.executable,str(Path(__file__).resolve()),'suite','--protocol',str(args.protocol.resolve()),'--phase','all']
   process=subprocess.Popen(command,cwd=ROOT,env=env,start_new_session=True,stdin=subprocess.DEVNULL)
   base.write_new(root/'detached_launch_000.json',{'process':old.process_identity(process.pid),'plan_sha256':sha(args.protocol),
    'runner_sha256':sha(__file__),'phase':'all','started_utc':base.legacy.utc(),'resume':False,'credentials_saved':False,'provider_probe':probe})
   code=process.wait()
   require((root/'all_phase_completed.json').is_file() and (root/'comparison.json').is_file(),'Suite exited incomplete; no retry')
   base.write_new(root/'queue_completed.json',{'plan_sha256':sha(args.protocol),'suite_returncode':code,
    'comparison_sha256':sha(root/'comparison.json'),'completed_utc':base.legacy.utc(),'automatic_retry':False})
   return code
  except Exception as exc:
   cause=base.safe_error(exc)
   if env.get('OPENAI_API_KEY'):cause=base.legacy.redactor([env['OPENAI_API_KEY']])(cause)
   base.write_new(root/'queue_failed.json',{'plan_sha256':sha(args.protocol),'error_type':type(exc).__name__,
    'cause':cause,'automatic_retry':False,'requires_manual_inspection':True})
   raise RuntimeError('V30 rev1 queue failed; inspect immutable metadata; no retry') from None

def launch(args):
 import fcntl
 plan,base=verify(args.protocol);old=legacy()
 env=old.credential_environment(args.credentials_env_file)
 require(old.public_provider_identity(env)==plan['provider'],'Credential envmap differs; no process created')
 assert_process_namespace(plan);root=args.protocol.resolve().parent
 with (root/'.queue_start.lock').open('a') as lease:
  fcntl.flock(lease.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
  require(not any((root/name).exists() for name in ('queued_launch.json','queue_launch_intent.json','all_phase_started.json','evaluation_started.json')),'Already launched or unresolved intent; no retry')
  with (root/'.queue.lock').open('a') as worker_lease:
   fcntl.flock(worker_lease.fileno(),fcntl.LOCK_EX)
   base.write_new(root/'queue_launch_intent.json',{'plan_sha256':sha(args.protocol),'runner_sha256':sha(__file__),
    'created_utc':base.legacy.utc(),'automatic_retry':False})
   command=[sys.executable,str(Path(__file__).resolve()),'queue','--protocol',str(args.protocol.resolve()),
    '--credentials-env-file',str(args.credentials_env_file.resolve())]
   with (root/'queue.log').open('xb') as log:
    process=subprocess.Popen(command,cwd=ROOT,start_new_session=True,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
   base.write_new(root/'queued_launch.json',{'plan_sha256':sha(args.protocol),'runner_sha256':sha(__file__),
    'process':old.process_identity(process.pid),'predecessor_plan_sha256':PRIOR_PLAN_SHA,'created_utc':base.legacy.utc(),
    'credentials_saved':False,'outer_labels_read':False,'automatic_retry':False})
 print(json.dumps({'queued':True,'pid':process.pid,'attempts':4,'waits_for_predecessor':12,'evaluation_after_total':16}))
 return 0

def require_combined_barrier(protocol,plan,base):
 require(predecessor_ready(plan),'Predecessor twelve-terminal/process barrier incomplete')
 outcomes=completed(protocol,plan,base)
 require(set(outcomes)=={'v30_rev1/'+name for name in CASES} and len(outcomes)==4,'All four new terminal receipts required')
 return outcomes

def load_control_comparison(plan):
 protocol=Path(plan['predecessor']['protocol']);root=protocol.parent
 result=read(root/'comparison.json')
 require(result.get('plan_sha256')==PRIOR_PLAN_SHA and result.get('attempt_count')==12
  and result.get('all_twelve_terminal_before_outer_read') is True,'Historical comparison identity differs')
 require(len(result['cases'])==4 and {row['case'] for row in result['cases']}==set(CASES),'Historical task set differs')
 old,prior,base=predecessor(protocol);saved=old.completed(protocol,prior,base)
 require(result.get('settings')==SETTINGS and result.get('archive_sha256')=={a:item['sha256'] for a,item in prior['archives'].items()},'Historical result settings/releases differ')
 require(set(saved)=={a+'/'+c for a in ('v22','v28','v29') for c in CASES},'Historical receipt set differs')
 marker=read(root/'evaluation_started.json')
 require(marker['plan_sha256']==PRIOR_PLAN_SHA and marker['receipt_sha256']=={k:v['receipt_sha256'] for k,v in saved.items()},'Historical evaluator receipt binding differs')
 for row in result['cases']:
  require(set(row['arms'])=={'v22','v28','v29'},'Historical result arm set differs')
  require(row['metric']==prior['cases'][row['case']]['metadata']['metric'],'Historical task metric differs')
  for arm,value in row['arms'].items():
   reference=saved[arm+'/'+row['case']]
   require(value['receipt_sha256']==reference['receipt_sha256'] and value['prediction_sha256']==reference['receipt']['prediction_sha256'],'Historical result/prediction binding differs')
   validate_control_status(value,reference,row['metric'],old.legacy())
 return result,{'available':True,'integrity_passed':True,'path':str(root/'comparison.json'),'sha256':sha(root/'comparison.json'),
  'evaluation_marker_sha256':sha(root/'evaluation_started.json'),'reused_arms':list(CONTROL_ARMS),'new_control_fits':0,'nonconcurrent':True}

def validate_control_status(value,saved,metric,old):
 """No retrospective healing of technical/treatment FAIL in historical arms."""
 receipt,evidence=saved['receipt'],saved['evidence']
 allowed=old.diagnostic_scoring_allowed(receipt,evidence)
 metrics=value.get('outer_metrics',{})
 require(isinstance(metrics,dict) and all(type(v) in (int,float) and math.isfinite(v) for v in metrics.values()),'Invalid historical metrics')
 require(not metrics or allowed,'Historical diagnostic metrics lack a trained structural publication')
 passed=receipt['passed'] and value.get('error') is None and metric in metrics
 qualified=passed and (evidence.get('activity') or {}).get('actual_llm_treatment',{}).get('passed') is True
 status=('qualified_live_llm' if qualified else 'diagnostic_unqualified') if metrics else 'unavailable'
 require(value.get('passed_pre_outer')==receipt['passed'] and value.get('passed')==passed
  and value.get('metrics_status')==status and value.get('diagnostic_scoring_allowed')==allowed,
  'Historical technical/treatment qualification contradicts immutable receipt; no healing permitted')

def selection(rows):
 require(len(rows)==4 and {row['case'] for row in rows}==set(CASES),'All four tasks required')
 eligible={arm:all(row['arms'][arm].get('metrics_status')=='qualified_live_llm' for row in rows) for arm in COMPARISON_ARMS}
 means={}
 for arm in COMPARISON_ARMS:
  gains=[row['normalized_error_gain_vs_v22'][arm] for row in rows]
  means[arm]=sum(g['gain'] for g in gains)/4 if all(g['available'] for g in gains) else None
 positive={arm:means[arm] for arm in ('v28','v30_rev1') if eligible['v22'] and eligible[arm] and means[arm] is not None and means[arm]>1e-12}
 maximum=max(positive.values(),default=None)
 winners=[arm for arm in ('v28','v30_rev1') if arm in positive and abs(positive[arm]-maximum)<=1e-12]
 return {'eligible':eligible,'mean_normalized_error_gain_vs_v22':means,'global_winners':winners,
  'recommended_arm':winners[0] if winners else 'v22' if eligible['v22'] else None,
  'per_dataset_routing':False,'causal_gain_claimed':False,'controls_nonconcurrent':True}

def evaluate(args):
 plan,base=verify(args.protocol,full_runtime=True);outcomes=require_combined_barrier(args.protocol,plan,base)
 root=args.protocol.resolve().parent
 base.write_new(root/'evaluation_started.json',{'plan_sha256':sha(args.protocol),'created_utc':base.legacy.utc(),
  'predecessor_plan_sha256':PRIOR_PLAN_SHA,'all_sixteen_terminal_before_new_outer_read':True,
  'receipt_sha256':{key:value['receipt_sha256'] for key,value in outcomes.items()}})
 # No predecessor comparison, evaluator array or outer quality is opened above this point.
 try:control,binding=load_control_comparison(plan)
 except Exception as exc:
  control=None;binding={'available':False,'integrity_passed':False,'reason':'historical_comparison_integrity_failure','cause':base.safe_error(exc)}
 import numpy as np
 import pandas as pd
 controls={row['case']:row for row in control['cases']} if control else {};rows=[];old=legacy()
 for name in CASES:
  case=plan['cases'][name];meta=case['metadata'];saved=outcomes['v30_rev1/'+name];receipt,evidence=saved['receipt'],saved['evidence']
  result={'passed_pre_outer':receipt['passed'],'outer_metrics':{},'error':None,'failure':receipt['error'],
   'failed_checks':[k for k,v in receipt['checks'].items() if not v],'activity':evidence.get('activity'),
   'ensemble_audit':evidence.get('ensemble_audit'),'trial_failures':evidence.get('trial_failures'),
   'resource_usage':receipt['resource_usage'],'receipt_sha256':saved['receipt_sha256'],'prediction_sha256':receipt['prediction_sha256'],
   'split':evidence.get('split'),'diagnostic_scoring_allowed':old.diagnostic_scoring_allowed(receipt,evidence)}
  if result['diagnostic_scoring_allowed']:
   try:
    require(sha(case['evaluator_path'])==case['evaluator_sha256'],'Sealed evaluator bytes changed')
    with np.load(case['evaluator_path'],allow_pickle=False) as labels:truth,ids=labels['y_true'],labels['row_ids'].astype(str)
    train=pd.read_csv(Path(case['path'])/'data/train.csv')
    pred,test,_,columns=base.scoring.prediction_frame(receipt['prediction_path'],case)
    require(np.array_equal(test[meta['id_columns'][0]].astype(str).to_numpy(),ids),'Evaluator row identities differ')
    result['outer_metrics']=base.scoring.metric_values(meta,truth,pred[columns].to_numpy(),train,test)
    require(all(math.isfinite(value) for value in result['outer_metrics'].values()),'Nonfinite metric')
   except Exception as exc:result['error']=base.safe_error(exc)
  result['passed']=receipt['passed'] and result['error'] is None and meta['metric'] in result['outer_metrics']
  qualified=result['passed'] and (evidence.get('activity') or {}).get('actual_llm_treatment',{}).get('passed') is True
  result['metrics_status']=('qualified_live_llm' if qualified else 'diagnostic_unqualified') if result['outer_metrics'] else 'unavailable'
  arms={'v30_rev1':result}
  for arm in CONTROL_ARMS:arms[arm]=copy.deepcopy(controls[name]['arms'][arm]) if name in controls else {
   'passed':False,'outer_metrics':{},'metrics_status':'unavailable','error':binding['reason']}
  def gain(left,right):
   values=[{'passed':meta['metric'] in arms[a]['outer_metrics'],'outer_metrics':arms[a]['outer_metrics']} for a in (left,right)]
   value=old.normalized_gain(*values,meta['metric']);value['qualified_live_pair']=all(arms[a]['metrics_status']=='qualified_live_llm' for a in (left,right));return value
  rows.append({'case':name,'metric':meta['metric'],'scope':'previously_evaluated_diagnostic','arms':arms,
   'historical_controls_reused':name in controls,'normalized_error_gain_vs_v22':{a:gain(a,'v22') for a in COMPARISON_ARMS},
   'v30_rev1_normalized_error_gain_vs_v28':gain('v30_rev1','v28')})
 output={'schema_version':1,'purpose':PURPOSE,'plan_sha256':sha(args.protocol),'archive_sha256':CANDIDATE_SHA,
  'attempt_count':4,'control_fits_added':0,'all_sixteen_terminal_before_new_outer_read':True,'control_comparison':binding,
  'comparison_integrity_passed':binding['integrity_passed'],'cases':rows,'settings':SETTINGS,'limitations':LIMITATIONS,
  'passed_attempts':sum(row['arms']['v30_rev1']['passed'] for row in rows),'global_selection':selection(rows)}
 base.write_new(root/'comparison.json',output)
 print(json.dumps({'comparison':str(root/'comparison.json'),'passed_attempts':output['passed_attempts']}))
 return 0 if output['passed_attempts']==4 and binding['integrity_passed'] else 1

def main():
 parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
 for command in ('prepare','freeze'):
  item=sub.add_parser(command)
  for name in ('prior','candidate','output','runtime-seal'):item.add_argument('--'+name,type=Path,required=True)
  if command=='freeze':
   item.add_argument('--contracts',type=Path,required=True);item.add_argument('--credentials-env-file',type=Path,required=True)
 for command in ('verify','run','attempt','suite','launch','queue','evaluate'):
  item=sub.add_parser(command);item.add_argument('--protocol',type=Path,required=True)
  if command in ('launch','queue'):item.add_argument('--credentials-env-file',type=Path,required=True)
  if command in ('run','attempt'):
   item.add_argument('--arm',choices=ARMS,required=True);item.add_argument('--case',choices=CASES,required=True)
  if command=='suite':item.add_argument('--phase',choices=['all'],default='all');item.add_argument('--resume',action='store_true')
 args=parser.parse_args()
 if args.command=='verify':
  verify(args.protocol,full_runtime=True);print(json.dumps({'verified':True,'fits_started':False}));return 0
 if args.command=='attempt':return run(args)
 return globals()[args.command](args)

if __name__=='__main__':raise SystemExit(main())
