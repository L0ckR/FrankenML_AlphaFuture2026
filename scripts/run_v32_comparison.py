#!/usr/bin/env python3
"""Two immutable V32 hourly attempts on previously examined original tasks.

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
CANDIDATE_SHA='779ff0331b0be7cd4301501818828ced5ff5951d248d1c8f90463f9a2cbbf147'
PARTITION_PLAN_SHA='fac22f3420246563abe010152ada4a6acaf04ba409c9d72ba03e6bf542f14dc8'
V30_RUNNER_SHA='bb6253e38c758228643d81733309157f2f8ee91f36eb6426d7638e9b8538c703'
PARTITION_PROTOCOL=ROOT/'experiments/v30_rev1_hourly_20261024/comparison_hourly/comparison_plan.json'
PROBE_SOURCE_SHA='98acb2ce4d2985b294b71af65d8bf5e97b14c4bc6d2fc900354acc30b46ff058'
PURPOSE='v32_two_original_live_mimo_hourly_development_attempts_with_historical_v22_v28_controls'
CASES=('original_regression','original_classification_shift')
PRIOR_CASES=CASES+('sgemm_runtime','twenty_newsgroups_text')
ARMS=('v32',)
CONTROL_ARMS=('v22','v28')
COMPARISON_ARMS=CONTROL_ARMS+ARMS
SETTINGS={'seconds':3600,'threads':8,'memory_mb':24576,'seed':20261028,
 'policy':'portfolio','refit':True,'trial_seconds':720,'trials':10000,
 'secondary_fits':40000,'llm_max_calls':1000,'llm_max_tokens':16000000}
ARM_MODE={'v32':{'execution':'sync','budget_mode':'time'}}
LIMITATIONS=[
 'Two new V32 attempts use four immutable original-task V22/V28 attempts from the V29 series as historical controls; no control fits are added. Controls and treatment are nonconcurrent, so host/provider latency and version order confound release differences.',
 'The V29/V30 and manual outer results were already read before this design. Both tasks are exposed development diagnostics, not blinded/fresh holdouts, SOTA evidence or Boosters points. No external targets or prediction values are read during the two new attempts.',
 'Both new constructors must reproduce the exact V30 primary/validation/confirmation/excluded partitions. Historical V22/V28 inner policies remain their original policies; outer rows are shared. This is not causal isolation of a single architecture or tool change.',
 'Each attempt has a 3600-second wall ceiling including preparation, LLM, models, final review/refit/prediction, 8 logical CPUs and 24576 MiB aggregate sampled RSS; two disjoint 8-CPU pools run the two tasks concurrently. The hour is a ceiling.',
 'Exact V32 sequential/time/portfolio requests 10000 primary/40000 secondary/1000 API/16M output emergency caps and 720-second trial ceilings, 65536 reference context tokens and 8192 reply reserve. No attempt retry/resume, offline fallback or forced TabM/ensemble/code generation.',
 'The original sealed CPU-torch runtime is reused unchanged. No packages are installed or downloaded during constructor/fit; excluded mutable bytecode is not a complete runtime-bit freeze.',
 'A single data-free live MiMo preflight binds the exact candidate provider source, 8192 reply limit, 120-second absolute timeout, zero SDK retries and 150-second process watchdog. Live calls, trained hypotheses, subsequent feedback and selected ancestry are distinct outcomes.',
 'Raw legacy audits are retained. Exact new source-bound supplements may explain only independently verified normalization and tool provenance; missing repair/source/split evidence remains FAIL. Structurally valid diagnostic metrics never imply qualification.',
 'Selection covers only these two original tasks: retain eligible historical V28 unless V32 is qualified on both, nonworse on both and better on at least one using the declared original metrics. No four-task global winner or per-dataset routing is claimed.',
 'The requested regression target 0.30 has unresolved units/normalization. Original RMSE is retained without rescaling; F1 target 0.68 is recorded as an aspirational diagnostic threshold, not a promised result.'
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
 return load_module('_v32_private_v29_helpers',path)
def legacy():return modern().legacy()
def predecessor(protocol,*,full_runtime=False):
 protocol=Path(protocol).resolve()
 require(sha(protocol)==PRIOR_PLAN_SHA,'Predecessor is not the exact frozen V29 protocol')
 old=modern();plan,base=old.verify(protocol,full_runtime=full_runtime)
 require(plan['attempt_count']==12 and plan['settings']==SETTINGS and tuple(plan['cases']) and set(plan['cases'])==set(PRIOR_CASES),'Predecessor design differs')
 return old,plan,base

def adapted():
 module=modern();module.ARMS=ARMS;module.CASES=CASES;module.ARM_MODE=copy.deepcopy(ARM_MODE)
 return module

def environment(plan,directory,arm,*,provider_env=None,constructor=False):
 require(arm in ARMS,'Unknown V32 arm')
 return adapted().environment(plan,directory,arm,provider_env=provider_env,constructor=constructor)

def schedule():
 return [{'arm':'v32','case':name,'batch':i//2,'seed':SETTINGS['seed'],
          'cpus':list(range((i%2)*8,(i%2+1)*8))} for i,name in enumerate(CASES)]

def archive_record(path):
 path=Path(path).resolve();require(len(CANDIDATE_SHA)==64 and all(c in '0123456789abcdef' for c in CANDIDATE_SHA),'V32 candidate SHA is not finalized; freeze/launch forbidden')
 require(sha(path)==CANDIDATE_SHA,'Not the exact approved V32 ZIP')
 files=legacy().archive_files(path)
 require(all(name.endswith('.py') for name in files),'V32 must be the flat Python-only release')
 require(not {'frankenml_async.py','frankenml_harness.py'} & files.keys(),'Excluded architecture packaged')
 require({'frankenml_sequential.py','frankenml_tabm.py','frankenml_llm_recovery.py','frankenml_transfer_tools.py'}<=files.keys(),'Missing sequential/TabM/request-policy source')
 return {'path':str(path),'sha256':CANDIDATE_SHA,'source_files':{name:hashlib.sha256(data).hexdigest() for name,data in files.items()}}

def partition_reference(path=PARTITION_PROTOCOL):
 path=Path(path).resolve();require(sha(path)==PARTITION_PLAN_SHA,'Exact V30 partition protocol required')
 prior=read(path);contracts={}
 for name in CASES:
  item=prior['contracts']['v30_rev1'][name]
  require(sha(item['path'])==item['sha256'],'Frozen V30 constructor changed')
  common=read(item['path'])['common_split']
  require(sha(common['path'])==common['sha256'],'Frozen V30 partition changed')
  contracts[name]=copy.deepcopy(common)
 return {'protocol':str(path),'plan_sha256':PARTITION_PLAN_SHA,'contracts':contracts}

def constructor_contracts(path,archives,cases,prior,reference=None):
 contracts=adapted().constructor_contracts(path,archives,cases,prior)
 reference=partition_reference() if reference is None else reference
 require(reference==partition_reference(reference['protocol']),'Partition reference seal changed')
 for name in CASES:
  new=read(contracts['v32'][name]['path'])['common_split'];old=reference['contracts'][name]
  require(new['engine_split_hash']==old['engine_split_hash'],'V32 must reproduce the V30 inner partition hash')
  left,right=read(new['path']),read(old['path'])
  require(all(left[k]==right[k] for k in ('train_indices','valid_indices','confirmation_indices','excluded_indices')),
   'V32 constructor changed a locked V30 partition')
 return contracts

def _constructor_limits():
 os.sched_setaffinity(0,{0});os.nice(19)

def prepare(args):
 old,prior,base=predecessor(args.prior)
 runtime=old.runtime_identity(args.runtime_seal,base,full=True)
 require(runtime==prior['runtime_seal'],'Reuse the exact predecessor runtime seal; no reseal')
 archives={'v32':archive_record(args.candidate)}
 output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
 base.write_new(output/'started.json',{'predecessor_plan_sha256':PRIOR_PLAN_SHA,'archives':archives,'runtime_seal':runtime,
  'settings':SETTINGS,'models_fitted':0,'provider_calls':0,'outer_labels_read':False,'predecessor_outer_results_read_for_design':True,
  'partition_reference':partition_reference()})
 source=output/'source'/'v32';source.mkdir(parents=True)
 for name,data in old.legacy().archive_files(archives['v32']['path']).items():(source/name).write_bytes(data)
 contracts={'v32':{}}
 for name in CASES:
  archive=archives['v32']
  request={'source':str(source),'source_files':archive['source_files'],'case':name,'arm':'v32',
   'case_directory':prior['cases'][name]['path'],'seed':SETTINGS['seed'],'archive_sha256':CANDIDATE_SHA,
   'input_sha256':prior['cases'][name]['input_sha256'],'probe':str(output/'probes'/'v32'/name),
   'output':str(output/'contracts'/'v32'/name)}
  path=output/('v32__'+name+'.request.json');base.write_new(path,request)
  env=environment({'provider':prior['provider']},output/'v32'/name,'v32',constructor=True)
  env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
  with path.with_suffix('.log').open('x') as stream:
   result=subprocess.run([sys.executable,str(HERE/'prepare_v26_constructor.py'),'--request',str(path)],env=env,
    cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=240,preexec_fn=_constructor_limits)
  require(result.returncode==0,'Constructor failed; retain immutable log '+str(path))
  report=Path(request['output'])/'constructor.json';contracts['v32'][name]={'path':str(report),'sha256':sha(report)}
 base.write_new(output/'contracts.json',contracts)
 constructor_contracts(output/'contracts.json',archives,prior['cases'],prior)
 print(json.dumps({'contracts':str(output/'contracts.json'),'sha256':sha(output/'contracts.json'),'fits':0,'api':0}))
 return 0

def arm_context():return {'v32':copy.deepcopy(legacy().ARM_CONTEXT['v26'])}
def dependencies(prior):
 result=dict(prior['dependency_sha256'])
 for name in ('run_v32_comparison.py','test_v32_comparison.py','audit_v32_tools.py','test_v32_tools.py','test_v32_cache_audit.py','test_v32_capacity_audit.py',
              'run_v30_comparison.py','audit_v30_tools.py','test_v30_tools.py','probe_v30_provider.py','test_v30_probe.py'):
  path=HERE/name;require(path.is_file(),'Missing sealed dependency '+str(path));result[str(path.resolve())]=sha(path)
 require(sha(HERE/'run_v30_comparison.py')==V30_RUNNER_SHA,'Frozen V30 runner changed')
 require(sha(HERE/'probe_v30_provider.py')==PROBE_SOURCE_SHA,'Frozen provider probe helper changed')
 return result

def design():
 return {'schema_version':1,'purpose':PURPOSE,'settings':SETTINGS,'schedule':schedule(),'attempt_count':2,
  'concurrency':2,'outer_read_barrier':{'current':2},'no_retry':True,'model_fallback':False,
  'credentials_saved':False,'selected_llm_weight_required':False,'ensemble_use_required':False,
  'generated_code_required':False,'tabm_use_required':False,'control_fits_requested':0,
  'historical_control_arms':list(CONTROL_ARMS),'controls_nonconcurrent':True,'predecessor_outer_results_read_for_design':True,
  'exposure_status':{name:'previously_evaluated_development_diagnostic' for name in CASES},
  'global_selection_rule':'two_original_tasks_only; retain_qualified_v28_unless_v32_qualified_both_nonworse_both_positive_at_least_one; no_four_task_claim',
  'targets':{'regression':{'requested_value':0.30,'scale_status':'unresolved','metric_rescaled':False},
   'classification':{'requested_macro_f1':0.68,'attainment_promised':False}},
  'arm_mode':ARM_MODE,'arm_context':arm_context(),'limitations':LIMITATIONS}

def freeze(args):
 old,prior,base=predecessor(args.prior,full_runtime=True)
 require(not args.output.exists(),'New immutable protocol directory required')
 archives={'v32':archive_record(args.candidate)}
 contracts=constructor_contracts(args.contracts,archives,prior['cases'],prior)
 preparation_path=args.contracts.parent/'started.json';preparation=read(preparation_path)
 runtime=old.runtime_identity(args.runtime_seal,base,full=True)
 require(runtime==prior['runtime_seal']==preparation['runtime_seal'],'Shared original runtime seal differs')
 require(preparation['archives']==archives and preparation['predecessor_plan_sha256']==PRIOR_PLAN_SHA
  and preparation['partition_reference']==partition_reference() and preparation['predecessor_outer_results_read_for_design'] is True,'Preparation identity differs')
 provider=old.legacy().public_provider_identity(old.legacy().credential_environment(args.credentials_env_file))
 require(provider==prior['provider'],'Provider differs from the current V29 study')
 namespace=old.namespace_identity();old.assert_process_namespace({'host_namespace':namespace})
 require(namespace==prior['host_namespace'],'Predecessor host boot/namespace differs; no cross-boot continuation')
 plan={**design(),'archives':archives,'cases':{c:copy.deepcopy(prior['cases'][c]) for c in CASES},'provider':provider,
  'partition_reference':partition_reference(),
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
 require(all(plan.get(k)==v for k,v in design().items()),'Frozen V32 design differs')
 require(plan['predecessor']=={'protocol':str(Path(plan['predecessor']['protocol']).resolve()),'plan_sha256':PRIOR_PLAN_SHA,
  'runner':str(HERE/'run_v29_comparison.py'),'runner_sha256':PRIOR_RUNNER_SHA,'attempt_count':12},'Predecessor binding differs')
 require(plan['dependency_sha256']==dependencies(prior),'Frozen dependency changed')
 require(plan['cases']=={c:prior['cases'][c] for c in CASES} and plan['provider']==prior['provider'] and plan['cpu_pools']==prior['cpu_pools']
  and plan['requested_caps']==prior['requested_caps'],'Shared public data/provider/resources differ')
 require(plan['runtime_seal']==prior['runtime_seal'] and old.runtime_identity(plan['runtime_seal']['path'],base,full=False)==plan['runtime_seal'],'Shared runtime changed')
 require(plan['runtime_reuse']=={'resealed':False,'source_archive_sha256':prior['archives']['v29']['sha256'],
  'new_execution_archive_sha256':CANDIDATE_SHA},'Runtime reuse provenance differs')
 require(plan['host_namespace']==prior['host_namespace'],'Frozen host identity differs')
 require(plan['archives']=={'v32':archive_record(plan['archives']['v32']['path'])},'New release inventory differs')
 require(sha(plan['contracts_path'])==plan['contracts_sha256'] and constructor_contracts(plan['contracts_path'],
  plan['archives'],plan['cases'],prior,plan['partition_reference'])==plan['contracts'],'Constructor seal changed')
 require(sha(plan['preparation_path'])==plan['preparation_sha256'],'Preparation seal changed')
 preparation=read(plan['preparation_path'])
 require(preparation['archives']==plan['archives'] and preparation['runtime_seal']==plan['runtime_seal']
  and preparation['predecessor_plan_sha256']==PRIOR_PLAN_SHA and preparation['partition_reference']==plan['partition_reference']
  and preparation['predecessor_outer_results_read_for_design'] is True,'Preparation provenance changed')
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

def partition_reference_ready(plan):
 """Retirement check for V30 processes/receipts; no metric or prediction parsing."""
 reference=plan['partition_reference'];require(reference==partition_reference(reference['protocol']),'Partition reference changed')
 root=Path(reference['protocol']).parent;prior=read(reference['protocol']);old=legacy()
 require(prior['host_namespace']==plan['host_namespace'],'V30 registered host differs')
 registry=[read(p) for p in root.glob('detached_launch_*.json')]
 registry += [read(p) for p in (root/'launch_records').glob('*.json') if '.intent.' not in p.name]
 queued=root/'queued_launch.json'
 if queued.is_file():registry.append(read(queued))
 require(bool(registry),'V30 process registry missing')
 for row in registry:
  require(row.get('plan_sha256')==PARTITION_PLAN_SHA,'V30 registry plan differs')
  identity=row.get('process',{})
  require(type(identity.get('pid')) is int and identity['pid']>0 and
   isinstance(identity.get('start_ticks'),str) and identity['start_ticks'].isdigit(),'V30 process identity missing')
 if any(old.active_process(row) for row in registry):return False
 done=read(root/'all_phase_completed.json')
 require(done.get('all_phase_attempts_completed') is True and done.get('attempt_count')==4,'V30 completed marker missing')
 for job in prior['schedule']:
  receipt=read(root/'runs'/job['arm']/job['case']/'harness_receipt.json')
  require(receipt.get('completed') is True and receipt.get('plan_sha256')==PARTITION_PLAN_SHA
   and receipt.get('job')==job,'V30 terminal receipt missing or changed')
 return True


def projected_plan(plan):
 result=copy.deepcopy(plan);result['archives']={'v26':plan['archives']['v32']}
 result['contracts']={'v26':plan['contracts']['v32']};result['arm_context']={'v26':legacy().ARM_CONTEXT['v26']}
 return result

def synchronous_audit(work,report,config):
 summary=read(work/'sequential_search.json') if (work/'sequential_search.json').is_file() else {}
 required={'architecture':'sequential_v32','execution':'sync','concurrent_planning':False}
 checks={'effective_sync':config.get('llm_execution')=='sync','report_architecture':report.get('architecture')=='sequential_v32',
  'harness_disabled':report.get('harness')=={'execution':'sync','enabled':False},
  'controller_completed':all(summary.get(k)==v for k,v in required.items()) and bool(summary.get('stop_reason')),
  'report_controller_identity':all((report.get('sequential_search') or {}).get(k)==summary.get(k) for k in (*required,'stop_reason','phase_counts')),
  'no_async_harness_artifacts':not any((work/name).exists() for name in ('harness_events.jsonl','harness_state.json'))}
 return {'passed':all(checks.values()),'checks':checks,'summary':summary,'scope':'Exact V32 archive uses sequential_v32 controller identity; affirmative synchronous proof.'}

def compact_base_evidence(old,directory,job,plan,base,tools):
 """Retain the original audit; replay its exact wire digest in a private reader."""
 archive=plan['archives']['v32']['sha256'];projected=projected_plan(plan)
 projected_job={**job,'arm':'v26'}
 raw=old.agent_evidence(directory,projected_job,projected,base)
 original=base.evidence
 try:
  base.evidence=tools.compact_payload_module(original,archive_sha256=archive)
  audit=old.agent_evidence(directory,projected_job,projected,base)
 finally:base.evidence=original
 audit['raw_before_v32_compact_wire_audit']=raw
 audit['v32_compact_wire_policy']={'archive_sha256':archive,'payload_separators':[',',':'],
  'source_pinned_private_readers':True,'original_audit_retained':True,
  'recipe_fact_and_request_hash_rules_unchanged':True}
 return audit

def compact_bounded_evidence(audit,work,tools,archive_sha256):
 source=HERE/'audit_v28_integrity.py'
 raw=load_module('_v32_raw_bounded_prose_audit',source).supplement_frozen_audit(audit,work)
 reader=tools.compact_payload_module(source,archive_sha256=archive_sha256)
 revised=reader.supplement_frozen_audit(audit,work)
 revised['raw_before_v32_compact_bounded_prose_audit']={
  'research_audit':raw['research_audit'],'v28_bounded_prose_audit':raw['v28_bounded_prose_audit'],
  'research_evidence_integrity':raw['checks'].get('research_evidence_integrity')}
 return revised

def live_wire_audit(events,usage,expected_model):
 """Exact requested/returned model proof; synthetic success is never live."""
 requests=[row for row in events if row.get('event')=='request']
 responses=[row for row in events if row.get('event')=='response']
 successful=[row for row in responses if row.get('status')=='ok']
 identities={(row.get('call'),row.get('request_sha256')) for row in requests
  if type(row.get('call')) is int and isinstance(row.get('request_sha256'),str)
  and len(row['request_sha256'])==64}
 observed=usage.get('response_models_observed')
 checks={'requested_model_is_mimo':expected_model=='mimo-v2.6-flash',
  'requests_present':bool(requests),
  'all_requests_exact_model':all(row.get('model_requested')==expected_model for row in requests),
  'successful_response_present':bool(successful),
  'successes_match_requested_wire':all((row.get('call'),row.get('request_sha256')) in identities
   and row.get('model_requested')==expected_model and row.get('response_model')==expected_model
   and isinstance(row.get('response'),str) and bool(row['response']) for row in successful),
  'no_other_response_model':all(row.get('response_model') in (None,expected_model) for row in responses),
  'usage_requested_model':usage.get('requested_model')==expected_model and usage.get('model_requested')==expected_model,
  'usage_observed_model':observed==[expected_model] and usage.get('response_model')==expected_model}
 return {'passed':all(checks.values()),'checks':checks,'expected_model':expected_model,
  'request_count':len(requests),'successful_response_count':len(successful),
  'scope':'Exact request/response and summary identity; credentials remain private; transport preflight separately sealed.'}

def agent_evidence(directory,job,plan,base):
 require(job['arm']=='v32','Unknown audited arm')
 old=legacy();tools=load_module('_v32_exact_tools_audit',HERE/'audit_v32_tools.py')
 audit=compact_base_evidence(old,directory,job,plan,base,tools)
 work=base.safe_work(audit['report'],directory/'task');ensemble=modern().audit_module()
 raw=ensemble.audit_run(work)
 additional=tools.audit_ensembles(work,archive_sha256=plan['archives']['v32']['sha256'],raw_audit=raw)
 audit=ensemble.supplement_frozen_audit(audit,additional);audit['ensemble_audit']=additional
 audit['checks']['ensemble_evidence_integrity']=additional['integrity']['passed'] is True
 audit['raw_legacy_asynchronous_check']=audit['checks'].pop('asynchronous_execution',None)
 sequential=synchronous_audit(work,audit['report'],read(work/'config.json'))
 audit['sequential_audit']=sequential;audit['checks']['synchronous_sequential_execution']=sequential['passed']
 audit=compact_bounded_evidence(audit,work,tools,plan['archives']['v32']['sha256'])
 tool_audit=tools.audit_run(work,archive_sha256=plan['archives']['v32']['sha256']);audit['v32_tools_audit']=tool_audit
 audit['checks']['tool_trace_integrity']=tool_audit['integrity']['passed'] is True
 audit=tools.supplement_research_audit(audit,work,archive_sha256=plan['archives']['v32']['sha256'])
 trials=base.optional_json(work/'trials.json',[]);events=base.legacy.jsonl(work/'llm_events.jsonl')
 wire=live_wire_audit(events,audit['activity']['llm_usage'],plan['provider']['model'])
 audit['live_provider_wire_audit']=wire;audit['checks']['exact_live_provider_wire']=wire['passed']
 treatment=old.treatment_audit(trials,events,audit['llm_audit'])
 treatment['gates']['exact_live_provider_wire']=wire['passed'];treatment['passed']=all(treatment['gates'].values())
 audit['llm_treatment_audit']=treatment
 audit['activity'].update(actual_llm_treatment=treatment,trained_llm_treatment_received=treatment['passed'],
  ensemble_audit=additional,tool_audit=tool_audit,arm_mode=ARM_MODE['v32'])
 return audit

def completed(protocol,plan,base):
 outcomes=base.completed(protocol,plan)
 for saved in outcomes.values():require(saved['receipt']['archive']==plan['archives']['v32'],'Completed release differs')
 return outcomes

def executor():
 module=legacy();module.__file__=str(Path(__file__).resolve());module.ARMS=ARMS;module.CASES=CASES
 module.verify=verify;module.environment=environment;module.agent_evidence=agent_evidence
 module.selected_archive=lambda plan,arm:plan['archives'][arm]
 module.completed=completed;module.evaluate=evaluate
 return module

def run(args):
 if getattr(args,'arm',None) is None and getattr(args,'case',None) is None:
  require(getattr(args,'credentials_env_file',None) is not None,'Direct run requires credentials-env-file')
  return launch(args)
 require(getattr(args,'arm',None) in ARMS and getattr(args,'case',None) in CASES,'Both declared arm and case required')
 plan,_=verify(args.protocol);assert_process_namespace(plan)
 require(predecessor_ready(plan) and partition_reference_ready(plan),'Historical registered processes remain active')
 require((args.protocol.parent/'launch_started.json').is_file(),'No authorized direct launch')
 return executor().run(args)

def suite(args):
 require(not args.resume,'Automatic resume/retry is forbidden')
 plan,_=verify(args.protocol);assert_process_namespace(plan)
 require(predecessor_ready(plan) and partition_reference_ready(plan),'Historical registered processes remain active')
 require((args.protocol.parent/'launch_started.json').is_file(),'No authorized direct launch')
 return executor().suite(args)

def probe(args):
 # Private in-memory reuse of the pinned provider transport, never mutate its file.
 plan,base=verify(args.protocol);assert_process_namespace(plan)
 root=args.protocol.resolve().parent;digest=sha(args.protocol)
 require(args.output.resolve()==root/'preflight/provider.json','Probe output must be the declared single receipt')
 require(read(root/'launch_intent.json').get('plan_sha256')==digest
  and read(root/'provider_probe_started.json').get('plan_sha256')==digest,'Probe must belong to the registered launch')
 require(not (root/'launch_started.json').exists() and not (root/'launch_failed.json').exists(),'Probe launch already terminal')
 base.write_new(root/'probe_dispatch_claimed.json',{'plan_sha256':digest,'created_utc':base.legacy.utc(),
  'candidate_sha256':CANDIDATE_SHA,'attempts':1,'automatic_retry':False})
 require(sha(HERE/'probe_v30_provider.py')==PROBE_SOURCE_SHA,'Frozen provider probe changed')
 helper=load_module('_v32_private_probe',HERE/'probe_v30_provider.py')
 helper.CANDIDATE_SHA=CANDIDATE_SHA
 helper.PROVIDER_SOURCE_SHA=plan['archives']['v32']['source_files']['frankenml_providers.py']
 return helper.probe(Path(plan['archives']['v32']['path']),args.credentials_env_file,args.output)

def provider_probe(path,plan,credentials_path,*,now=None):
 value=read(path)
 require(value.get('passed') is True,'Successful fresh exact-wire provider probe required')
 require(all(value.get(k)==v for k,v in plan['provider'].items()) and value.get('response_model')==plan['provider']['model'],'Provider probe route/model differs')
 require(value.get('probe_source_sha256')==PROBE_SOURCE_SHA==sha(HERE/'probe_v30_provider.py'),'Provider probe source differs')
 require(value.get('credential_envmap_sha256')==sha(credentials_path),'Probe credential envmap differs')
 expected={'candidate_sha256':CANDIDATE_SHA,'provider_source_sha256':plan['archives']['v32']['source_files']['frankenml_providers.py'],
  'wire_limit_parameter':'max_completion_tokens','wire_limit':8192,'timeout_seconds':120.,'sdk_max_retries':0,
  'benchmark_rows_sent':False,'credentials_saved':False,'attempts':1}
 require(all(type(value.get(k)) is type(v) and value.get(k)==v for k,v in expected.items()),'Probe wire contract/scope differs')
 ended=datetime.fromisoformat(value.get('completed_utc',''));require(ended.tzinfo is not None,'Probe timestamp has no zone')
 age=(datetime.now(timezone.utc).timestamp() if now is None else now)-ended.timestamp()
 require(-60.<=age<=3600.,'Probe is stale or future dated')
 return {'path':str(Path(path).resolve()),'sha256':sha(path),'completed_utc':value['completed_utc'],
  'credential_envmap_sha256':value['credential_envmap_sha256'],'candidate_sha256':CANDIDATE_SHA,'passed':True}

def launch(args):
 import fcntl
 root=args.protocol.resolve().parent;plan,base=verify(args.protocol,full_runtime=True)
 old=legacy();assert_process_namespace(plan);require(predecessor_ready(plan) and partition_reference_ready(plan),'Historical processes remain active')
 env=old.credential_environment(args.credentials_env_file)
 require(old.public_provider_identity(env)==plan['provider'],'Credential envmap provider differs')
 with (root/'.launch.lock').open('a') as lease:
  fcntl.flock(lease.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
  require(not any((root/n).exists() for n in ('launch_intent.json','launch_started.json','launch_failed.json',
   'provider_probe_started.json','all_phase_started.json','evaluation_started.json','detached_launch_000.json')),
   'Launch already attempted or unresolved; automatic retry forbidden')
  base.write_new(root/'launch_intent.json',{'plan_sha256':sha(args.protocol),'runner_sha256':sha(__file__),
   'created_utc':base.legacy.utc(),'automatic_retry':False,'predecessor_outer_results_read_for_design':True})
  try:
   old.resource_preflight(2)
   probe_path=root/'preflight/provider.json';probe_path.parent.mkdir(exist_ok=False)
   base.write_new(root/'provider_probe_started.json',{'plan_sha256':sha(args.protocol),'attempts':1,
    'probe_source_sha256':PROBE_SOURCE_SHA,'created_utc':base.legacy.utc(),'benchmark_rows_sent':False,'automatic_retry':False})
   command=[sys.executable,str(Path(__file__).resolve()),'probe','--protocol',str(args.protocol.resolve()),
    '--credentials-env-file',str(args.credentials_env_file.resolve()),'--output',str(probe_path)]
   with (root/'preflight/provider.log').open('x') as log:
    checked=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=150)
   require(checked.returncode==0,'Exact-wire provider probe failed; no model attempt created')
   receipt=provider_probe(probe_path,plan,args.credentials_env_file)
   base.write_new(root/'launch_started.json',{'plan_sha256':sha(args.protocol),'provider_probe':receipt,
    'created_utc':base.legacy.utc(),'outer_labels_read_this_study':False,'automatic_retry':False})
   command=[sys.executable,str(Path(__file__).resolve()),'suite','--protocol',str(args.protocol.resolve()),'--phase','all']
   with (root/'detached_000.log').open('xb') as log:
    process=subprocess.Popen(command,cwd=ROOT,env=env,start_new_session=True,stdin=subprocess.DEVNULL,
      stdout=log,stderr=subprocess.STDOUT)
   base.write_new(root/'detached_launch_000.json',{'process':old.process_identity(process.pid),'plan_sha256':sha(args.protocol),
    'runner_sha256':sha(__file__),'phase':'all','started_utc':base.legacy.utc(),'resume':False,'credentials_saved':False,
    'provider_probe':receipt,'new_attempt_count':2,'outer_observer_barrier':2})
  except Exception as exc:
   cause=base.safe_error(exc)
   if env.get('OPENAI_API_KEY'):cause=base.legacy.redactor([env['OPENAI_API_KEY']])(cause)
   base.write_new(root/'launch_failed.json',{'plan_sha256':sha(args.protocol),'error_type':type(exc).__name__,
     'cause':cause,'automatic_retry':False,'requires_manual_inspection':True})
   raise RuntimeError('V32 direct launch failed; inspect retained metadata; no automatic retry') from None
 print(json.dumps({'detached':True,'pid':process.pid,'new_attempts':2,'outer_observer_barrier':2,'queue_used':False}))
 return 0

def require_combined_barrier(protocol,plan,base):
 require(predecessor_ready(plan) and partition_reference_ready(plan),'Historical terminal/process retirement check incomplete')
 outcomes=completed(protocol,plan,base)
 require(set(outcomes)=={'v32/'+name for name in CASES} and len(outcomes)==2,'Both new terminal receipts required')
 return outcomes

def load_control_comparison(plan):
 protocol=Path(plan['predecessor']['protocol']);root=protocol.parent
 result=read(root/'comparison.json')
 require(result.get('plan_sha256')==PRIOR_PLAN_SHA and result.get('attempt_count')==12
  and result.get('all_twelve_terminal_before_outer_read') is True,'Historical comparison identity differs')
 require(len(result['cases'])==4 and {row['case'] for row in result['cases']}==set(PRIOR_CASES),'Historical task set differs')
 old,prior,base=predecessor(protocol);saved=old.completed(protocol,prior,base)
 require(result.get('settings')==SETTINGS and result.get('archive_sha256')=={a:item['sha256'] for a,item in prior['archives'].items()},'Historical result settings/releases differ')
 require(set(saved)=={a+'/'+c for a in ('v22','v28','v29') for c in PRIOR_CASES},'Historical receipt set differs')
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
 require(len(rows)==2 and {row['case'] for row in rows}==set(CASES),'Both original tasks required')
 eligible={arm:all(row['arms'][arm].get('metrics_status')=='qualified_live_llm' for row in rows) for arm in COMPARISON_ARMS}
 paired=[]
 for row in rows:
  metric=row['metric'];left=row['arms']['v32'].get('outer_metrics',{}).get(metric)
  right=row['arms']['v28'].get('outer_metrics',{}).get(metric)
  available=type(left) in (int,float) and type(right) in (int,float) and math.isfinite(left) and math.isfinite(right)
  delta=((right-left) if metric=='rmse' else (left-right)) if available else None
  require(metric in {'rmse','macro_f1'},'Unexpected original metric; no inferred scaling')
  paired.append({'case':row['case'],'metric':metric,'available':available,'improvement_original_units':delta,
   'nonworse':available and delta>=-1e-12,'positive':available and delta>1e-12})
 improved=(eligible['v28'] and eligible['v32'] and all(row['nonworse'] for row in paired) and any(row['positive'] for row in paired))
 recommended='v32' if improved else 'v28' if eligible['v28'] else None
 return {'eligible':eligible,'paired_original_metrics':paired,'recommended_arm':recommended,
  'recommendation_reason':'qualified_nonworse_both_positive_at_least_one' if improved else
   'retain_qualified_v28' if recommended else 'historical_v28_not_qualified_no_selection',
  'scope':'two_original_development_tasks_only','four_task_global_claim':False,
  'per_dataset_routing':False,'causal_gain_claimed':False,'controls_nonconcurrent':True}

def evaluate(args):
 plan,base=verify(args.protocol,full_runtime=True);outcomes=require_combined_barrier(args.protocol,plan,base)
 root=args.protocol.resolve().parent
 base.write_new(root/'evaluation_started.json',{'plan_sha256':sha(args.protocol),'created_utc':base.legacy.utc(),
  'predecessor_plan_sha256':PRIOR_PLAN_SHA,'all_two_new_terminal_before_new_outer_read':True,
  'receipt_sha256':{key:value['receipt_sha256'] for key,value in outcomes.items()}})
 # No predecessor comparison, evaluator array or outer quality is opened above this point.
 try:control,binding=load_control_comparison(plan)
 except Exception as exc:
  control=None;binding={'available':False,'integrity_passed':False,'reason':'historical_comparison_integrity_failure','cause':base.safe_error(exc)}
 import numpy as np
 import pandas as pd
 controls={row['case']:row for row in control['cases']} if control else {};rows=[];old=legacy()
 for name in CASES:
  case=plan['cases'][name];meta=case['metadata'];saved=outcomes['v32/'+name];receipt,evidence=saved['receipt'],saved['evidence']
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
  arms={'v32':result}
  for arm in CONTROL_ARMS:arms[arm]=copy.deepcopy(controls[name]['arms'][arm]) if name in controls else {
   'passed':False,'outer_metrics':{},'metrics_status':'unavailable','error':binding['reason']}
  def gain(left,right):
   values=[{'passed':meta['metric'] in arms[a]['outer_metrics'],'outer_metrics':arms[a]['outer_metrics']} for a in (left,right)]
   value=old.normalized_gain(*values,meta['metric']);value['qualified_live_pair']=all(arms[a]['metrics_status']=='qualified_live_llm' for a in (left,right));return value
  rows.append({'case':name,'metric':meta['metric'],'scope':'previously_evaluated_diagnostic','arms':arms,
   'historical_controls_reused':name in controls,'normalized_error_gain_vs_v22':{a:gain(a,'v22') for a in COMPARISON_ARMS},
   'v32_normalized_error_gain_vs_v28':gain('v32','v28')})
 output={'schema_version':1,'purpose':PURPOSE,'plan_sha256':sha(args.protocol),'archive_sha256':CANDIDATE_SHA,
  'attempt_count':2,'control_fits_added':0,'predecessor_outer_results_read_for_design':True,'all_two_new_terminal_before_new_outer_read':True,'control_comparison':binding,
  'comparison_integrity_passed':binding['integrity_passed'],'cases':rows,'settings':SETTINGS,'limitations':LIMITATIONS,
  'passed_attempts':sum(row['arms']['v32']['passed'] for row in rows),'global_selection':selection(rows)}
 base.write_new(root/'comparison.json',output)
 print(json.dumps({'comparison':str(root/'comparison.json'),'passed_attempts':output['passed_attempts']}))
 return 0 if output['passed_attempts']==2 and binding['integrity_passed'] else 1

def main():
 parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
 for command in ('prepare','freeze'):
  item=sub.add_parser(command)
  for name in ('prior','candidate','output','runtime-seal'):item.add_argument('--'+name,type=Path,required=True)
  if command=='freeze':
   item.add_argument('--contracts',type=Path,required=True);item.add_argument('--credentials-env-file',type=Path,required=True)
 for command in ('verify','run','attempt','suite','launch','probe','evaluate'):
  item=sub.add_parser(command);item.add_argument('--protocol',type=Path,required=True)
  if command in ('launch','probe','run'):item.add_argument('--credentials-env-file',type=Path,required=command!='run')
  if command=='probe':item.add_argument('--output',type=Path,required=True)
  if command in ('run','attempt'):
   item.add_argument('--arm',choices=ARMS,required=command=='attempt');item.add_argument('--case',choices=CASES,required=command=='attempt')
  if command=='suite':item.add_argument('--phase',choices=['all'],default='all');item.add_argument('--resume',action='store_true')
 args=parser.parse_args()
 if args.command=='verify':
  verify(args.protocol,full_runtime=True);print(json.dumps({'verified':True,'fits_started':False}));return 0
 if args.command=='attempt':return run(args)
 return globals()[args.command](args)

if __name__=='__main__':raise SystemExit(main())
