"""V32 comparison contracts: synthetic metadata only, no fits/API/outer labels."""
import copy
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('v32_runner_under_test',HERE/'run_v32_comparison.py')
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)

def write(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('x') as stream:json.dump(value,stream)

class V32ComparisonTests(unittest.TestCase):
 def test_two_original_jobs_same_pools_and_explicit_unblinded_design(self):
  jobs=r.schedule();self.assertEqual(len(jobs),2)
  self.assertEqual({(j['arm'],j['case']) for j in jobs},{('v32',case) for case in r.CASES})
  self.assertEqual({j['batch'] for j in jobs},{0})
  self.assertFalse(set(jobs[0]['cpus']) & set(jobs[1]['cpus']))
  self.assertTrue(all(len(j['cpus'])==8 and j['seed']==r.SETTINGS['seed'] for j in jobs))
  self.assertEqual(r.SETTINGS['seconds'],3600);self.assertEqual(r.SETTINGS['memory_mb'],24576)
  design=r.design();self.assertEqual(design['outer_read_barrier'],{'current':2})
  self.assertTrue(design['predecessor_outer_results_read_for_design'])
  self.assertEqual(design['control_fits_requested'],0)
  for key in ('selected_llm_weight_required','ensemble_use_required','generated_code_required','tabm_use_required'):
   self.assertFalse(design[key])
  self.assertEqual(design['targets']['regression']['scale_status'],'unresolved')
  self.assertFalse(design['targets']['regression']['metric_rescaled'])

 def test_candidate_placeholder_cannot_prepare_or_freeze(self):
  with tempfile.TemporaryDirectory() as temp,patch.object(r,'CANDIDATE_SHA','PENDING_EXACT_V32_ARCHIVE_SHA256'):
   with self.assertRaisesRegex(ValueError,'not finalized'):r.archive_record(Path(temp)/'missing.zip')

 def test_private_environment_projection_is_live_and_does_not_mutate_old_helpers(self):
  modes=copy.deepcopy(r.modern().ARM_MODE)
  with patch.dict(os.environ,{'FRANKEN_LLM':'0','FRANKEN_LLM_EXECUTION':'async','OPENAI_API_KEY':'private-canary'}):
   env=r.environment({'provider':{'provider_headers':'opencode_go'}},Path('/tmp/synthetic-constructor'),'v32',constructor=True)
  self.assertEqual(env['FRANKEN_LLM'],'1');self.assertEqual(env['FRANKEN_LLM_EXECUTION'],'sync')
  self.assertEqual(env['FRANKEN_BUDGET_MODE'],'time');self.assertEqual(env['FRANKEN_THREADS'],'8')
  self.assertFalse(any(k.startswith('OPENAI_') or 'API_KEY' in k for k in env))
  self.assertEqual(r.modern().ARM_MODE,modes)
  self.assertEqual(r.adapted().CASES,r.CASES)
  with self.assertRaises(ValueError):r.environment({},Path('/tmp'),'v30_rev1',constructor=True)

 def test_exact_v32_controller_required_old_versions_fail(self):
  with tempfile.TemporaryDirectory() as temp:
   path=Path(temp);summary={'architecture':'sequential_v32','execution':'sync','concurrent_planning':False,'stop_reason':'done','phase_counts':{}}
   write(path/'sequential_search.json',summary)
   report={'architecture':'sequential_v32','harness':{'execution':'sync','enabled':False},'sequential_search':summary}
   self.assertTrue(r.synchronous_audit(path,report,{'llm_execution':'sync'})['passed'])
   for old in ('sequential_v28','sequential_v30','sequential_v31'):
    self.assertFalse(r.synchronous_audit(path,{**report,'architecture':old},{'llm_execution':'sync'})['passed'])
   write(path/'harness_state.json',{})
   self.assertFalse(r.synchronous_audit(path,report,{'llm_execution':'sync'})['passed'])

 def test_live_wire_requires_real_mimo_requested_and_returned_models(self):
  model='mimo-v2.6-flash';identity={'call':1,'request_sha256':'a'*64,'model_requested':model}
  events=[{'event':'request',**identity},{'event':'response',**identity,
   'status':'ok','response_model':model,'response':'{"candidates":[]}'}]
  usage={'requested_model':model,'model_requested':model,'response_model':model,'response_models_observed':[model]}
  self.assertTrue(r.live_wire_audit(events,usage,model)['passed'])
  for changed in ([],events[:1],[{**row,'model_requested':'offline-engine-run-fixture'} for row in events],
   [events[0],{**events[1],'response_model':'offline-engine-run-fixture'}],
   [events[0],{**events[1],'request_sha256':'b'*64}]):
   self.assertFalse(r.live_wire_audit(changed,usage,model)['passed'])
  self.assertFalse(r.live_wire_audit(events,{**usage,'response_models_observed':[model,'fixture']},model)['passed'])
  # A true timeout may lack response-model metadata; it does not erase valid live calls.
  self.assertTrue(r.live_wire_audit(events+[{'event':'response','status':'error','response_model':None}],usage,model)['passed'])

 def test_constructor_exact_v30_partitions_no_random_replacement(self):
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp);contracts={'v32':{}};reference={'protocol':'reference','contracts':{}}
   split={'train_indices':[0,1,2],'valid_indices':[3,4],'confirmation_indices':[5],'excluded_indices':[]}
   for name in r.CASES:
    old=root/(name+'_old.json');new=root/(name+'_new.json');report=root/(name+'_constructor.json')
    write(old,split);write(new,split)
    common={'path':str(new),'sha256':r.sha(new),'engine_split_hash':'partition'}
    write(report,{'common_split':common});contracts['v32'][name]={'path':str(report),'sha256':r.sha(report)}
    reference['contracts'][name]={'path':str(old),'sha256':r.sha(old),'engine_split_hash':'partition'}
   helper=SimpleNamespace(constructor_contracts=Mock(return_value=contracts))
   with patch.object(r,'adapted',return_value=helper),patch.object(r,'partition_reference',return_value=reference):
    self.assertEqual(r.constructor_contracts(root/'contracts.json',{}, {}, {},reference),contracts)
    target=Path(r.read(contracts['v32'][r.CASES[0]]['path'])['common_split']['path'])
    target.write_text(json.dumps({**split,'valid_indices':[4,3]}))
    with self.assertRaisesRegex(ValueError,'locked V30 partition'):
     r.constructor_contracts(root/'contracts.json',{}, {}, {},reference)

 def test_exact_archive_projection_and_private_audit_preserve_raw_failure(self):
  original,adapted=object(),object();base=SimpleNamespace(evidence=original)
  plan={'archives':{'v32':{'sha256':r.CANDIDATE_SHA}},'contracts':{'v32':{}}}
  before=copy.deepcopy(plan);job={'arm':'v32','case':r.CASES[0]};seen=[]
  def audit(directory,projected_job,projected,private_base):
   self.assertEqual(projected_job['arm'],'v26');self.assertEqual(projected['archives']['v26'],plan['archives']['v32'])
   seen.append(private_base.evidence)
   return {'checks':{'llm_evidence_integrity':private_base.evidence is adapted}}
  tools=SimpleNamespace(compact_payload_module=Mock(return_value=adapted));old=SimpleNamespace(agent_evidence=audit)
  result=r.compact_base_evidence(old,Path('/synthetic'),job,plan,base,tools)
  self.assertEqual(plan,before);self.assertEqual(seen,[original,adapted]);self.assertIs(base.evidence,original)
  self.assertFalse(result['raw_before_v32_compact_wire_audit']['checks']['llm_evidence_integrity'])
  self.assertTrue(result['checks']['llm_evidence_integrity'])
  old.agent_evidence=Mock(side_effect=[{},ValueError('missing repair provenance')])
  with self.assertRaises(ValueError):r.compact_base_evidence(old,Path('/synthetic'),job,plan,base,tools)
  self.assertIs(base.evidence,original)

 def test_runner_cannot_qualify_zero_live_calls_even_when_tool_structure_passes(self):
  with tempfile.TemporaryDirectory() as temp:
   work=Path(temp);write(work/'config.json',{})
   plan={'archives':{'v32':{'sha256':r.CANDIDATE_SHA}},'provider':{'model':'mimo-v2.6-flash'}}
   audit={'report':{},'checks':{},'activity':{'llm_usage':{}},'llm_audit':{}}
   tools=SimpleNamespace(audit_ensembles=lambda *a,**k:{'integrity':{'passed':True}},
    audit_run=lambda *a,**k:{'integrity':{'passed':True}},supplement_research_audit=Mock(side_effect=lambda a,*x,**k:a))
   ensemble=SimpleNamespace(audit_run=lambda work:{},supplement_frozen_audit=lambda a,extra:a)
   old=SimpleNamespace(treatment_audit=lambda *a:{'passed':True,'gates':{'legacy':True}})
   base=SimpleNamespace(safe_work=lambda *a:work,optional_json=lambda *a:[],legacy=SimpleNamespace(jsonl=lambda *a:[]))
   with patch.object(r,'legacy',return_value=old),patch.object(r,'load_module',return_value=tools),patch.object(r,'modern',return_value=SimpleNamespace(audit_module=lambda:ensemble)),patch.object(r,'compact_base_evidence',return_value=audit),patch.object(r,'synchronous_audit',return_value={'passed':True}),patch.object(r,'compact_bounded_evidence',side_effect=lambda a,*x:a):
    result=r.agent_evidence(work,{'arm':'v32'},plan,base)
   tools.supplement_research_audit.assert_called_once_with(audit,work,archive_sha256=r.CANDIDATE_SHA)
   self.assertTrue(result['checks']['tool_trace_integrity'])
   self.assertFalse(result['checks']['exact_live_provider_wire'])
   self.assertFalse(result['activity']['actual_llm_treatment']['passed'])
   self.assertFalse(result['activity']['trained_llm_treatment_received'])

 def prior_fixture(self,root):
  oldroot=root/'prior';protocol=oldroot/'comparison_plan.json'
  namespace={'boot_id':'boot','pid_namespace':'pid:[17]','pid1_comm':'systemd'}
  jobs=[{'arm':a,'case':c,'batch':i//2,'cpus':list(range(8))} for i,(a,c) in enumerate((a,c) for a in ('v22','v28','v29') for c in r.PRIOR_CASES)]
  plan={'attempt_count':12,'schedule':jobs,'host_namespace':namespace,'archives':{a:{'sha256':a} for a in ('v22','v28','v29')}}
  write(protocol,plan);digest=r.sha(protocol)
  write(oldroot/'detached_launch_000.json',{'plan_sha256':digest,'process':{'pid':100,'start_ticks':'7'}})
  write(oldroot/'all_phase_completed.json',{'all_phase_attempts_completed':True,'attempt_count':12})
  for i,job in enumerate(jobs):
   write(oldroot/'launch_records'/f'{i}.json',{'plan_sha256':digest,'job':job,'process':{'pid':200+i,'start_ticks':str(i+10)}})
   write(oldroot/'runs'/job['arm']/job['case']/'harness_receipt.json',{'completed':True,'plan_sha256':digest,'job':job,
    'archive':plan['archives'][job['arm']],'outer_labels_opened':False,'retry_or_fallback':False,
    'passed':False,'checks':{'technical':False},'artifact_sha256':{},'prediction_path':None})
  old=SimpleNamespace(active_process=Mock(return_value=False),helpers=lambda:(None,SimpleNamespace(artifacts=lambda p:{})))
  return {'predecessor':{'protocol':str(protocol)},'host_namespace':namespace},old,digest

 def test_historical_failure_is_terminal_but_active_registered_process_blocks(self):
  with tempfile.TemporaryDirectory() as temp:
   plan,old,digest=self.prior_fixture(Path(temp))
   with patch.object(r,'PRIOR_PLAN_SHA',digest),patch.object(r,'assert_process_namespace'),patch.object(r,'legacy',return_value=old):
    self.assertTrue(r.predecessor_ready(plan));old.active_process.return_value=True
    self.assertFalse(r.predecessor_ready(plan))

 def test_new_barrier_requires_both_receipts_and_does_not_require_success(self):
  expected={'v32/'+c:{'receipt':{'passed':False}} for c in r.CASES}
  with patch.object(r,'predecessor_ready',return_value=True),patch.object(r,'partition_reference_ready',return_value=True):
   with patch.object(r,'completed',return_value=expected):self.assertEqual(r.require_combined_barrier(Path('/p'),{},None),expected)
   for bad in (dict(list(expected.items())[:1]),{**expected,'v32/unplanned':{}}):
    with patch.object(r,'completed',return_value=bad),self.assertRaises(ValueError):r.require_combined_barrier(Path('/p'),{},None)

 def test_outer_read_waits_for_new_barrier_and_exclusive_marker(self):
  with tempfile.TemporaryDirectory() as temp:
   protocol=Path(temp)/'plan.json';protocol.write_text('{}');base=SimpleNamespace(write_new=write,legacy=SimpleNamespace(utc=lambda:'synthetic'))
   with patch.object(r,'verify',return_value=({},base)),patch.object(r,'require_combined_barrier',side_effect=ValueError('not terminal')),patch.object(r,'load_control_comparison') as load:
    with self.assertRaises(ValueError):r.evaluate(SimpleNamespace(protocol=protocol))
    load.assert_not_called();self.assertFalse((protocol.parent/'evaluation_started.json').exists())
   write(protocol.parent/'evaluation_started.json',{'immutable':True})
   outcomes={'v32/'+c:{'receipt_sha256':'hash'} for c in r.CASES}
   with patch.object(r,'verify',return_value=({},base)),patch.object(r,'require_combined_barrier',return_value=outcomes),patch.object(r,'load_control_comparison') as load:
    with self.assertRaises(FileExistsError):r.evaluate(SimpleNamespace(protocol=protocol))
    load.assert_not_called()

 def rows(self,reg=40.,f1=.66):
  return [{'case':case,'metric':metric,'arms':{a:{'metrics_status':'qualified_live_llm',
   'outer_metrics':{metric:(candidate if a=='v32' else baseline)}} for a in r.COMPARISON_ARMS}}
   for case,metric,candidate,baseline in ((r.CASES[0],'rmse',reg,41.),(r.CASES[1],'macro_f1',f1,.66))]

 def test_selection_requires_qualified_nonworse_both_positive_one(self):
  self.assertEqual(r.selection(self.rows())['recommended_arm'],'v32')
  self.assertEqual(r.selection(self.rows(reg=41.))['recommended_arm'],'v28')
  self.assertEqual(r.selection(self.rows(reg=42.,f1=.99))['recommended_arm'],'v28')
  self.assertEqual(r.selection(self.rows(reg=1.,f1=.659))['recommended_arm'],'v28')
  rows=self.rows();rows[0]['arms']['v32']['metrics_status']='diagnostic_unqualified'
  self.assertEqual(r.selection(rows)['recommended_arm'],'v28')
  rows[1]['arms']['v28']['metrics_status']='unavailable';self.assertIsNone(r.selection(rows)['recommended_arm'])
  with self.assertRaises(ValueError):r.selection(self.rows()+self.rows()[:1])
  result=r.selection(self.rows());self.assertFalse(result['four_task_global_claim']);self.assertFalse(result['per_dataset_routing'])

 def test_historical_qualification_cannot_be_healed(self):
  saved={'receipt':{'passed':False},'evidence':{'activity':{'actual_llm_treatment':{'passed':True}}}}
  old=SimpleNamespace(diagnostic_scoring_allowed=lambda *args:True)
  value={'passed_pre_outer':False,'passed':False,'metrics_status':'diagnostic_unqualified',
   'diagnostic_scoring_allowed':True,'outer_metrics':{'rmse':1.},'error':None}
  r.validate_control_status(value,saved,'rmse',old)
  with self.assertRaises(ValueError):r.validate_control_status({**value,'metrics_status':'qualified_live_llm'},saved,'rmse',old)

 def test_executor_two_case_routing_and_no_resume(self):
  with patch.object(r,'verify') as verify:
   with self.assertRaises(ValueError):r.suite(SimpleNamespace(resume=True))
   verify.assert_not_called()
  executor=r.executor();self.assertEqual(executor.ARMS,('v32',));self.assertEqual(executor.CASES,r.CASES)
  for name in ('verify','environment','agent_evidence','completed','evaluate'):self.assertIs(getattr(executor,name),getattr(r,name))
  with patch.object(r,'launch',return_value=0) as launch:
   args=SimpleNamespace(protocol=Path('/p'),arm=None,case=None,credentials_env_file=Path('/private'))
   self.assertEqual(r.run(args),0);launch.assert_called_once_with(args)

 def test_provider_probe_binding_and_freshness(self):
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp);credentials=root/'private.json';credentials.write_text('{}')
   plan={'provider':{'model':'mimo','api_format':'chat_completions','provider_headers':'opencode_go','base_url_sha256':'base'},
     'archives':{'v32':{'source_files':{'frankenml_providers.py':'provider-code'}}}}
   now=datetime.now(timezone.utc);value={**plan['provider'],'passed':True,'response_model':'mimo',
    'probe_source_sha256':r.PROBE_SOURCE_SHA,'credential_envmap_sha256':r.sha(credentials),'candidate_sha256':r.CANDIDATE_SHA,
    'provider_source_sha256':'provider-code','wire_limit_parameter':'max_completion_tokens','wire_limit':8192,
    'timeout_seconds':120.,'sdk_max_retries':0,'benchmark_rows_sent':False,'credentials_saved':False,'attempts':1,'completed_utc':now.isoformat()}
   path=root/'probe.json';path.write_text(json.dumps(value))
   self.assertTrue(r.provider_probe(path,plan,credentials,now=now.timestamp())['passed'])
   for key,bad in [('wire_limit',8191),('attempts',True),('response_model','other'),('candidate_sha256','other'),('provider_source_sha256','wrong')]:
    path.write_text(json.dumps({**value,key:bad}))
    with self.subTest(key=key),self.assertRaises(ValueError):r.provider_probe(path,plan,credentials,now=now.timestamp())
   path.write_text(json.dumps(value))
   with self.assertRaises(ValueError):r.provider_probe(path,plan,credentials,now=now.timestamp()+3601)

 def test_probe_subcommand_cannot_bypass_single_dispatch_registration(self):
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp);protocol=root/'plan.json';protocol.write_text('{}');digest=r.sha(protocol)
   plan={'archives':{'v32':{'path':'candidate.zip','source_files':{'frankenml_providers.py':'source'}}}}
   args=SimpleNamespace(protocol=protocol,output=root/'preflight/provider.json',credentials_env_file=root/'private.json')
   base=SimpleNamespace(write_new=write,legacy=SimpleNamespace(utc=lambda:'synthetic'))
   helper=SimpleNamespace(probe=Mock(side_effect=RuntimeError('dispatch interrupted')))
   with patch.object(r,'verify',return_value=(plan,base)),patch.object(r,'assert_process_namespace'),patch.object(r,'load_module',return_value=helper):
    with self.assertRaises(FileNotFoundError):r.probe(args)
    helper.probe.assert_not_called()
    write(root/'launch_intent.json',{'plan_sha256':digest});write(root/'provider_probe_started.json',{'plan_sha256':digest})
    with self.assertRaisesRegex(RuntimeError,'dispatch interrupted'):r.probe(args)
    self.assertTrue((root/'probe_dispatch_claimed.json').exists())
    with self.assertRaises(FileExistsError):r.probe(args)
    self.assertEqual(helper.probe.call_count,1)

 def launch_fixture(self,root):
  protocol=root/'plan.json';protocol.write_text('{}');plan={'provider':{'model':'mimo'}}
  base=SimpleNamespace(write_new=write,safe_error=lambda exc:type(exc).__name__,
   legacy=SimpleNamespace(utc=lambda:'synthetic',redactor=lambda secrets:lambda value:value))
  old=SimpleNamespace(resource_preflight=Mock(),credential_environment=lambda p:{'OPENAI_API_KEY':'private-canary'},
   public_provider_identity=lambda env:plan['provider'],process_identity=lambda pid:{'pid':pid,'start_ticks':'42'})
  return SimpleNamespace(protocol=protocol,credentials_env_file=root/'private.json'),plan,base,old

 def test_direct_launch_one_probe_then_detached_suite_and_no_queue(self):
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp);args,plan,base,old=self.launch_fixture(root);events=[]
   def probe(command,**kwargs):
    self.assertIn('probe',command);self.assertEqual(kwargs['timeout'],150)
    self.assertTrue((root/'provider_probe_started.json').exists());events.append('probe');return SimpleNamespace(returncode=0)
   def detached(command,**kwargs):
    self.assertIn('suite',command);self.assertTrue((root/'launch_started.json').exists())
    self.assertEqual(events,['probe']);events.append('suite');return SimpleNamespace(pid=123)
   with patch.object(r,'verify',return_value=(plan,base)),patch.object(r,'assert_process_namespace'),patch.object(r,'legacy',return_value=old),patch.object(r,'predecessor_ready',return_value=True),patch.object(r,'partition_reference_ready',return_value=True),patch.object(r,'provider_probe',return_value={'passed':True}),patch.object(r.subprocess,'run',side_effect=probe) as check,patch.object(r.subprocess,'Popen',side_effect=detached) as start:
    self.assertEqual(r.launch(args),0)
    self.assertEqual(check.call_count,1);self.assertEqual(start.call_count,1)
    with self.assertRaisesRegex(ValueError,'already attempted'):r.launch(args)
    self.assertEqual(check.call_count,1);self.assertEqual(start.call_count,1)
   self.assertFalse((root/'queued_launch.json').exists())
   self.assertFalse(any('private-canary' in p.read_text() for p in root.rglob('*.json')))

 def test_failed_probe_is_terminal_no_attempt_or_retry(self):
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp);args,plan,base,old=self.launch_fixture(root)
   with patch.object(r,'verify',return_value=(plan,base)),patch.object(r,'assert_process_namespace'),patch.object(r,'legacy',return_value=old),patch.object(r,'predecessor_ready',return_value=True),patch.object(r,'partition_reference_ready',return_value=True),patch.object(r.subprocess,'run',return_value=SimpleNamespace(returncode=1)) as check,patch.object(r.subprocess,'Popen') as start:
    with self.assertRaises(RuntimeError):r.launch(args)
    start.assert_not_called();self.assertFalse((root/'launch_started.json').exists())
    self.assertTrue((root/'launch_failed.json').exists())
    with self.assertRaises(ValueError):r.launch(args)
    self.assertEqual(check.call_count,1)

if __name__=='__main__':unittest.main()
