"""Synthetic protocol contracts only: no fits, providers or outer labels."""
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
spec=importlib.util.spec_from_file_location('v30_runner_under_test',HERE/'run_v30_comparison.py')
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)

def write(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('x') as stream:json.dump(value,stream)

class V30ComparisonTests(unittest.TestCase):
 def test_exact_four_new_jobs_and_historical_design(self):
  jobs=r.schedule();self.assertEqual(len(jobs),4)
  self.assertEqual({(j['arm'],j['case']) for j in jobs},{('v30_rev1',case) for case in r.CASES})
  for batch in (0,1):
   pair=[j for j in jobs if j['batch']==batch]
   self.assertEqual(len(pair),2);self.assertFalse(set(pair[0]['cpus']) & set(pair[1]['cpus']))
   self.assertTrue(all(len(j['cpus'])==8 for j in pair))
  self.assertEqual(r.SETTINGS['seconds'],3600);self.assertEqual(r.SETTINGS['memory_mb'],24576)
  design=r.design();self.assertEqual(design['outer_read_barrier'],{'predecessor':12,'current':4})
  self.assertEqual(design['historical_control_arms'],['v22','v28']);self.assertTrue(design['controls_nonconcurrent'])
  self.assertEqual(design['control_fits_requested'],0);self.assertFalse(design['selected_llm_weight_required'])

 def test_private_environment_projection_keeps_source_modules_unchanged(self):
  original=r.modern();original_modes=copy.deepcopy(original.ARM_MODE)
  with patch.dict(os.environ,{'FRANKEN_LLM':'0','FRANKEN_LLM_EXECUTION':'async','FRANKEN_MAX_TRIALS':'1','OPENAI_API_KEY':'private-canary'}):
   env=r.environment({'provider':{'provider_headers':'opencode_go'}},Path('/tmp/synthetic-constructor'),'v30_rev1',constructor=True)
  self.assertEqual(env['FRANKEN_LLM'],'1');self.assertEqual(env['FRANKEN_LLM_EXECUTION'],'sync')
  self.assertEqual(env['FRANKEN_BUDGET_MODE'],'time');self.assertEqual(env['FRANKEN_MAX_TRIALS'],'10000')
  self.assertEqual(env['FRANKEN_THREADS'],'8');self.assertEqual(env['FRANKEN_LLM_CONTEXT_TOKENS'],'65536')
  self.assertFalse(any(k.startswith('OPENAI_') or 'API_KEY' in k for k in env))
  self.assertEqual(r.modern().ARM_MODE,original_modes)
  with self.assertRaises(ValueError):r.environment({},Path('/tmp'),'v29',constructor=True)

 def test_projection_keeps_exact_new_archive_and_constructor(self):
  plan={'archives':{'v30_rev1':{'sha256':'new'}},'contracts':{'v30_rev1':{'case':'fresh'}}}
  before=copy.deepcopy(plan);projected=r.projected_plan(plan)
  self.assertEqual(projected['archives'],{'v26':{'sha256':'new'}})
  self.assertEqual(projected['contracts'],{'v26':{'case':'fresh'}});self.assertEqual(plan,before)

 def test_controller_version_is_v30_not_arm_key(self):
  with tempfile.TemporaryDirectory() as temp:
   path=Path(temp);summary={'architecture':'sequential_v30','execution':'sync','concurrent_planning':False,'stop_reason':'done','phase_counts':{}}
   write(path/'sequential_search.json',summary)
   report={'architecture':'sequential_v30','harness':{'execution':'sync','enabled':False},'sequential_search':copy.deepcopy(summary)}
   self.assertTrue(r.synchronous_audit(path,report,{'llm_execution':'sync'})['passed'])
   report['architecture']='sequential_v30_rev1'
   self.assertFalse(r.synchronous_audit(path,report,{'llm_execution':'sync'})['passed'])

 def test_private_compact_base_audit_retains_raw_and_restores_reader(self):
  original,adapted=object(),object();base=SimpleNamespace(evidence=original)
  plan={'archives':{'v30_rev1':{'sha256':r.CANDIDATE_SHA}},'contracts':{'v30_rev1':{}}}
  job={'arm':'v30_rev1','case':r.CASES[0]};seen=[]
  def audit(directory,projected_job,projected,private_base):
   self.assertEqual(projected_job['arm'],'v26');self.assertEqual(projected['archives']['v26'],plan['archives']['v30_rev1'])
   seen.append(private_base.evidence)
   return {'checks':{'llm_evidence_integrity':private_base.evidence is adapted},'llm_audit':{'passed':private_base.evidence is adapted}}
  tools=SimpleNamespace(compact_payload_module=Mock(return_value=adapted));old=SimpleNamespace(agent_evidence=audit)
  result=r.compact_base_evidence(old,Path('/synthetic'),job,plan,base,tools)
  self.assertEqual(seen,[original,adapted]);self.assertIs(base.evidence,original)
  self.assertTrue(result['checks']['llm_evidence_integrity'])
  self.assertFalse(result['raw_before_v30_compact_wire_audit']['checks']['llm_evidence_integrity'])
  tools.compact_payload_module.assert_called_once_with(original,archive_sha256=r.CANDIDATE_SHA)
  old.agent_evidence=Mock(side_effect=[{},ValueError('invalid provenance')])
  with self.assertRaisesRegex(ValueError,'invalid provenance'):
   r.compact_base_evidence(old,Path('/synthetic'),job,plan,base,tools)
  self.assertIs(base.evidence,original)

 def test_bounded_prose_compact_reader_preserves_original_failure(self):
  original={'checks':{'research_evidence_integrity':False},'research_audit':{'passed':False},
   'v28_bounded_prose_audit':{'applied':False,'errors':['wire hash differs']}}
  revised={'checks':{'research_evidence_integrity':True},'research_audit':{'passed':True},
   'v28_bounded_prose_audit':{'applied':True,'errors':[]}}
  raw_module=SimpleNamespace(supplement_frozen_audit=Mock(return_value=copy.deepcopy(original)))
  private_module=SimpleNamespace(supplement_frozen_audit=Mock(return_value=copy.deepcopy(revised)))
  tools=SimpleNamespace(compact_payload_module=Mock(return_value=private_module));audit={'unchanged':'input'}
  with patch.object(r,'load_module',return_value=raw_module):
   result=r.compact_bounded_evidence(audit,Path('/synthetic'),tools,r.CANDIDATE_SHA)
  self.assertTrue(result['research_audit']['passed'])
  self.assertEqual(result['raw_before_v30_compact_bounded_prose_audit']['research_audit'],original['research_audit'])
  self.assertFalse(result['raw_before_v30_compact_bounded_prose_audit']['research_evidence_integrity'])
  self.assertEqual(audit,{'unchanged':'input'})
  tools.compact_payload_module.assert_called_once_with(r.HERE/'audit_v28_integrity.py',archive_sha256=r.CANDIDATE_SHA)
  for reader in (raw_module,private_module):reader.supplement_frozen_audit.assert_called_once_with(audit,Path('/synthetic'))

 def prior_fixture(self,root):
  prior_root=root/'prior';protocol=prior_root/'comparison_plan.json'
  namespace={'boot_id':'boot','pid_namespace':'pid:[17]','pid1_comm':'systemd'}
  jobs=[{'arm':a,'case':c,'batch':i//2,'cpus':list(range(8))} for i,(a,c) in enumerate((a,c) for a in ('v22','v28','v29') for c in r.CASES)]
  plan={'attempt_count':12,'schedule':jobs,'host_namespace':namespace,'archives':{a:{'sha256':a} for a in ('v22','v28','v29')}}
  write(protocol,plan);digest=r.sha(protocol)
  write(prior_root/'detached_launch_000.json',{'plan_sha256':digest,'process':{'pid':100,'start_ticks':'7'}})
  write(prior_root/'all_phase_completed.json',{'all_phase_attempts_completed':True,'attempt_count':12})
  for i,job in enumerate(jobs):
   write(prior_root/'launch_records'/f'{i}.json',{'plan_sha256':digest,'job':job,'process':{'pid':200+i,'start_ticks':str(i+10)}})
   write(prior_root/'runs'/job['arm']/job['case']/'harness_receipt.json',{'completed':True,'plan_sha256':digest,'job':job,
    'archive':plan['archives'][job['arm']],'outer_labels_opened':False,'retry_or_fallback':False,
    'passed':False,'checks':{'technical':False},'artifact_sha256':{},'prediction_path':None})
  old=SimpleNamespace(active_process=Mock(return_value=False),helpers=lambda:(None,SimpleNamespace(artifacts=lambda p:{})))
  return {'predecessor':{'protocol':str(protocol)},'host_namespace':namespace},old,digest

 def test_predecessor_accepts_twelve_failed_terminals_but_waits_for_registered_process(self):
  with tempfile.TemporaryDirectory() as temp:
   plan,old,digest=self.prior_fixture(Path(temp))
   with patch.object(r,'PRIOR_PLAN_SHA',digest),patch.object(r,'assert_process_namespace'),patch.object(r,'legacy',return_value=old):
    self.assertTrue(r.predecessor_ready(plan))
    old.active_process.return_value=True
    self.assertFalse(r.predecessor_ready(plan))

 def test_predecessor_rejects_missing_receipt_identity_and_inventory(self):
  for problem in ('missing','wrong_start','wrong_boot','changed_inventory'):
   with self.subTest(problem=problem),tempfile.TemporaryDirectory() as temp:
    plan,old,digest=self.prior_fixture(Path(temp));root=Path(plan['predecessor']['protocol']).parent
    if problem=='missing':(root/'runs/v22/original_regression/harness_receipt.json').unlink()
    elif problem=='wrong_start':
     path=root/'launch_records/0.json';row=r.read(path);row['process']['start_ticks']=None;path.write_text(json.dumps(row))
    elif problem=='wrong_boot':plan['host_namespace']={**plan['host_namespace'],'boot_id':'different'}
    else:old.helpers=lambda:(None,SimpleNamespace(artifacts=lambda p:{'unexpected.json':'hash'}))
    with patch.object(r,'PRIOR_PLAN_SHA',digest),patch.object(r,'assert_process_namespace'),patch.object(r,'legacy',return_value=old):
     with self.assertRaises((ValueError,FileNotFoundError)):r.predecessor_ready(plan)

 def test_exact_new_barrier_preserves_failed_attempts(self):
  expected={'v30_rev1/'+case:{'receipt':{'passed':False}} for case in r.CASES}
  with patch.object(r,'predecessor_ready',return_value=True),patch.object(r,'completed',return_value=expected):
   self.assertEqual(r.require_combined_barrier(Path('/tmp/plan'),{},None),expected)
  for invalid in (dict(list(expected.items())[:-1]),{**expected,'v29/extra':{}}):
   with patch.object(r,'predecessor_ready',return_value=True),patch.object(r,'completed',return_value=invalid):
    with self.assertRaises(ValueError):r.require_combined_barrier(Path('/tmp/plan'),{},None)

 def test_evaluation_never_opens_prior_results_before_barrier_or_exclusive_marker(self):
  with tempfile.TemporaryDirectory() as temp:
   protocol=Path(temp)/'plan.json';protocol.write_text('{}');base=SimpleNamespace(write_new=write,legacy=SimpleNamespace(utc=lambda:'synthetic'))
   with patch.object(r,'verify',return_value=({},base)),patch.object(r,'require_combined_barrier',side_effect=ValueError('not terminal')),patch.object(r,'load_control_comparison') as load:
    with self.assertRaises(ValueError):r.evaluate(SimpleNamespace(protocol=protocol))
    load.assert_not_called();self.assertFalse((protocol.parent/'evaluation_started.json').exists())
   write(protocol.parent/'evaluation_started.json',{'immutable':True})
   outcomes={'v30_rev1/'+case:{'receipt_sha256':'hash'} for case in r.CASES}
   with patch.object(r,'verify',return_value=({},base)),patch.object(r,'require_combined_barrier',return_value=outcomes),patch.object(r,'load_control_comparison') as load:
    with self.assertRaises(FileExistsError):r.evaluate(SimpleNamespace(protocol=protocol))
    load.assert_not_called()

 def test_positive_global_ties_preserve_v28_and_failures_remain_unqualified(self):
  rows=[{'case':case,'arms':{a:{'metrics_status':'qualified_live_llm'} for a in r.COMPARISON_ARMS},
   'normalized_error_gain_vs_v22':{a:{'available':True,'gain':0. if a=='v22' else .1} for a in r.COMPARISON_ARMS}} for case in r.CASES]
  self.assertEqual(r.selection(rows)['recommended_arm'],'v28')
  rows[0]['arms']['v28']['metrics_status']='diagnostic_unqualified'
  self.assertEqual(r.selection(rows)['recommended_arm'],'v30_rev1')
  rows[1]['arms']['v30_rev1']['metrics_status']='diagnostic_unqualified'
  self.assertEqual(r.selection(rows)['recommended_arm'],'v22')
  rows[2]['arms']['v22']['metrics_status']='unavailable'
  self.assertIsNone(r.selection(rows)['recommended_arm'])

 def test_resume_and_executor_routing(self):
  with patch.object(r,'verify') as verify:
   with self.assertRaises(ValueError):r.suite(SimpleNamespace(resume=True))
   verify.assert_not_called()
  executor=r.executor();self.assertEqual(executor.ARMS,('v30_rev1',))
  for name in ('verify','environment','agent_evidence','completed','evaluate'):self.assertIs(getattr(executor,name),getattr(r,name))
  self.assertEqual(Path(executor.__file__),Path(r.__file__))

 def test_probe_wire_identity_freshness_and_fail_closed_fields(self):
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp);credentials=root/'private.json';credentials.write_text('{}')
   plan={'provider':{'model':'mimo','api_format':'chat_completions','provider_headers':'opencode_go','base_url_sha256':'base'}}
   now=datetime.now(timezone.utc);value={**plan['provider'],'passed':True,'response_model':'mimo',
    'probe_source_sha256':r.PROBE_SOURCE_SHA,'credential_envmap_sha256':r.sha(credentials),'candidate_sha256':r.CANDIDATE_SHA,
    'provider_source_sha256':'2c28536e2e3dc0caf6844269236ee90884237c37bbaefef475b4b9b0f315d994',
    'wire_limit_parameter':'max_completion_tokens','wire_limit':8192,'timeout_seconds':120.,'sdk_max_retries':0,
    'benchmark_rows_sent':False,'credentials_saved':False,'attempts':1,'completed_utc':now.isoformat()}
   path=root/'probe.json';path.write_text(json.dumps(value))
   self.assertTrue(r.provider_probe(path,plan,credentials,now=now.timestamp())['passed'])
   for key,bad in [('wire_limit',8191),('attempts',True),('response_model','other'),('candidate_sha256','other'),('sdk_max_retries',1),('provider_source_sha256','wrong')]:
    path.write_text(json.dumps({**value,key:bad}))
    with self.subTest(key=key),self.assertRaises(ValueError):r.provider_probe(path,plan,credentials,now=now.timestamp())
   path.write_text(json.dumps(value))
   with self.assertRaises(ValueError):r.provider_probe(path,plan,credentials,now=now.timestamp()+3601)

 def test_historical_failed_receipt_stays_diagnostic_and_cannot_be_healed(self):
  saved={'receipt':{'passed':False},'evidence':{'activity':{'actual_llm_treatment':{'passed':True}}}}
  old=SimpleNamespace(diagnostic_scoring_allowed=lambda *args:True)
  value={'passed_pre_outer':False,'passed':False,'metrics_status':'diagnostic_unqualified',
   'diagnostic_scoring_allowed':True,'outer_metrics':{'rmse':1.},'error':None}
  r.validate_control_status(value,saved,'rmse',old)
  with self.assertRaises(ValueError):r.validate_control_status({**value,'metrics_status':'qualified_live_llm'},saved,'rmse',old)
  saved['receipt']['passed']=True;saved['evidence']['activity']['actual_llm_treatment']['passed']=False
  value.update(passed_pre_outer=True,passed=True)
  r.validate_control_status(value,saved,'rmse',old)
  with self.assertRaises(ValueError):r.validate_control_status({**value,'metrics_status':'qualified_live_llm'},saved,'rmse',old)

 def test_queue_does_not_probe_while_predecessor_is_running(self):
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp);protocol=root/'plan.json';protocol.write_text('{}');identity={'pid':71,'start_ticks':'4'}
   write(root/'queued_launch.json',{'process':identity,'plan_sha256':r.sha(protocol),'runner_sha256':r.sha(r.__file__)})
   plan={'provider':{}};base=SimpleNamespace(write_new=write,legacy=SimpleNamespace(utc=lambda:'synthetic'),safe_error=lambda exc:type(exc).__name__)
   old=SimpleNamespace(process_identity=lambda pid:identity,credential_environment=Mock(),resource_preflight=Mock())
   with patch.object(r,'verify',return_value=(plan,base)),patch.object(r,'assert_process_namespace'),patch.object(r,'legacy',return_value=old),patch.object(r,'predecessor_ready',return_value=False),patch.object(r.time,'sleep',side_effect=ValueError('stop synthetic wait')),patch.object(r.subprocess,'run') as probe:
    with self.assertRaises(RuntimeError):r.queue(SimpleNamespace(protocol=protocol,credentials_env_file=root/'private.json'))
    probe.assert_not_called();old.credential_environment.assert_not_called();self.assertFalse((root/'provider_probe_started.json').exists())

 def test_queue_claims_probe_once_after_barrier_and_before_suite(self):
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp);protocol=root/'plan.json';protocol.write_text('{}');identity={'pid':71,'start_ticks':'4'}
   write(root/'queued_launch.json',{'process':identity,'plan_sha256':r.sha(protocol),'runner_sha256':r.sha(r.__file__)})
   plan={'provider':{'model':'mimo'},'archives':{'v30_rev1':{'path':'exact-candidate.zip'}}}
   base=SimpleNamespace(write_new=write,legacy=SimpleNamespace(utc=lambda:'synthetic'),safe_error=lambda exc:type(exc).__name__)
   old=SimpleNamespace(process_identity=lambda pid:identity,resource_preflight=Mock(),
    credential_environment=lambda p:{'OPENAI_API_KEY':'synthetic-private'},public_provider_identity=lambda env:plan['provider'])
   events=[]
   def barrier(*args,**kwargs):events.append('barrier');return True
   def probe(command,**kwargs):
    self.assertIn('barrier',events);self.assertTrue((root/'provider_probe_started.json').exists())
    self.assertFalse((root/'queue_attempt_started.json').exists());self.assertEqual(kwargs['timeout'],150)
    self.assertIn('exact-candidate.zip',command);events.append('probe');return SimpleNamespace(returncode=0)
   def launch(command,**kwargs):
    self.assertTrue((root/'queue_attempt_started.json').exists());self.assertEqual(events[-2:],['probe','barrier'])
    events.append('suite')
    def wait():
     write(root/'all_phase_completed.json',{'completed':True});write(root/'comparison.json',{'synthetic':True});return 0
    return SimpleNamespace(pid=91,wait=wait)
   with patch.object(r,'verify',return_value=(plan,base)),patch.object(r,'assert_process_namespace'),patch.object(r,'legacy',return_value=old),patch.object(r,'predecessor_ready',side_effect=barrier),patch.object(r,'provider_probe',return_value={'passed':True}),patch.object(r.subprocess,'run',side_effect=probe) as probe_call,patch.object(r.subprocess,'Popen',side_effect=launch) as suite_call:
    self.assertEqual(r.queue(SimpleNamespace(protocol=protocol,credentials_env_file=root/'private.json')),0)
    self.assertEqual(probe_call.call_count,1);self.assertEqual(suite_call.call_count,1)
   self.assertTrue((root/'queue_completed.json').exists())
   self.assertFalse(any('synthetic-private' in path.read_text() for path in root.rglob('*.json')))

if __name__=='__main__':unittest.main()
