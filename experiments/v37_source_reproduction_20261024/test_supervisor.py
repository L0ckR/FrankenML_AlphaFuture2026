"""No-fit/no-API safety tests for the delayed reproduction supervisor."""
import importlib.util,json,pathlib,tempfile,unittest
from unittest.mock import patch,MagicMock
SPEC=importlib.util.spec_from_file_location('reproductions',pathlib.Path(__file__).with_name('run_reproductions.py'));m=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(m)
class SupervisorTests(unittest.TestCase):
 def test_pending_barrier_never_imports_evaluator_or_reads_outer_data(self):
  with tempfile.TemporaryDirectory() as t:
   p=pathlib.Path(t)/'comparison_plan.json';p.write_text('{}')
   with patch.object(m,'V36_PLAN',p),patch.object(m,'sha',side_effect=lambda x:m.V36_RUNNER_SHA if x==m.V36_RUNNER else m.V36_PLAN_SHA),patch.object(m.importlib.util,'spec_from_file_location',side_effect=AssertionError('must not import before marker')):
    self.assertFalse(m.v36_barrier()['ready'])
 def test_pid_reuse_is_not_live_registered_process(self):
  before={'pid':123,'start_ticks':'1','boot_id':'boot','namespace':'ns'}
  with patch.object(m,'identity',return_value={**before,'start_ticks':'2'}):self.assertFalse(m.alive(before))
  with patch.object(m,'identity',return_value=before):self.assertTrue(m.alive(before))
 def test_credentials_do_not_cross_manual_worker_boundary(self):
  with patch.dict(m.os.environ,{'OPENAI_API_KEY':'no','TOKEN':'no','HTTP_PROXY':'no','PATH':'/bin'},clear=True):
   e=m.clean_env();self.assertFalse(any(k in e for k in ['OPENAI_API_KEY','TOKEN','HTTP_PROXY']));self.assertEqual(e['HF_HUB_OFFLINE'],'1')
 def test_prior_intent_alone_prevents_duplicate_launch(self):
  with tempfile.TemporaryDirectory() as t:
   p=pathlib.Path(t);(p/'launch_intent.json').write_text('{}')
   with patch.object(m,'HERE',p),patch.object(m,'verify',return_value={}),patch.object(m.subprocess,'Popen',side_effect=AssertionError('must not launch')):
    with self.assertRaisesRegex(RuntimeError,'previously registered'):m.launch(type('Args',(),{'plan':p/'study_plan.json'})())
 def test_metadata_write_never_overwrites_receipts(self):
  with tempfile.TemporaryDirectory() as t:
   p=pathlib.Path(t)/'receipt.json';m.write_new(p,{'completed':False})
   with self.assertRaises(FileExistsError):m.write_new(p,{'completed':True})
   self.assertFalse(m.read(p)['completed'])
 def test_no_started_evaluation_before_retirement_barrier(self):
  with tempfile.TemporaryDirectory() as t:
   with patch.object(m,'HERE',pathlib.Path(t)),patch.object(m,'completed',side_effect=RuntimeError('Manual supervisor active')):
    with self.assertRaisesRegex(RuntimeError,'supervisor active'):m.evaluate(type('Args',(),{'plan':pathlib.Path(t)/'plan'})())
    self.assertFalse((pathlib.Path(t)/'evaluation_started.json').exists())
 def test_adapter_pass_requires_task_specific_refit_contract(self):
  self.assertTrue(m.adapter_succeeded(m.CASES[0],{'status':'PASS','full_refit_complete':True,'published_family_count':4}))
  for value in [{'status':'PASS'},{'status':'PASS','full_refit_complete':True,'published_family_count':3},{'status':'ok','passed':True}]:self.assertFalse(m.adapter_succeeded(m.CASES[0],value))
  self.assertTrue(m.adapter_succeeded(m.CASES[1],{'status':'PASS','fit':{'full_refit_completed':True},'output_kind':'probabilities','classes':['a','b']}))
  self.assertFalse(m.adapter_succeeded(m.CASES[1],{'status':'PASS','fit':{'full_refit_completed':False},'output_kind':'probabilities','classes':['a','b']}))
  self.assertFalse(m.adapter_succeeded(m.CASES[1],{'status':'ok','passed':False}))
 def test_deadline_reserves_both_unequal_case_budgets_and_grace(self):
  plan={'jobs':{case:{'seconds':seconds} for case,seconds in m.CASE_BUDGETS.items()},'outer_grace_seconds':30}
  self.assertEqual(m.required_remaining_seconds(plan),14160)
  self.assertEqual(m.required_remaining_seconds(plan,[m.CASES[1]]),10830)
  self.assertEqual(m.required_remaining_seconds(plan,[]),0)
 def test_wait_refuses_short_original_budget_before_barrier_or_launch(self):
  with tempfile.TemporaryDirectory() as t:
   root=pathlib.Path(t);plan_path=root/'plan.json';plan_path.write_text('{}')
   plan={'jobs':{case:{'seconds':seconds} for case,seconds in m.CASE_BUDGETS.items()},'outer_grace_seconds':30}
   clock=m.datetime.datetime.fromisoformat(m.DEADLINE).timestamp()-10000
   with patch.object(m,'HERE',root),patch.object(m,'verify',return_value=plan),patch.object(m.time,'time',return_value=clock),patch.object(m,'v36_barrier',side_effect=AssertionError('budget must fail first')):
    with self.assertRaisesRegex(RuntimeError,'Insufficient original machine budget'):m.wait(type('Args',(),{'plan':plan_path})())
   self.assertTrue((root/'queue_failed.json').exists());self.assertFalse((root/'all_phase_started.json').exists())
 def test_retirement_discovers_and_freezes_late_child_before_term(self):
  root={'pid':100,'start_ticks':'1','boot_id':'b','namespace':'n'};child={**root,'pid':101};known={100:root};live={100,101};events=[]
  def kill(pid,sig):
   events.append((pid,sig))
   if sig==m.signal.SIGTERM:live.discard(pid)
  with patch.object(m,'alive',side_effect=lambda v:v['pid'] in live),patch.object(m,'identity',side_effect=lambda pid:root if pid==100 else child),patch.object(m,'descendants',side_effect=lambda pid:[100,101] if pid==100 else [101]),patch.object(m.os,'kill',side_effect=kill),patch.object(m.time,'sleep',side_effect=AssertionError('no wait needed')):
   m.retire(known)
  self.assertEqual(set(known),{100,101});self.assertFalse(live)
  for pid in known:self.assertLess(events.index((pid,m.signal.SIGSTOP)),events.index((pid,m.signal.SIGTERM)))
 def test_gpu_runtime_hashes_declared_actual_files(self):
  with tempfile.TemporaryDirectory() as t:
   root=pathlib.Path(t);base=root/'runtime';(base/'bin').mkdir(parents=True);binary=base/'bin/python';binary.write_text('python');asset=base/'library.py';asset.write_text('original')
   seal=root/'experiments/manual_gpu_20261024/runtime_seal.json';seal.parent.mkdir(parents=True);seal.write_text(json.dumps({'base_venv':str(base),'files':{'bin/python':m.sha(binary),'library.py':m.sha(asset)}}));plan={'files':{str(seal):m.sha(seal)}}
   with patch.object(m,'ROOT',root),patch.object(m,'GPU_PY',str(binary)):
    self.assertEqual(m.verify_gpu_runtime(plan)['declared_files_verified'],2)
    asset.write_text('modified')
    with self.assertRaisesRegex(RuntimeError,'runtime file changed'):m.verify_gpu_runtime(plan)
 def _failed_execute(self,failure):
  import psutil
  with tempfile.TemporaryDirectory() as t:
   root=pathlib.Path(t);case=m.CASES[0];ident={'pid':100,'start_ticks':'1','boot_id':'b','namespace':'n'};proc=MagicMock(pid=100);proc.poll.return_value=None;proc.wait.return_value=-15;retired=[]
   plan={'jobs':{case:{'script':'adapter.py','request':'request.json','seconds':3300,'threads':8,'seed':1,'cpu_pool':[0]}},'outer_grace_seconds':30,'memory_limit_mib':24576,'minimum_available_mib':8192}
   real_write=m.write_new
   def writer(path,value):
    if failure=='registration' and pathlib.Path(path).name=='launch.json':raise OSError('registration failed')
    real_write(path,value)
   def retirement(known):retired.extend(known)
   with patch.object(m,'HERE',root),patch.object(m.subprocess,'Popen',return_value=proc),patch.object(m,'identity',return_value=ident),patch.object(m,'descendants',side_effect=RuntimeError('watchdog failed') if failure=='watchdog' else None),patch.object(m,'retire',side_effect=retirement),patch.object(m,'alive',return_value=False),patch.object(m,'write_new',side_effect=writer):m.execute_case(plan,case,'digest')
   receipt=m.read(root/'runs'/case/'receipt.json');self.assertFalse(receipt['passed']);self.assertTrue(receipt['completed']);self.assertTrue(receipt['process_tree_retired']);self.assertIn(100,retired);proc.wait.assert_called_once();self.assertIn(failure,receipt['error'])
 def test_watchdog_exception_retires_worker_and_writes_terminal(self):self._failed_execute('watchdog')
 def test_registration_exception_retires_worker_and_writes_terminal(self):self._failed_execute('registration')
 def test_failed_supervisor_registration_retires_child_and_blocks_retry(self):
  with tempfile.TemporaryDirectory() as t:
   root=pathlib.Path(t);plan=root/'plan.json';plan.write_text('{}');ident={'pid':123,'start_ticks':'1','boot_id':'b','namespace':'n'};proc=MagicMock(pid=123);real_write=m.write_new;retired=[]
   def writer(path,value):
    if pathlib.Path(path).name=='queued_launch.json':raise OSError('registration failed')
    real_write(path,value)
   with patch.object(m,'HERE',root),patch.object(m,'verify',return_value={}),patch.object(m.subprocess,'Popen',return_value=proc),patch.object(m,'identity',return_value=ident),patch.object(m,'retire',side_effect=lambda known:retired.extend(known)),patch.object(m,'alive',return_value=False),patch.object(m,'write_new',side_effect=writer):
    with self.assertRaisesRegex(OSError,'registration failed'):m.launch(type('Args',(),{'plan':plan})())
    with self.assertRaisesRegex(RuntimeError,'previously registered'):m.launch(type('Args',(),{'plan':plan})())
   self.assertTrue(m.read(root/'launch_failed.json')['process_tree_retired']);self.assertIn(123,retired);proc.wait.assert_called_once()
if __name__=='__main__':unittest.main()
