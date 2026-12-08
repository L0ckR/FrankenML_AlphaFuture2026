"""Metadata-only integration; no provider, model, constructor or real actor."""
import ast,copy,hashlib,importlib.util,json,os,socket,subprocess,tempfile,threading,unittest
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch,Mock
HERE=Path(__file__).resolve().parent

def load(name):
 spec=importlib.util.spec_from_file_location(name,HERE/(name+'.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
r=load('run_v41_rev14_comparison');c=load('v41_rev14_startup_clock');h=load('v41_rev14_host_transition');p=load('v41_rev14_prerequisites');m=load('v41_rev14_monitor_safety_v2')
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def identity(pid):return {'pid':pid,'start_ticks':str(pid*100),'boot_id':'boot','namespace':'pid:[7]'}

def fixture(root):
 tasks=r.schedule();ns={'boot_id':'boot','pid_namespace':'pid:[7]','pid1_comm':'systemd'}
 plan={'schedule':tasks,'host_namespace':ns,'archives':{'v41':{'sha256':'c'*64}},'user_extension':{'record':{'sha256':'b'*64}}}
 binding={'protocol_sha256':'a'*64,'authorization_sha256':'b'*64,'candidate_sha256':'c'*64,
  'host':{'boot_id':'boot','namespace':'pid:[7]'},'supervisor':identity(10),'watcher':identity(9)}
 clock=c.make_startup_clock(1700000000.,0.)
 roles=['supervisor',*[r.job_id(j) for j in tasks]]
 ready=[c.make_prepared(clock,binding,role,identity(pid),'d'*64,1700000657.47,657.47) for role,pid in zip(roles,[10,21,22])]
 for name in ('launch_records','retirement_records','prepared_records','dispatch_claims'):(root/name).mkdir()
 return plan,binding,clock,ready

class IntegrationTests(unittest.TestCase):
 def setUp(self):
  for guard in (patch.object(socket.socket,'connect',side_effect=AssertionError('No network')),
   patch.object(subprocess,'Popen',side_effect=AssertionError('No real actors')),patch.object(os,'kill',side_effect=AssertionError('No signals'))):
   guard.start();self.addCleanup(guard.stop)

 def test_original_fit_audit_body_and_19_guards_unchanged(self):
  old=(HERE/'run_v41_rev13_comparison.py').read_text();new=(HERE/'run_v41_rev14_comparison.py').read_text()
  def fit_body(text):return text[text.index('        resource, evidence, checks, error = {}, {}, {}, None',text.index('def attempt(')):text.index('\ndef skipped(')]
  self.assertEqual(fit_body(old),fit_body(new))
  def funcs(text):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)}
  before,after=funcs(old.replace('v41_rev13','v41_rev14')),funcs(new)
  for name in ('terminal','audit_attempt','promotion','wait_batch','abort_pending','validate_probe','environment'):
   self.assertEqual(before[name],after[name],name)
  self.assertEqual(len(r.QUALIFIER_CHECKS),19);self.assertEqual(r.CANDIDATE_SHA256,'eab3991f212c0cf759975c23f1dcaae6c7996002022baddb94d40b303502035e')
  self.assertEqual(r.sha(r.QUALIFIER_PATH),'e88ef7492d17433438abd969c9450dd9c129878ba2b32102d1ad064e4a3d3363')

 def test_both_wrapper_full_verification_precedes_grant_and_input_copy(self):
  tree=ast.parse((HERE/'run_v41_rev14_comparison.py').read_text())
  f=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='attempt')
  calls=[x for x in ast.walk(f) if isinstance(x,ast.Call)];verify=[x for x in calls if isinstance(x.func,ast.Name) and x.func.id=='verify']
  self.assertEqual(len(verify),1);self.assertTrue(next(k.value.value for k in verify[0].keywords if k.arg=='full_runtime'))
  prepared=next(x for x in calls if isinstance(x.func,ast.Name) and x.func.id=='publish_prepared')
  claim=next(x for x in calls if isinstance(x.func,ast.Attribute) and x.func.attr=='claim_dispatch')
  copyfile=next(x for x in calls if isinstance(x.func,ast.Attribute) and x.func.attr=='copyfile')
  self.assertLess(verify[0].lineno,prepared.lineno);self.assertLess(prepared.lineno,claim.lineno);self.assertLess(claim.lineno,copyfile.lineno)
  self.assertEqual(r.OUTER_WALL_SECONDS,10800);self.assertEqual(r.SETTINGS['seconds'],10620)

 def test_actual_57_second_delay_and_more_than300_preparation_preserve_full_task_time(self):
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);plan,binding,startup,prepared=fixture(root);pending=[];processes=[SimpleNamespace(pid=i,poll=lambda:None) for i in (21,22)]
   old=SimpleNamespace(legacy=lambda:SimpleNamespace(process_identity=lambda pid:{'pid':pid,'start_ticks':str(pid*100)}))
   actual_create=c.create_grant;captured={}
   def create(path,*args):
    grant=actual_create(path,*args);captured['grant']=grant
    for job,pid in zip(plan['schedule'],(21,22)):
     c.claim_dispatch(root/'dispatch_claims'/(r.job_id(job).replace('/','__')+'.json'),grant,startup,binding,
      [r.job_id(j) for j in plan['schedule']],r.job_id(job),identity(pid),1700000700.,700.,lambda _:True)
    return grant
   def wait(items,*args):
    self.assertEqual(len(items),2)
    for item in items:
     self.assertEqual(item['deadline_phase'],'granted');self.assertEqual(item['deadline'],700.+60+10800+300);item['log'].close()
    return 0
   with patch.object(r,'startup_context',return_value=(startup,binding)),patch.object(r,'require_monitor'),patch.object(r,'cheap_integrity'),patch.object(r,'identity_alive',return_value=True),patch.object(r,'prepared_records',return_value=prepared),patch.object(r.time,'time',return_value=1700000700.),patch.object(r.time,'monotonic',return_value=700.),patch.object(r.subprocess,'Popen',side_effect=processes),patch.object(c,'create_grant',side_effect=create),patch.object(r,'clock_module',return_value=c),patch.object(r,'wait_batch',side_effect=wait):
    self.assertEqual(r.dispatch_batches(root,plan,root/'plan.json','a'*64,old,None,pending,900.),0)
   grant=captured['grant'];self.assertEqual(grant['granted_monotonic'],700.)
   for q in (root/'dispatch_claims').glob('*.json'):
    row=json.loads(q.read_text());self.assertEqual(row['task_deadline_monotonic'],row['claimed_monotonic']+10800)
    self.assertLessEqual(row['task_deadline_monotonic']+300,grant['hard_deadline_monotonic'])
   self.assertGreater(657.47,300);self.assertEqual(657.47-600.,57.47000000000003)

 def test_monitor_pending_publication_does_not_invent_failure(self):
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);plan,binding,startup,ready=fixture(root);observer=m.Monitor.__new__(m.Monitor)
   observer.root=root;observer.plan=plan;observer.digest='a'*64;observer.output=root/'live_tracing';observer.output.mkdir();observer.clock=c;observer.startup_clock=startup
   (root/'timed_dispatch_grant.json.claim').write_text('{}')
   with patch.object(m.time,'monotonic',return_value=899.):self.assertEqual(observer.clock_causes(),[])
   with patch.object(m.time,'monotonic',return_value=901.):self.assertEqual(observer.clock_causes(),[{'code':'startup_budget_exhausted'}])

 def test_monitor_uses_fixed_grant_and_monotonic_deadlines(self):
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);plan,binding,startup,ready=fixture(root);observer=m.Monitor.__new__(m.Monitor)
   observer.root=root;observer.plan=plan;observer.digest='a'*64;observer.output=root/'live_tracing';observer.output.mkdir();observer.clock=c;observer.startup_clock=startup
   (root/'detached_launch_000.json').write_text(json.dumps({'process':{k:binding['supervisor'][k] for k in ('pid','start_ticks')}}))
   (observer.output/'registration.json').write_text(json.dumps({'process':binding['watcher']}))
   tasks=[r.job_id(j) for j in plan['schedule']];grant=c.create_grant(root/'timed_dispatch_grant.json',startup,binding,ready,tasks,1700000700.,700.,lambda _:True)
   for task,pid in zip(tasks,(21,22)):c.claim_dispatch(root/'dispatch_claims'/(task.replace('/','__')+'.json'),grant,startup,binding,tasks,task,identity(pid),1700000701.,701.,lambda _:True)
   with patch.object(m.time,'monotonic',return_value=901.),patch.object(m.time,'time',return_value=1.):self.assertEqual(observer.clock_causes(),[])
   with patch.object(m.time,'monotonic',return_value=grant['hard_deadline_monotonic']+1):self.assertEqual(observer.clock_causes(),[{'code':'fixed_dispatch_hard_deadline'}])

 def test_monitor_requires_both_task_starts_within60(self):
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);plan,binding,startup,ready=fixture(root);observer=m.Monitor.__new__(m.Monitor)
   observer.root=root;observer.plan=plan;observer.digest='a'*64;observer.output=root/'live_tracing';observer.output.mkdir();observer.clock=c;observer.startup_clock=startup
   (root/'detached_launch_000.json').write_text(json.dumps({'process':{k:binding['supervisor'][k] for k in ('pid','start_ticks')}}))
   (observer.output/'registration.json').write_text(json.dumps({'process':binding['watcher']}))
   c.create_grant(root/'timed_dispatch_grant.json',startup,binding,ready,[r.job_id(j) for j in plan['schedule']],1700000700.,700.,lambda _:True)
   with patch.object(m.time,'monotonic',return_value=761.):self.assertEqual(observer.clock_causes(),[{'code':'task_dispatch_deadline'}])

 def test_prepared_proof_requires_actual_checked_sources_and_registered_identity(self):
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);plan,binding,startup,ready=fixture(root);protocol=root/'plan.json';protocol.write_text(json.dumps(plan))
   for role,process in [('supervisor',identity(10)),*[(r.job_id(j),identity(i)) for j,i in zip(plan['schedule'],(21,22))]]:
    proof={'schema':'v41_rev14_full_prepared_verification_v1','role':role,'process':process,'protocol_sha256':r.sha(protocol),
     'authorization_sha256':'b'*64,'candidate_sha256':'c'*64,'host_namespace':plan['host_namespace'],
     'runtime_seal':{'path':'sealed','sha256':'f'*64},'dependency_sha256':{'source':'e'*64},'full_runtime_verified':True,
     'source_data_contracts_qualifier_readiness_verified':True,'fits':0,'api_calls':0,'task_inputs_copied':False,'model_extracted':False}
    plan.update(runtime_seal=proof['runtime_seal'],dependency_sha256=proof['dependency_sha256'])
    # The actual protocol digest is bound after its final complete bytes.
    protocol.write_text(json.dumps(plan));proof['protocol_sha256']=r.sha(protocol)
    pp=r.prepared_path(root,role,'verification');pp.write_text(json.dumps(proof));rp=r.prepared_path(root,role);rp.write_text(json.dumps({'role':role,'process':process,'verification_sha256':r.sha(pp)}))
    if role!='supervisor':r.registry_path(root,r.lookup_job(plan,role)).write_text(json.dumps({'process':{k:process[k] for k in ('pid','start_ticks')}}))
   records=r.prepared_records(protocol,plan);self.assertEqual(len(records),3)
   grant={'prepared':list(reversed(records))}
   with patch.object(r,'identity_alive',side_effect=AssertionError('Retired actors are allowed')):
    self.assertEqual(r.validate_terminal_prepared(protocol,plan,grant),records)
   completed=next(n for n in ast.parse((HERE/'run_v41_rev14_comparison.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='completed')
   self.assertTrue(any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='validate_terminal_prepared' for n in ast.walk(completed)))
   pp=r.prepared_path(root,'supervisor','verification');original=pp.read_text();pp.unlink()
   with self.assertRaises(FileNotFoundError):r.validate_terminal_prepared(protocol,plan,grant)
   pp.write_text(original)
   bad=json.loads(original);bad['full_runtime_verified']=False;pp.write_text(json.dumps(bad))
   with self.assertRaisesRegex(ValueError,'actual complete checks'):r.validate_terminal_prepared(protocol,plan,grant)
   rp=r.prepared_path(root,'supervisor');row=json.loads(rp.read_text());row['verification_sha256']=r.sha(pp);rp.write_text(json.dumps(row))
   with self.assertRaisesRegex(ValueError,'actual complete checks'):r.prepared_records(protocol,plan)
   pp.write_text(original);rp.unlink()
   with self.assertRaisesRegex(ValueError,'Terminal prepared'):r.validate_terminal_prepared(protocol,plan,grant)

 def test_unfulfilled_host_history_and_model_remain_exact(self):
  value=h.expected_transition(h.host());self.assertEqual(value['historical_identity_count'],617)
  self.assertEqual(value['unfulfilled_direct_authorization']['task_runners'],0)
  proof=p.constructor_equivalence();self.assertEqual(proof['changed_modules'],[]);self.assertEqual(proof['unchanged_modules'],58)
  self.assertEqual(proof['candidate_archive']['sha256'],r.CANDIDATE_SHA256)
  self.assertFalse(p.OUT.exists())

 def test_runtime_verify_is_before_ready_and_never_repeated_after_grant(self):
  source=(HERE/'run_v41_rev14_comparison.py').read_text();tree=ast.parse(source)
  f=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='dispatch_batches')
  self.assertFalse(any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='verify' for n in ast.walk(f)))
  self.assertIn("item['deadline_phase']=='preparing'",source)
  self.assertIn("item['deadline']=grant['hard_deadline_monotonic']",source)
  self.assertNotIn('dispatched + OUTER_WALL_SECONDS',ast.get_source_segment(source,f))

 def test_post_grant_missing_peer_causes_bounded_owned_abort_not_zero_fit_claim(self):
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);plan,binding,startup,ready=fixture(root);observer=m.Monitor.__new__(m.Monitor)
   observer.root=root;observer.plan=plan;observer.digest='a'*64;observer.output=root/'live_tracing';observer.output.mkdir();observer.clock=c;observer.startup_clock=startup
   (root/'detached_launch_000.json').write_text(json.dumps({'process':{k:binding['supervisor'][k] for k in ('pid','start_ticks')}}))
   (observer.output/'registration.json').write_text(json.dumps({'process':binding['watcher']}))
   tasks=[r.job_id(j) for j in plan['schedule']];grant=c.create_grant(root/'timed_dispatch_grant.json',startup,binding,ready,tasks,1700000700.,700.,lambda _:True)
   c.claim_dispatch(root/'dispatch_claims'/(tasks[0].replace('/','__')+'.json'),grant,startup,binding,tasks,tasks[0],identity(21),1700000701.,701.,lambda _:True)
   stopped=[];observer.owner=SimpleNamespace(roots=[identity(10)],refresh=lambda:[identity(10),identity(21),identity(22)],stop=lambda output,causes:stopped.append(causes))
   observer.scanner=SimpleNamespace(scan=lambda:[]);observer.chain_scanner=SimpleNamespace(scan=lambda:[])
   observer.shutdown=threading.Event();observer.failed=threading.Event();observer.armed=threading.Event();observer.atomic=lambda path,value:None
   with patch.object(m.time,'monotonic',return_value=761.):observer.run()
   self.assertTrue(observer.failed.is_set());self.assertEqual(stopped,[[{'code':'task_dispatch_deadline'}]])
   self.assertIn('may already train',r.design()['post_grant_partial_start_failure'])
   with self.assertRaises(c.StartupError):c.create_grant(root/'timed_dispatch_grant.json',startup,binding,ready,tasks,1700000761.,761.,lambda _:True)

 def test_constructor_bridge_is_evaluated_once_and_mutated_distinct_evidence_rejected(self):
  previous=p.previous_plan();inherited=r.read(previous['constructor_reuse']['path'])
  fake=SimpleNamespace(constructor_equivalence=Mock(return_value=inherited),previous_plan=lambda:{'prior':previous['prior']})
  with patch.object(p,'old_prerequisites',return_value=fake):
   proof=p.constructor_equivalence();self.assertEqual(fake.constructor_equivalence.call_count,1)
   self.assertEqual(proof['unchanged_modules'],58)
   for field in ('contracts_file','preparation','runtime_seal','prior'):
    changed=copy.deepcopy(previous);changed[field]['sha256']='0'*64
    with self.subTest(field=field),patch.object(p,'previous_plan',return_value=changed),self.assertRaises(ValueError):p.constructor_equivalence()
   changed=copy.deepcopy(previous);changed['constructor_reuse']['path']='/nonexistent/never-created-constructor-proof.json'
   with patch.object(p,'previous_plan',return_value=changed),self.assertRaisesRegex(ValueError,'Required sealed file is missing'):p.constructor_equivalence()

 def test_preparation_distinct_prior_and_runtime_pins_remain_required(self):
  previous=p.previous_plan();preparation=r.read(previous['preparation']['path'])
  helper=SimpleNamespace(validate_constructor_reuse=Mock(),previous_plan=lambda:previous)
  with patch.object(r,'load_module',return_value=helper):
   r.validate_preparation(preparation,{},previous['prior'],previous['runtime_seal']);self.assertEqual(helper.validate_constructor_reuse.call_count,1)
   for prior,runtime in [({**previous['prior'],'sha256':'0'*64},previous['runtime_seal']),
      (previous['prior'],{**previous['runtime_seal'],'sha256':'0'*64})]:
    with self.assertRaisesRegex(ValueError,'prior and runtime'):r.validate_preparation(preparation,{},prior,runtime)

 def test_conditional_permission_cannot_invent_new_consent_or_start_a_clock(self):
  previous=p.previous_plan();budget=previous['machine_budget'];workflow=p.VALIDATION/'user_workflow_authorization_001.json'
  budget={**budget,'unfulfilled_predecessor_authorization':previous['user_extension']['record'],
    'unfulfilled_predecessor_deadline_utc':previous['user_extension']['effective_deadline_utc']}
  with tempfile.TemporaryDirectory() as td:
   path=Path(td)/'permission.json'
   value={'schema':'v41_rev14_unfulfilled_workflow_permission_v1','authorization_origin':'existing_unfulfilled_direct_user_message',
    'original_user_workflow':r.file_record(workflow),'user_quote':'Проверить и затем запустить на 3 часа','candidate_sha256':r.CANDIDATE_SHA256,
    'protocol_output_directory':str(r.PROTOCOL_OUTPUT.resolve()),'new_human_answer_claimed':False,'existing_request_still_unfulfilled':True,
    'continuation_reviews':[r.file_record(p.VALIDATION/n) for n in ('orchestration_permission_continuation_review_001.json','independent_permission_continuation_scope_review_001.json')],
    'completed_bounded_validation':r.file_record(p.VALIDATION/'functional_validation_001.json'),
    'failed_preflight':r.file_record(p.PREVIOUS/'independent_launch_not_started_001.json'),
    'failed_preflight_review':r.file_record(p.PREVIOUS/'orchestration_startup_budget_incident_review_001.json'),
    'previous_authorization':budget['unfulfilled_predecessor_authorization'],'previous_fixed_deadline_utc':budget['unfulfilled_predecessor_deadline_utc'],
    'original_machine_started_utc':budget['machine_started_utc'],'original_deadline_utc':budget['deadline_utc'],
    'wave_count':1,'attempt_count':2,'attempt_seconds':10800,'engine_seconds':10620,'audit_seconds':300,'startup_seconds':900,
    'dispatch_allowance_seconds':60,'no_retry':True,'no_resume':True,'clock_started':False,'timed_grant_created':False,
    'created_utc':datetime.now(timezone.utc).isoformat()}
   archive={'sha256':r.CANDIDATE_SHA256};path.write_text(json.dumps(value))
   with patch.object(r,'USER_EXTENSION_PATH',path):
    result=r.validate_user_extension(path,archive,budget);self.assertTrue(result['timed_grant_required'])
    for key,val in [('new_human_answer_claimed',True),('existing_request_still_unfulfilled',False),('startup_seconds',300),
       ('clock_started',True),('extension_started_utc',value['created_utc']),('user_quote','invented consent')]:
     changed={**value,key:val};path.write_text(json.dumps(changed))
     with self.subTest(key=key),self.assertRaises(ValueError):r.validate_user_extension(path,archive,budget)

 def test_both_stub_groups_retirement_preserves_original_failure(self):
  rows,proofs=p.startup_test_retirement(h.host());self.assertEqual(len(rows),10)
  self.assertEqual(len({h.identity_key(row) for row in rows}),10)
  self.assertIn(str(p.VALIDATION/'independent_startup_handshake_result_review_002.json'),proofs)
  with patch.object(h,'current_identity_present',return_value=True),patch.object(p,'host_helper',return_value=h),self.assertRaises(ValueError):p.startup_test_retirement(h.host())

if __name__=='__main__':unittest.main(verbosity=2)
