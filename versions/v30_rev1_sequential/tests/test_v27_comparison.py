"""Synthetic protocol/process tests; no ML, provider calls or external labels."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

HERE=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('v27_comparison_tests',HERE/'scripts/run_v27_comparison.py')
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
# A temporary development checkout has only new files; runtime helpers remain
# the exact immutable originals. The installed runner naturally resolves ROOT.
if not (r.ROOT/'experiments/v26_20261023/comparison_hourly/comparison_plan.json').exists():
    r.ROOT=Path('/home/lockr/projects/FrankenML_AlphaFuture2026')


def write_new(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream)


def base_stub():
    return SimpleNamespace(write_new=write_new,legacy=SimpleNamespace(utc=lambda:'fixed-test-time'),safe_error=lambda exc:str(exc))


class V27ProtocolTests(unittest.TestCase):
    def test_four_jobs_no_control_fits_two_identical_resource_pools(self):
        jobs=r.schedule()
        self.assertEqual(len(jobs),4)
        self.assertEqual({j['case'] for j in jobs},set(r.CASES))
        self.assertEqual({j['arm'] for j in jobs},{'v27'})
        for batch in (0,1):
            pair=[j for j in jobs if j['batch']==batch]
            self.assertEqual(len(pair),2)
            self.assertFalse(set(pair[0]['cpus']) & set(pair[1]['cpus']))
        self.assertEqual(r.SETTINGS['seconds'],3600)
        self.assertEqual(r.SETTINGS['trial_seconds'],720)
        self.assertEqual(r.SETTINGS['memory_mb'],24576)
        self.assertEqual(r.SETTINGS['threads'],8)

    def test_environment_matches_frozen_modern_arm_and_ignores_inherited_caps(self):
        old=r.legacy();directory=Path('/tmp/v27_synthetic_env')
        provider={'OPENAI_API_KEY':'test_secret_never_saved','OPENAI_MODEL':'mimo-v2.6-flash','OPENAI_BASE_URL':'https://example.org/v1'}
        plan={'provider':{'provider_headers':'opencode_go'}}
        with patch.dict(os.environ,{'FRANKEN_LLM_CONTEXT_CHARS':'1','FRANKEN_MAX_TRIALS':'1',
            'FRANKEN_LLM_MAX_CALLS':'0','FRANKEN_LLM_EXECUTION':'sync','OPENAI_MODEL':'wrong'}):
            env=r.environment(plan,directory,'v27',provider_env=provider)
            expected=old.environment({**plan,'arm_context':{'v26':old.ARM_CONTEXT['v26']}},directory,'v26',provider_env=provider)
        self.assertEqual(env,expected)
        self.assertNotIn('FRANKEN_LLM_CONTEXT_CHARS',env)
        self.assertEqual(env['FRANKEN_LLM'],'1')
        self.assertEqual(env['FRANKEN_LLM_EXECUTION'],'async')
        self.assertEqual(env['FRANKEN_LLM_MAX_CALLS'],'1000')
        self.assertEqual(env['FRANKEN_LLM_MAX_TOKENS'],'16000000')

    def test_constructor_environment_contains_no_secret_aliases(self):
        with patch.dict(os.environ,{'OPENAI_API_KEY':'secret','FRANKEN_LLM_API_KEY':'other'}):
            env=r.environment({'provider':{'provider_headers':'opencode_go'}},Path('/tmp/fixture'),'v27',constructor=True)
        self.assertFalse(any(k.startswith('OPENAI_') or 'API_KEY' in k for k in env))

    def test_private_adapter_does_not_modify_old_runner_globals_or_bytes(self):
        source=r.ROOT/'scripts/run_v26_comparison.py';before=r.sha(source)
        first=r.legacy();adapted=r.executor();second=r.legacy()
        self.assertEqual(first.ARMS,second.ARMS)
        self.assertEqual(len(first.ARMS),4)
        self.assertEqual(adapted.ARMS,('v27',))
        self.assertIs(adapted.verify,r.verify)
        self.assertIs(adapted.agent_evidence,r.agent_evidence)
        self.assertIs(adapted.evaluate,r.evaluate)
        self.assertEqual(r.sha(source),before)

    def test_all_new_audit_helpers_and_tests_are_sealed_transitively(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for name in ('scripts/audit_v27_ensembles.py','scripts/audit_v27_failure_feedback.py',
                         'tests/test_v27_comparison.py','tests/test_audit_v27_ensembles.py',
                         'tests/test_audit_v27_failure_feedback.py'):
                path=root/name;path.parent.mkdir(exist_ok=True);path.write_text('fixture')
            prior={'dependency_sha256':{'old-frozen-file':'old-digest'}}
            with patch.object(r,'ROOT',root):
                first=r.dependencies(prior)
                helper=root/'scripts/audit_v27_failure_feedback.py'
                self.assertEqual(first[str(helper)],r.sha(helper))
                helper.write_text('changed')
                self.assertNotEqual(first,r.dependencies(prior))
                helper.unlink()
                with self.assertRaisesRegex(ValueError,'Missing new sealed dependency'):
                    r.dependencies(prior)
            self.assertEqual(prior,{'dependency_sha256':{'old-frozen-file':'old-digest'}})

    def test_exact_candidate_and_predecessor_pins_fail_before_opening_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            fake=Path(folder)/'fake';fake.write_text('unapproved')
            with self.assertRaisesRegex(ValueError,'exact approved'):
                r.archive_record(fake)
            with self.assertRaisesRegex(ValueError,'exact frozen'):
                r.predecessor(fake)

    def test_projection_uses_new_archive_contract_without_mutating_plan(self):
        plan={'archives':{'v27':{'sha256':'new'}},'contracts':{'v27':{'case':'new-split'}},
              'arm_context':{'v27':{}},'settings':copy.deepcopy(r.SETTINGS)}
        before=copy.deepcopy(plan)
        result=r.projected_plan(plan)
        self.assertEqual(plan,before)
        self.assertEqual(result['archives'],{'v26':{'sha256':'new'}})
        self.assertEqual(result['contracts'],{'v26':{'case':'new-split'}})

    def test_predecessor_readiness_requires_all_receipts_even_failed_and_no_live_process(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);protocol=root/'plan.json'
            jobs=[{'arm':f'a{i//4}','case':f'c{i%4}'} for i in range(16)]
            write_new(protocol,{'schedule':jobs})
            digest=r.sha(protocol);plan={'predecessor':{'protocol':str(protocol)}}
            write_new(root/'detached_launch_000.json',{'plan_sha256':digest,'process':{'pid':99}})
            (root/'launch_records').mkdir()
            write_new(root/'all_phase_completed.json',{'all_phase_attempts_completed':True,'attempt_count':16})
            for job in jobs:
                directory=root/'runs'/job['arm']/job['case'];directory.mkdir(parents=True)
                write_new(directory/'harness_receipt.json',{'completed':True,'job':job,'plan_sha256':digest,'passed':False})
            old=SimpleNamespace(active_process=lambda row:False)
            with patch.object(r,'PRIOR_PLAN_SHA',digest),patch.object(r,'legacy',return_value=old),patch.object(r,'assert_process_namespace'):
                self.assertTrue(r.predecessor_ready(plan,verify_artifacts=False))
                with patch.object(old,'active_process',return_value=True):
                    self.assertFalse(r.predecessor_ready(plan,verify_artifacts=False))
                (root/'runs'/'a3'/'c3'/'harness_receipt.json').unlink()
                with self.assertRaises(FileNotFoundError):r.predecessor_ready(plan,verify_artifacts=False)

    def test_dead_incomplete_predecessor_cannot_be_treated_as_idle(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);protocol=root/'plan.json';write_new(protocol,{'schedule':[]})
            digest=r.sha(protocol)
            write_new(root/'detached_launch_000.json',{'plan_sha256':digest,'process':None})
            with patch.object(r,'PRIOR_PLAN_SHA',digest),patch.object(r,'assert_process_namespace'),\
                 patch.object(r,'legacy',return_value=SimpleNamespace(active_process=lambda row:False)):
                with self.assertRaisesRegex(ValueError,'exited incomplete'):
                    r.predecessor_ready({'predecessor':{'protocol':str(protocol)}},verify_artifacts=False)

    def test_combined_barrier_rejects_old_pending_or_any_missing_new_receipt(self):
        with patch.object(r,'predecessor_ready',return_value=False),patch.object(r,'completed') as current:
            with self.assertRaisesRegex(ValueError,'sixteen-attempt'):
                r.require_combined_barrier(Path('/tmp/no-real-plan'),{},None)
            current.assert_not_called()
        with patch.object(r,'predecessor_ready',return_value=True),patch.object(r,'completed',return_value={'one':{}}):
            with self.assertRaisesRegex(ValueError,'four V27'):
                r.require_combined_barrier(Path('/tmp/no-real-plan'),{},None)

    def test_run_and_suite_cannot_bypass_predecessor_queue(self):
        for method in (r.run,r.suite):
            with patch.object(r,'verify',return_value=({},None)),patch.object(r,'predecessor_ready',return_value=False),patch.object(r,'executor') as executor:
                with self.subTest(method=method.__name__),self.assertRaises(ValueError):
                    method(SimpleNamespace(protocol=Path('/tmp/fixture')))
                executor.assert_not_called()

    def test_provider_mismatch_precedes_lock_log_or_process_creation(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);protocol=root/'plan.json';protocol.write_text('{}')
            old=SimpleNamespace(credential_environment=lambda path:{'OPENAI_API_KEY':'never_saved'},
                                public_provider_identity=lambda env:{'model':'wrong'})
            with patch.object(r,'verify',return_value=({'provider':{'model':'expected'}},base_stub())),\
                 patch.object(r,'legacy',return_value=old),patch.object(r.subprocess,'Popen') as child:
                with self.assertRaisesRegex(ValueError,'envmap differs'):
                    r.launch(SimpleNamespace(protocol=protocol,credentials_env_file=root/'private.json'))
                child.assert_not_called()
                self.assertEqual({p.name for p in root.iterdir()},{'plan.json'})

    def test_unresolved_launch_intent_prevents_duplicate_process(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);protocol=root/'plan.json';protocol.write_text('{}')
            (root/'queue_launch_intent.json').write_text('{}')
            old=SimpleNamespace(credential_environment=lambda path:{},public_provider_identity=lambda env:{})
            with patch.object(r,'verify',return_value=({'provider':{}},base_stub())),patch.object(r,'legacy',return_value=old),\
                 patch.object(r,'assert_process_namespace'),patch.object(r.subprocess,'Popen') as child:
                with self.assertRaisesRegex(ValueError,'Already launched'):
                    r.launch(SimpleNamespace(protocol=protocol,credentials_env_file=root/'private.json'))
                child.assert_not_called()

    def test_launch_creates_one_registered_queue_without_saving_secret(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);protocol=root/'plan.json';protocol.write_text('{}')
            old=SimpleNamespace(credential_environment=lambda path:{'OPENAI_API_KEY':'credential-canary'},
                public_provider_identity=lambda env:{'model':'mimo'},process_identity=lambda pid:{'pid':pid,'start_ticks':'1'})
            with patch.object(r,'verify',return_value=({'provider':{'model':'mimo'}},base_stub())),\
                 patch.object(r,'legacy',return_value=old),patch.object(r,'assert_process_namespace'),\
                 patch.object(r.subprocess,'Popen',return_value=SimpleNamespace(pid=123)) as child:
                self.assertEqual(r.launch(SimpleNamespace(protocol=protocol,credentials_env_file=root/'private.json')),0)
            self.assertEqual(child.call_count,1)
            self.assertEqual(r.read(root/'queued_launch.json')['process']['pid'],123)
            for path in root.glob('*.json'):
                self.assertNotIn('credential-canary',path.read_text())
            self.assertNotIn('credential-canary',str(child.call_args))

    def test_unauthorized_or_repeated_queue_worker_cannot_launch_suite(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);protocol=root/'plan.json';protocol.write_text('{}')
            record={'process':{'pid':1},'plan_sha256':r.sha(protocol),'runner_sha256':r.sha(r.__file__)}
            write_new(root/'queued_launch.json',record)
            old=SimpleNamespace(process_identity=lambda pid:{'pid':2})
            with patch.object(r,'verify',return_value=({},base_stub())),patch.object(r,'legacy',return_value=old),\
                 patch.object(r,'assert_process_namespace'),patch.object(r.subprocess,'Popen') as child:
                with self.assertRaisesRegex(ValueError,'registered unchanged'):
                    r.queue(SimpleNamespace(protocol=protocol,credentials_env_file=root/'private.json'))
                child.assert_not_called()
            old.process_identity=lambda pid:{'pid':1}
            (root/'queue_attempt_started.json').write_text('{}')
            with patch.object(r,'verify',return_value=({},base_stub())),patch.object(r,'legacy',return_value=old),\
                 patch.object(r,'assert_process_namespace'),patch.object(r.subprocess,'Popen') as child:
                with self.assertRaisesRegex(ValueError,'already attempted'):
                    r.queue(SimpleNamespace(protocol=protocol,credentials_env_file=root/'private.json'))
                child.assert_not_called()

    def test_host_namespace_and_boot_are_both_bound_to_execution(self):
        identity={'pid_namespace':'pid:[host]','boot_id':'boot-A','pid1_comm':'systemd'}
        with patch.object(r,'namespace_identity',return_value=identity):
            r.assert_process_namespace({'host_namespace':identity})
            for field,value in [('pid_namespace','pid:[sandbox]'),('boot_id','boot-B')]:
                frozen={**identity,field:value}
                with self.subTest(field=field),self.assertRaisesRegex(ValueError,'differs from frozen host'):
                    r.assert_process_namespace({'host_namespace':frozen})
        sandbox={**identity,'pid1_comm':'codex-sandbox'}
        with patch.object(r,'namespace_identity',return_value=sandbox),self.assertRaisesRegex(ValueError,'sandbox PID1'):
            r.assert_process_namespace({'host_namespace':sandbox})

    def test_missing_control_comparison_is_explicitly_unavailable_without_rescore(self):
        with tempfile.TemporaryDirectory() as folder:
            protocol=Path(folder)/'old-plan.json';protocol.write_text('{}')
            with patch.object(r,'predecessor') as earlier:
                result,binding=r.load_control_comparison({'predecessor':{'protocol':str(protocol)}})
            self.assertIsNone(result)
            self.assertFalse(binding['available'])
            self.assertTrue(binding['integrity_passed'])
            self.assertIn('no_control_rescoring',binding['reason'])
            earlier.assert_not_called()

    def test_queue_wait_receipt_and_sanitized_failure_precede_model_launch(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);protocol=root/'plan.json';protocol.write_text('{}')
            record={'process':{'pid':1},'plan_sha256':r.sha(protocol),'runner_sha256':r.sha(r.__file__)}
            write_new(root/'queued_launch.json',record)
            old=SimpleNamespace(process_identity=lambda pid:{'pid':1})
            with patch.object(r,'verify',return_value=({},base_stub())),patch.object(r,'legacy',return_value=old),\
                 patch.object(r,'assert_process_namespace'),patch.object(r,'predecessor_ready',return_value=False),\
                 patch.object(r.time,'sleep',side_effect=RuntimeError('synthetic wait interruption')),\
                 patch.object(r.subprocess,'Popen') as child:
                with self.assertRaisesRegex(RuntimeError,'V27 queue failed'):
                    r.queue(SimpleNamespace(protocol=protocol,credentials_env_file=root/'private.json'))
            child.assert_not_called()
            waiting=r.read(root/'queue_wait_started.json')
            self.assertEqual(waiting['model_fits_started'],0)
            self.assertEqual(waiting['predecessor_terminal_receipts_required'],16)
            self.assertEqual(r.read(root/'queue_failed.json')['cause'],'synthetic wait interruption')

    def test_outer_evaluator_cannot_start_before_combined_barrier(self):
        with tempfile.TemporaryDirectory() as folder:
            protocol=Path(folder)/'plan.json';protocol.write_text('{}')
            with patch.object(r,'verify',return_value=({},base_stub())),\
                 patch.object(r,'require_combined_barrier',side_effect=ValueError('missing attempt')),\
                 patch.object(r,'load_control_comparison') as control:
                with self.assertRaisesRegex(ValueError,'missing attempt'):
                    r.evaluate(SimpleNamespace(protocol=protocol))
                control.assert_not_called()
                self.assertFalse((protocol.parent/'evaluation_started.json').exists())

    def test_exclusive_evaluation_marker_precedes_control_scores_and_outer_arrays(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);protocol=root/'plan.json';protocol.write_text('{}')
            (root/'evaluation_started.json').write_text('{}')
            with patch.object(r,'verify',return_value=({},base_stub())),patch.object(r,'require_combined_barrier',return_value={}),\
                 patch.object(r,'load_control_comparison') as control:
                with self.assertRaises(FileExistsError):r.evaluate(SimpleNamespace(protocol=protocol))
                control.assert_not_called()

    def test_evaluator_scores_valid_new_publications_without_control_and_only_once(self):
        import numpy as np
        import pandas as pd
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);protocol=root/'plan.json';protocol.write_text('{}')
            plan={'cases':{}};outcomes={}
            for index,name in enumerate(r.CASES):
                case_dir=root/name;(case_dir/'data').mkdir(parents=True)
                (case_dir/'data/train.csv').write_text('id,target\n0,0\n1,1\n')
                labels=root/(name+'.npz');np.savez(labels,y_true=np.array([0.,1.]),row_ids=np.array(['x','y']))
                metric='rmse' if index%2==0 else 'macro_f1'
                plan['cases'][name]={'path':str(case_dir),'evaluator_path':str(labels),
                    'metadata':{'metric':metric,'id_columns':['id']}}
                receipt={'passed':index!=0,'checks':{'preserved_failure':index!=0},'error':None,
                    'resource_usage':{'supervised_wall_seconds':20.},'prediction_path':str(case_dir/'submission.csv'),
                    'prediction_sha256':'saved-prediction'}
                evidence={'activity':{'actual_llm_treatment':{'passed':True}},'ensemble_audit':{'integrity':{'passed':True}}}
                outcomes['v27/'+name]={'receipt':receipt,'receipt_sha256':'saved-receipt','evidence':evidence}
            base=base_stub()
            def metric_values(meta,*args):
                self.assertTrue((root/'evaluation_started.json').exists())
                return {meta['metric']:3. if meta['metric']=='rmse' else .6}
            base.scoring=SimpleNamespace(prediction_frame=lambda *args:(pd.DataFrame({'prediction':[0.,1.]}),
                pd.DataFrame({'id':['x','y']}),None,['prediction']),metric_values=metric_values)
            original=r.legacy()
            old=SimpleNamespace(diagnostic_scoring_allowed=lambda *args:True,normalized_gain=original.normalized_gain)
            real_load=np.load;reads=[]
            def tracked_load(*args,**kwargs):
                self.assertTrue((root/'evaluation_started.json').exists())
                reads.append(str(args[0]));return real_load(*args,**kwargs)
            absent=(None,{'available':False,'integrity_passed':True,'reason':'predecessor_comparison_absent_no_control_rescoring'})
            with patch.object(r,'verify',return_value=(plan,base)),patch.object(r,'require_combined_barrier',return_value=outcomes),\
                 patch.object(r,'load_control_comparison',return_value=absent),patch.object(r,'legacy',return_value=old),\
                 patch.object(np,'load',side_effect=tracked_load):
                self.assertEqual(r.evaluate(SimpleNamespace(protocol=protocol)),1)
                self.assertEqual(len(reads),4)
                with self.assertRaises(FileExistsError):r.evaluate(SimpleNamespace(protocol=protocol))
                self.assertEqual(len(reads),4)
            result=r.read(root/'comparison.json')
            self.assertEqual(result['passed_attempts'],3)
            self.assertIsNone(result['aggregate']['mean_normalized_error_gain_vs_v26'])
            self.assertTrue(all(row['arms']['v27']['outer_metrics'] for row in result['cases']))
            self.assertTrue(all(row['arms']['v26']['metrics_status']=='unavailable' for row in result['cases']))
            self.assertEqual(result['cases'][0]['arms']['v27']['metrics_status'],'diagnostic_unqualified')
            self.assertEqual(result['cases'][0]['arms']['v27']['failed_checks'],['preserved_failure'])

    def test_diagnostic_metrics_retained_without_qualified_pair_or_raw_metric_averaging(self):
        for metric,current,control in [('rmse',90.,100.),('macro_f1',.91,.9)]:
            result=r.comparison_gain({'passed':False,'metrics_status':'diagnostic_unqualified','outer_metrics':{metric:current}},
                {'passed':True,'metrics_status':'qualified_live_llm','outer_metrics':{metric:control}},metric)
            self.assertAlmostEqual(result['gain'],.1)
            self.assertTrue(result['available'])
            self.assertFalse(result['qualified_live_pair'])
        unavailable=r.comparison_gain({'outer_metrics':{}},{'outer_metrics':{'rmse':1}},'rmse')
        self.assertFalse(unavailable['available'])


if __name__=='__main__':unittest.main()
