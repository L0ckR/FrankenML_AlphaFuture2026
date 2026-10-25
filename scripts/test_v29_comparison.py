"""Independent synthetic protocol checks. No fits, providers or external labels."""
from __future__ import annotations
import copy
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('independent_v29_runner', HERE/'run_v29_comparison.py')
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


class V29ComparisonTests(unittest.TestCase):
    def test_schedule_contains_all_twelve_attempts_with_balanced_order_and_disjoint_pools(self):
        jobs = r.schedule()
        self.assertEqual(r.ARMS, ('v22', 'v28', 'v29'))
        self.assertEqual(len(jobs), 12)
        self.assertEqual({(j['arm'], j['case']) for j in jobs},
            {(arm, case) for arm in r.ARMS for case in r.CASES})
        self.assertEqual(len(set(j['case'] for j in jobs)), 4)
        for batch in {j['batch'] for j in jobs}:
            pair = [j for j in jobs if j['batch'] == batch]
            self.assertEqual(len(pair), 2)
            self.assertEqual(len(pair[0]['cpus']), 8)
            self.assertEqual(len(pair[1]['cpus']), 8)
            self.assertFalse(set(pair[0]['cpus']) & set(pair[1]['cpus']))
        self.assertEqual(r.SETTINGS['seconds'], 3600)
        self.assertEqual(r.SETTINGS['memory_mb'], 24576)
        self.assertEqual(r.SETTINGS['threads'], 8)
        positions={arm:[0,0,0] for arm in r.ARMS}
        for case in r.CASES:
            case_jobs=[j for j in jobs if j['case']==case]
            self.assertEqual(len({tuple(j['cpus']) for j in case_jobs}),1)
            for position,job in enumerate(case_jobs):positions[job['arm']][position]+=1
        for counts in positions.values():self.assertLessEqual(max(counts)-min(counts),1)

    def test_arm_environments_cannot_inherit_async_or_disable_llm(self):
        provider = {'OPENAI_API_KEY': 'synthetic-secret-never-saved',
            'OPENAI_BASE_URL': 'https://example.invalid/v1', 'OPENAI_MODEL': 'mimo-v2.6-flash'}
        plan = {'provider': {'provider_headers': 'opencode_go'}}
        with patch.dict(os.environ, {'FRANKEN_LLM_EXECUTION': 'async', 'FRANKEN_LLM': '0',
                'FRANKEN_LLM_MAX_CALLS': '1', 'FRANKEN_LLM_CONTEXT_CHARS': '8000',
                'FRANKEN_LLM_CONTEXT_TOKENS': '9000', 'FRANKEN_LLM_REPLY_RESERVE_TOKENS': '1',
                'FRANKEN_MAX_TRIALS': '1', 'FRANKEN_LLM_API_KEY': 'other-private-value'}):
            modern = r.environment(plan, Path('/tmp/synthetic-v28'), 'v28', provider_env=provider)
            newest = r.environment(plan, Path('/tmp/synthetic-v29'), 'v29', provider_env=provider)
            legacy = r.environment(plan, Path('/tmp/synthetic-v22'), 'v22', provider_env=provider)
        for env in (modern, newest, legacy):
            self.assertEqual(env['FRANKEN_LLM_EXECUTION'], 'sync')
            self.assertEqual(env['FRANKEN_LLM'], '1')
            self.assertEqual(env['FRANKEN_LLM_MAX_CALLS'], '1000')
            self.assertEqual(env['FRANKEN_SECONDS'], '3600')
            self.assertEqual(env['FRANKEN_THREADS'], '8')
            self.assertEqual(env['FRANKEN_MEMORY_MB'], '24576')
            self.assertEqual(env['FRANKEN_REFIT'], '1')
            self.assertEqual(env['PYTHONDONTWRITEBYTECODE'], '1')
            self.assertNotIn('FRANKEN_LLM_API_KEY', env)
            self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'')
            self.assertEqual(env['HF_HUB_OFFLINE'],'1')
        self.assertEqual(modern['FRANKEN_BUDGET_MODE'], 'time')
        self.assertEqual(modern['FRANKEN_LLM_CONTEXT_TOKENS'], '65536')
        self.assertEqual(modern['FRANKEN_LLM_REPLY_RESERVE_TOKENS'], '8192')
        self.assertNotIn('FRANKEN_LLM_CONTEXT_CHARS', modern)
        self.assertEqual(legacy['FRANKEN_BUDGET_MODE'], 'count')
        self.assertEqual(legacy['FRANKEN_LLM_CONTEXT_CHARS'], '18000')
        self.assertNotIn('FRANKEN_LLM_CONTEXT_TOKENS', legacy)
        self.assertNotIn('FRANKEN_LLM_REPLY_RESERVE_TOKENS', legacy)
        self.assertEqual({k:v for k,v in newest.items() if k.startswith('FRANKEN_')},
                         {k:v for k,v in modern.items() if k.startswith('FRANKEN_')})

    def test_constructor_environment_is_credential_free_for_both_arms(self):
        plan = {'provider': {'provider_headers': 'opencode_go'}}
        for arm in r.ARMS:
            with self.subTest(arm=arm), patch.dict(os.environ,
                    {'OPENAI_API_KEY': 'private-canary', 'FRANKEN_LLM_API_KEY': 'private-alias'}):
                env = r.environment(plan, Path('/tmp/synthetic-constructor'), arm, constructor=True)
            self.assertFalse(any('API_KEY' in key or key.startswith('OPENAI_') for key in env))
            self.assertNotIn('private-canary', json.dumps(env))
            self.assertEqual(env['FRANKEN_LLM'], '1', 'Constructor matches intended active-LLM configuration')

    def test_each_new_arm_projection_preserves_its_exact_archive_and_contract(self):
        old = r.legacy()
        before = copy.deepcopy(old.ARM_MODE)
        plan = {'archives': {'v22': {'sha256': 'old'}, 'v28': {'sha256': 'previous'},'v29':{'sha256':'new'}},
            'contracts': {'v22': {'case': 'old-split'}, 'v28': {'case': 'previous-split'},'v29':{'case':'new-split'}},
            'settings': copy.deepcopy(r.SETTINGS), 'arm_context': {
                'v22': copy.deepcopy(old.ARM_CONTEXT['v22']),
                'v28': copy.deepcopy(old.ARM_CONTEXT['v26'])}}
        original = copy.deepcopy(plan)
        for arm in r.ARMS:
            projected = r.projected_plan(plan,arm)
            self.assertEqual(plan, original)
            self.assertEqual(projected['archives']['v26'], plan['archives'][arm])
            self.assertEqual(projected['contracts']['v26'], plan['contracts'][arm])
        self.assertEqual(r.legacy().ARM_MODE, before)
        self.assertEqual(old.ARM_MODE['v26']['execution'], 'async')
        self.assertEqual(old.ARM_MODE['v22']['execution'], 'sync')

    def test_explicit_sync_proof_rejects_wrong_version_async_and_missing_controller(self):
        with tempfile.TemporaryDirectory() as folder:
            work=Path(folder)
            summary={'architecture':'sequential_v29','execution':'sync','concurrent_planning':False,
                'stop_reason':'finalization_reserve','phase_counts':{'primary_fit':3}}
            (work/'sequential_search.json').write_text(json.dumps(summary))
            report={'architecture':'sequential_v29','harness':{'execution':'sync','enabled':False},
                'sequential_search':copy.deepcopy(summary)}
            self.assertTrue(r.synchronous_audit(work,report,{'llm_execution':'sync'},'v29')['passed'])
            self.assertFalse(r.synchronous_audit(work,report,{'llm_execution':'sync'},'v28')['passed'])
            self.assertFalse(r.synchronous_audit(work,report,{'llm_execution':'async'},'v29')['passed'])
            changed=copy.deepcopy(report);changed['sequential_search']['phase_counts']['primary_fit']=4
            self.assertFalse(r.synchronous_audit(work,changed,{'llm_execution':'sync'},'v29')['passed'])
            (work/'harness_events.jsonl').write_text('{}\n')
            self.assertFalse(r.synchronous_audit(work,report,{'llm_execution':'sync'},'v29')['passed'])
            (work/'harness_events.jsonl').unlink();(work/'sequential_search.json').unlink()
            self.assertFalse(r.synchronous_audit(work,report,{'llm_execution':'sync'},'v29')['passed'])

    def test_barrier_requires_exact_twelve_keys_and_does_not_drop_failed_attempts(self):
        expected={a+'/'+c:{'receipt':{'passed':False}} for a in r.ARMS for c in r.CASES}
        with patch.object(r,'completed',return_value=expected):
            self.assertEqual(r.require_barrier(Path('/tmp/synthetic-plan'),{},None),expected)
        invalid=[dict(list(expected.items())[:-1]),{**expected,'unexpected/case':{}},
            {**dict(list(expected.items())[:-1]),'wrong/case':{}}]
        for outcomes in invalid:
            with self.subTest(keys=list(outcomes)),patch.object(r,'completed',return_value=outcomes),self.assertRaises(ValueError):
                r.require_barrier(Path('/tmp/synthetic-plan'),{},None)

    def test_completed_verifies_actual_arm_archive_not_projected_slot(self):
        plan={'archives':{'v22':{'sha256':'old'},'v28':{'sha256':'previous'},'v29':{'sha256':'new'}}}
        outcomes={arm+'/case':{'receipt':{'job':{'arm':arm},'archive':copy.deepcopy(plan['archives'][arm])}}
                  for arm in r.ARMS}
        base=SimpleNamespace(completed=lambda *args:copy.deepcopy(outcomes))
        self.assertEqual(r.completed(Path('/tmp/synthetic-plan'),plan,base),outcomes)
        outcomes['v28/case']['receipt']['archive']={'sha256':'old'}
        with self.assertRaisesRegex(ValueError,'archive differs'):
            r.completed(Path('/tmp/synthetic-plan'),plan,base)

    def test_evaluation_does_not_create_marker_before_twelve_receipt_barrier(self):
        with tempfile.TemporaryDirectory() as folder:
            protocol=Path(folder)/'plan.json';protocol.write_text('{}')
            writes=[]
            base=SimpleNamespace(write_new=lambda *a:writes.append(a))
            with patch.object(r,'verify',return_value=({},base)),patch.object(r,'require_barrier',side_effect=ValueError('missing receipt')):
                with self.assertRaisesRegex(ValueError,'missing receipt'):
                    r.evaluate(SimpleNamespace(protocol=protocol))
            self.assertEqual(writes,[])

    def test_evaluation_is_exclusive_before_any_array_import_or_read(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);protocol=root/'plan.json';protocol.write_text('{}')
            marker=root/'evaluation_started.json';marker.write_text('retained original marker')
            def exclusive(path,value):
                with Path(path).open('x') as stream:json.dump(value,stream)
            base=SimpleNamespace(write_new=exclusive,legacy=SimpleNamespace(utc=lambda:'synthetic'))
            outcomes={a+'/'+c:{'receipt_sha256':'hash'} for a in r.ARMS for c in r.CASES}
            with patch.object(r,'verify',return_value=({},base)),patch.object(r,'require_barrier',return_value=outcomes):
                with self.assertRaises(FileExistsError):r.evaluate(SimpleNamespace(protocol=protocol))
            self.assertEqual(marker.read_text(),'retained original marker')

    def test_global_recommendation_requires_all_treatments_and_ties_retain_control(self):
        rows=[{'case':case,'arms':{a:{'metrics_status':'qualified_live_llm'} for a in r.ARMS},
               'normalized_error_gain_vs_v22':{a:{'available':True,'gain':g}
                   for a,g in [('v22',0.),('v28',.1),('v29',.2)]}} for case in r.CASES]
        self.assertEqual(r.selection(rows)['recommended_arm'],'v29')
        rows[0]['arms']['v29']['metrics_status']='diagnostic_unqualified'
        self.assertEqual(r.selection(rows)['recommended_arm'],'v28')
        rows[0]['arms']['v28']['metrics_status']='diagnostic_unqualified'
        self.assertEqual(r.selection(rows)['recommended_arm'],'v22')
        rows[0]['arms']['v22']['metrics_status']='unavailable'
        self.assertIsNone(r.selection(rows)['recommended_arm'])
        for row in rows:
            row['arms']={a:{'metrics_status':'qualified_live_llm'} for a in r.ARMS}
            for a in r.ARMS:row['normalized_error_gain_vs_v22'][a]['gain']=0.
        self.assertEqual(r.selection(rows)['recommended_arm'],'v22')
        self.assertFalse(r.selection(rows)['per_dataset_routing'])
        with self.assertRaises(ValueError):r.selection(rows[:-1])
        for row in rows:
            for a in ('v28','v29'):row['normalized_error_gain_vs_v22'][a]['gain']=.1
        self.assertEqual(r.selection(rows)['recommended_arm'],'v28')
        self.assertEqual(r.selection(rows)['global_winners'],['v28','v29'])

    def test_suite_refuses_resume_without_entering_reused_executor(self):
        with patch.object(r,'verify',return_value=({},None)),patch.object(r,'assert_process_namespace'),patch.object(r,'executor') as executor:
            with self.assertRaisesRegex(ValueError,'resume/retry'):
                r.suite(SimpleNamespace(protocol=Path('/tmp/synthetic-plan'),resume=True))
            executor.assert_not_called()

    def test_preexisting_launch_intent_prevents_new_process_without_logging_credentials(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);protocol=root/'plan.json';protocol.write_text('{}')
            (root/'launch_intent.json').write_text('{}')
            old=SimpleNamespace(credential_environment=lambda path:{'OPENAI_API_KEY':'synthetic-secret'},
                public_provider_identity=lambda env:{'model':'mimo'},resource_preflight=lambda:None)
            with patch.object(r,'verify',return_value=({'provider':{'model':'mimo'}},None)),patch.object(r,'legacy',return_value=old),\
                 patch.object(r,'assert_process_namespace'),patch.object(r.subprocess,'Popen') as child:
                with self.assertRaisesRegex(ValueError,'Already launched'):
                    r.launch(SimpleNamespace(protocol=protocol,credentials_env_file=root/'private.json'))
                child.assert_not_called()
            self.assertFalse(any('synthetic-secret' in p.read_text() for p in root.glob('*.json')))

    def test_unknown_arm_cannot_use_a_default_version_route(self):
        with self.assertRaises((ValueError, KeyError)):
            r.environment({'provider': {'provider_headers': 'opencode_go'}},
                Path('/tmp/synthetic-invalid-arm'), 'unknown', constructor=True)

    def test_shared_runtime_is_independent_of_historical_runtime_and_binds_candidate(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);runtime=root/'cpu-runtime';runtime.mkdir()
            manifest=root/'runtime.json'
            data={'base_venv':str(runtime),'deps_path':None,
                  'source_archive':{'sha256':r.CANDIDATE_SHA}}
            manifest.write_text(json.dumps(data))
            base=SimpleNamespace(verify_runtime=Mock())
            with patch.object(r,'RUNTIME',runtime),patch.object(r.sys,'prefix',str(runtime)):
                receipt=r.runtime_identity(manifest,base,full=True)
                self.assertEqual(receipt['sha256'],r.sha(manifest))
                base.verify_runtime.assert_called_once_with(manifest)
                data['source_archive']['sha256']=r.V28_SHA
                manifest.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError,'exact V29'):
                    r.runtime_identity(manifest,base)
            with patch.object(r,'RUNTIME',runtime),patch.object(r.sys,'prefix','/historical/runtime'):
                with self.assertRaisesRegex(ValueError,'shared CPU runtime'):
                    r.runtime_identity(manifest,base)

    def test_reused_executor_routes_every_arm_through_new_runner_and_barrier(self):
        executor=r.executor()
        self.assertEqual(executor.ARMS,r.ARMS)
        self.assertEqual(Path(executor.__file__).resolve(),Path(r.__file__).resolve())
        self.assertIs(executor.verify,r.verify)
        self.assertIs(executor.environment,r.environment)
        self.assertIs(executor.agent_evidence,r.agent_evidence)
        self.assertIs(executor.evaluate,r.evaluate)
        self.assertIs(executor.completed,r.completed)
        plan={'archives':{arm:{'sha256':arm} for arm in r.ARMS}}
        for arm in r.ARMS:self.assertEqual(executor.selected_archive(plan,arm),plan['archives'][arm])

    def test_constructor_contract_cannot_reuse_old_report_outside_fresh_runtime_preparation(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'contracts.json'
            path.write_text(json.dumps({a:{c:{'path':'/historical/constructor.json','sha256':'old'}
                for c in r.CASES} for a in r.ARMS}))
            with self.assertRaisesRegex(ValueError,'freshly prepared inside this study'):
                r.constructor_contracts(path,{a:{} for a in r.ARMS},{},{})

    def test_predecessor_checks_public_inputs_without_opening_evaluator_or_old_runtime(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);protocol=root/'old-plan.json'
            public=root/'case';public.mkdir()
            prior={'attempt_count':8,'settings':r.SETTINGS,'dependency_sha256':{},
                   'archives':{a:{'path':str(root/(a+'.zip')),'sha256':digest,'source_files':{}}
                               for a,digest in [('v22',r.V22_SHA),('v28',r.V28_SHA)]},
                   'cases':{c:{'path':str(public),'input_sha256':{'data/train.csv':'public-input'},
                               'evaluator_path':str(root/'sealed-outer.npz')} for c in r.CASES}}
            old=SimpleNamespace(verify=Mock(side_effect=AssertionError('old runtime must not be verified')),
                helpers=lambda:(None,'base'),archive_files=lambda path:{})
            digests={str(protocol.resolve()):r.PRIOR_PLAN_SHA,str(r.HERE/'run_v28_comparison.py'):r.V28_RUNNER_SHA,
                     str(public/'data/train.csv'):'public-input',
                     **{v['path']:v['sha256'] for v in prior['archives'].values()}}
            with patch.object(r,'legacy',return_value=old),patch.object(r,'read',return_value=prior), \
                    patch.object(r,'sha',side_effect=lambda path:digests[str(path)]) as hashes:
                self.assertEqual(r.predecessor(protocol),(old,prior,'base'))
            old.verify.assert_not_called()
            self.assertFalse(any(str(call.args[0]).endswith('.npz') for call in hashes.call_args_list))

    def test_launch_probe_binds_provider_credentials_scope_and_freshness_without_saving_key(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);credentials=root/'private.json';probe_path=root/'probe.json'
            credentials.write_text('{"OPENAI_API_KEY":"synthetic-secret-never-saved"}')
            provider={'model':'mimo-v2.6-flash','api_format':'chat_completions',
                      'base_url_sha256':'endpoint-hash','provider_headers':'opencode_go'}
            probe={**provider,'passed':True,'response_model':provider['model'],
                   'probe_source_sha256':r.PROBE_SOURCE_SHA,'credential_envmap_sha256':r.sha(credentials),
                   'benchmark_rows_sent':False,'credentials_saved':False,'attempts':1,
                   'completed_utc':'2026-10-23T12:00:00+00:00'}
            now=r.datetime.fromisoformat(probe['completed_utc']).timestamp()+30.
            probe_path.write_text(json.dumps(probe))
            receipt=r.provider_probe(probe_path,{'provider':provider},credentials,now=now)
            self.assertTrue(receipt['passed'])
            self.assertEqual(receipt['sha256'],r.sha(probe_path))
            self.assertNotIn('synthetic-secret',json.dumps(receipt))
            for change in ({'passed':False},{'model':'different-model'},{'response_model':'other'},
                           {'credential_envmap_sha256':'old-credential'},{'attempts':2},
                           {'benchmark_rows_sent':True},{'credentials_saved':True},
                           {'probe_source_sha256':'unbound-source'}):
                with self.subTest(change=change):
                    probe_path.write_text(json.dumps({**probe,**change}))
                    with self.assertRaises(ValueError):
                        r.provider_probe(probe_path,{'provider':provider},credentials,now=now)
            probe_path.write_text(json.dumps(probe))
            with self.assertRaisesRegex(ValueError,'stale'):
                r.provider_probe(probe_path,{'provider':provider},credentials,now=now+3601.)

    def test_failed_probe_cannot_create_launch_intent_or_start_process(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);protocol=root/'plan.json';protocol.write_text('{}')
            probe=root/'failed-probe.json';probe.write_text('{"passed":false}')
            provider={'model':'mimo'}
            old=SimpleNamespace(credential_environment=lambda path:{'OPENAI_API_KEY':'synthetic-secret'},
                public_provider_identity=lambda env:provider,resource_preflight=lambda:None)
            with patch.object(r,'verify',return_value=({'provider':provider},None)), \
                    patch.object(r,'legacy',return_value=old),patch.object(r,'assert_process_namespace'), \
                    patch.object(r.subprocess,'Popen') as child:
                with self.assertRaisesRegex(ValueError,'successful live provider probe'):
                    r.launch(SimpleNamespace(protocol=protocol,credentials_env_file=root/'private.json',provider_probe=probe))
            child.assert_not_called()
            self.assertFalse((root/'launch_intent.json').exists())
            self.assertFalse((root/'detached_000.log').exists())

    def test_tabm_auditor_extension_is_scoped_to_pinned_v29_and_keeps_legacy_raw_result(self):
        plan={'archives':{a:{'sha256':r.CANDIDATE_SHA if a=='v29' else a} for a in r.ARMS},
              'contracts':{a:{} for a in r.ARMS}}
        raw={'integrity':{'passed':False},'reason':'legacy_unknown_tabm_family'}
        adjusted={'integrity':{'passed':True},'raw_before_tabm_family_extension':raw}
        tools=SimpleNamespace(audit_ensembles=Mock(return_value=adjusted),
                              audit_run=Mock(return_value={'integrity':{'passed':True}}))
        old=SimpleNamespace(agent_evidence=lambda *args:{'checks':{'asynchronous_execution':False},
            'report':{},'activity':{},'llm_audit':{}}, treatment_audit=lambda *args:{'passed':True})
        ensemble=SimpleNamespace(audit_run=lambda work:raw,supplement_frozen_audit=lambda audit,result:audit)
        base=SimpleNamespace(safe_work=lambda *args:Path('/synthetic/work'),optional_json=lambda *args:[],
                             legacy=SimpleNamespace(jsonl=lambda path:[]))
        def module(name,path):
            if path.name=='audit_v29_tools.py':return tools
            return SimpleNamespace(supplement_frozen_audit=lambda audit,*args,**kwargs:audit)
        with patch.object(r,'legacy',return_value=old),patch.object(r,'projected_plan',return_value={}), \
                patch.object(r,'audit_module',return_value=ensemble),patch.object(r,'load_module',side_effect=module), \
                patch.object(r,'read',return_value={}),patch.object(r,'synchronous_audit',return_value={'passed':True}):
            current=r.agent_evidence(Path('/synthetic'),{'arm':'v29'},plan,base)
            previous=r.agent_evidence(Path('/synthetic'),{'arm':'v28'},plan,base)
        tools.audit_ensembles.assert_called_once_with(Path('/synthetic/work'),archive_sha256=r.CANDIDATE_SHA,raw_audit=raw)
        self.assertTrue(current['checks']['ensemble_evidence_integrity'])
        self.assertEqual(current['ensemble_audit']['raw_before_tabm_family_extension'],raw)
        self.assertFalse(previous['checks']['ensemble_evidence_integrity'])
        self.assertTrue(current['checks']['tool_trace_integrity'])


if __name__ == '__main__':
    unittest.main()
