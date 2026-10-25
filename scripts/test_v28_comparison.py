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
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('independent_v28_runner', HERE/'run_v28_comparison.py')
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


class V28ComparisonTests(unittest.TestCase):
    def test_schedule_contains_all_eight_new_attempts_without_shared_cpu_batch(self):
        jobs = r.schedule()
        self.assertEqual(r.ARMS, ('v22', 'v28'))
        self.assertEqual(len(jobs), 8)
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

    def test_arm_environments_cannot_inherit_async_or_disable_llm(self):
        provider = {'OPENAI_API_KEY': 'synthetic-secret-never-saved',
            'OPENAI_BASE_URL': 'https://example.invalid/v1', 'OPENAI_MODEL': 'mimo-v2.6-flash'}
        plan = {'provider': {'provider_headers': 'opencode_go'}}
        with patch.dict(os.environ, {'FRANKEN_LLM_EXECUTION': 'async', 'FRANKEN_LLM': '0',
                'FRANKEN_LLM_MAX_CALLS': '1', 'FRANKEN_LLM_CONTEXT_CHARS': '8000',
                'FRANKEN_LLM_CONTEXT_TOKENS': '9000', 'FRANKEN_LLM_REPLY_RESERVE_TOKENS': '1',
                'FRANKEN_MAX_TRIALS': '1', 'FRANKEN_LLM_API_KEY': 'other-private-value'}):
            modern = r.environment(plan, Path('/tmp/synthetic-v28'), 'v28', provider_env=provider)
            legacy = r.environment(plan, Path('/tmp/synthetic-v22'), 'v22', provider_env=provider)
        for env in (modern, legacy):
            self.assertEqual(env['FRANKEN_LLM_EXECUTION'], 'sync')
            self.assertEqual(env['FRANKEN_LLM'], '1')
            self.assertEqual(env['FRANKEN_LLM_MAX_CALLS'], '1000')
            self.assertEqual(env['FRANKEN_SECONDS'], '3600')
            self.assertEqual(env['FRANKEN_THREADS'], '8')
            self.assertEqual(env['FRANKEN_MEMORY_MB'], '24576')
            self.assertEqual(env['FRANKEN_REFIT'], '1')
            self.assertEqual(env['PYTHONDONTWRITEBYTECODE'], '1')
            self.assertNotIn('FRANKEN_LLM_API_KEY', env)
        self.assertEqual(modern['FRANKEN_BUDGET_MODE'], 'time')
        self.assertEqual(modern['FRANKEN_LLM_CONTEXT_TOKENS'], '65536')
        self.assertEqual(modern['FRANKEN_LLM_REPLY_RESERVE_TOKENS'], '8192')
        self.assertNotIn('FRANKEN_LLM_CONTEXT_CHARS', modern)
        self.assertEqual(legacy['FRANKEN_BUDGET_MODE'], 'count')
        self.assertEqual(legacy['FRANKEN_LLM_CONTEXT_CHARS'], '18000')
        self.assertNotIn('FRANKEN_LLM_CONTEXT_TOKENS', legacy)
        self.assertNotIn('FRANKEN_LLM_REPLY_RESERVE_TOKENS', legacy)

    def test_constructor_environment_is_credential_free_for_both_arms(self):
        plan = {'provider': {'provider_headers': 'opencode_go'}}
        for arm in r.ARMS:
            with self.subTest(arm=arm), patch.dict(os.environ,
                    {'OPENAI_API_KEY': 'private-canary', 'FRANKEN_LLM_API_KEY': 'private-alias'}):
                env = r.environment(plan, Path('/tmp/synthetic-constructor'), arm, constructor=True)
            self.assertFalse(any('API_KEY' in key or key.startswith('OPENAI_') for key in env))
            self.assertNotIn('private-canary', json.dumps(env))
            self.assertEqual(env['FRANKEN_LLM'], '1', 'Constructor matches intended active-LLM configuration')

    def test_v28_projection_does_not_mutate_original_v26_globals_or_plan(self):
        old = r.legacy()
        before = copy.deepcopy(old.ARM_MODE)
        plan = {'archives': {'v22': {'sha256': 'old'}, 'v28': {'sha256': 'new'}},
            'contracts': {'v22': {'case': 'old-split'}, 'v28': {'case': 'new-split'}},
            'settings': copy.deepcopy(r.SETTINGS), 'arm_context': {
                'v22': copy.deepcopy(old.ARM_CONTEXT['v22']),
                'v28': copy.deepcopy(old.ARM_CONTEXT['v26'])}}
        original = copy.deepcopy(plan)
        projected = r.projected_plan(plan)
        self.assertEqual(plan, original)
        self.assertEqual(projected['archives']['v26'], plan['archives']['v28'])
        self.assertEqual(projected['contracts']['v26'], plan['contracts']['v28'])
        self.assertEqual(r.legacy().ARM_MODE, before)
        self.assertEqual(old.ARM_MODE['v26']['execution'], 'async')
        self.assertEqual(old.ARM_MODE['v22']['execution'], 'sync')

    def test_explicit_sync_proof_rejects_async_missing_controller_and_report_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            work=Path(folder)
            summary={'architecture':'sequential_v28','execution':'sync','concurrent_planning':False,
                'stop_reason':'finalization_reserve','phase_counts':{'primary_fit':3}}
            (work/'sequential_search.json').write_text(json.dumps(summary))
            report={'architecture':'sequential_v28','harness':{'execution':'sync','enabled':False},
                'sequential_search':copy.deepcopy(summary)}
            self.assertTrue(r.synchronous_audit(work,report,{'llm_execution':'sync'})['passed'])
            self.assertFalse(r.synchronous_audit(work,report,{'llm_execution':'async'})['passed'])
            changed=copy.deepcopy(report);changed['sequential_search']['phase_counts']['primary_fit']=4
            self.assertFalse(r.synchronous_audit(work,changed,{'llm_execution':'sync'})['passed'])
            (work/'harness_events.jsonl').write_text('{}\n')
            self.assertFalse(r.synchronous_audit(work,report,{'llm_execution':'sync'})['passed'])
            (work/'harness_events.jsonl').unlink();(work/'sequential_search.json').unlink()
            self.assertFalse(r.synchronous_audit(work,report,{'llm_execution':'sync'})['passed'])

    def test_barrier_requires_exact_eight_keys_and_does_not_drop_failed_attempts(self):
        expected={a+'/'+c:{'receipt':{'passed':False}} for a in r.ARMS for c in r.CASES}
        with patch.object(r,'completed',return_value=expected):
            self.assertEqual(r.require_barrier(Path('/tmp/synthetic-plan'),{},None),expected)
        invalid=[dict(list(expected.items())[:-1]),{**expected,'unexpected/case':{}},
            {**dict(list(expected.items())[:-1]),'wrong/case':{}}]
        for outcomes in invalid:
            with self.subTest(keys=list(outcomes)),patch.object(r,'completed',return_value=outcomes),self.assertRaises(ValueError):
                r.require_barrier(Path('/tmp/synthetic-plan'),{},None)

    def test_completed_verifies_actual_arm_archive_not_projected_slot(self):
        plan={'archives':{'v22':{'sha256':'old'},'v28':{'sha256':'new'}}}
        outcomes={arm+'/case':{'receipt':{'job':{'arm':arm},'archive':copy.deepcopy(plan['archives'][arm])}}
                  for arm in r.ARMS}
        base=SimpleNamespace(completed=lambda *args:copy.deepcopy(outcomes))
        self.assertEqual(r.completed(Path('/tmp/synthetic-plan'),plan,base),outcomes)
        outcomes['v28/case']['receipt']['archive']={'sha256':'old'}
        with self.assertRaisesRegex(ValueError,'archive differs'):
            r.completed(Path('/tmp/synthetic-plan'),plan,base)

    def test_evaluation_does_not_create_marker_before_eight_receipt_barrier(self):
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
               'normalized_error_gain_vs_v22':{'available':True,'gain':.1}} for case in r.CASES]
        self.assertEqual(r.selection(rows)['recommended_arm'],'v28')
        rows[0]['arms']['v28']['metrics_status']='diagnostic_unqualified'
        self.assertEqual(r.selection(rows)['recommended_arm'],'v22')
        self.assertIsNone(r.selection(rows)['improved_release'])
        rows[0]['arms']['v22']['metrics_status']='unavailable'
        self.assertIsNone(r.selection(rows)['recommended_arm'])
        for row in rows:
            row['arms']={a:{'metrics_status':'qualified_live_llm'} for a in r.ARMS}
            row['normalized_error_gain_vs_v22']['gain']=0.
        self.assertEqual(r.selection(rows)['recommended_arm'],'v22')
        self.assertFalse(r.selection(rows)['per_dataset_routing'])
        with self.assertRaises(ValueError):r.selection(rows[:-1])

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


if __name__ == '__main__':
    unittest.main()
