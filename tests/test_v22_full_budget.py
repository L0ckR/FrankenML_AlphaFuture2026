"""Synthetic safety checks: no models, API requests or real evaluation data."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

SPEC = importlib.util.spec_from_file_location('v22_long', Path(__file__).resolve().parents[1] / 'scripts/run_v22_full_budget.py')
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream)


def base():
    return SimpleNamespace(write_new=write, legacy=SimpleNamespace(utc=lambda: 'now'),
                           job_id=lambda j: j['arm'] + '/' + j['case'], completed=Mock())


class FullBudgetTests(unittest.TestCase):
    def test_only_two_live_releases_with_common_default_submit_settings(self):
        jobs = m.schedule()
        self.assertEqual(len(jobs), 4)
        self.assertEqual({j['arm'] for j in jobs}, {'current_llm', 'previous_v21_llm'})
        self.assertEqual(m.SETTINGS, {'seconds': 10620, 'trials': 72, 'threads': 8, 'memory_mb': 32768,
                         'seed': 20261028, 'llm_max_calls': 12, 'llm_max_tokens': 64000,
                         'llm_context_chars': 18000, 'secondary_fits': 8, 'policy': 'portfolio'})
        for batch in (0, 1):
            a, b = [j for j in jobs if j['batch'] == batch]
            self.assertEqual(len(a['cpus']), 8)
            self.assertFalse(set(a['cpus']) & set(b['cpus']))
        for case in m.CASES:
            self.assertEqual(len({tuple(j['cpus']) for j in jobs if j['case'] == case}), 1)

    def test_treated_comparison_requires_real_training_in_both_arms(self):
        a = {'passed': True, 'outer_metrics': {'macro_f1': .8},
             'activity': {'trained_llm_treatment_received': True}}
        b = {'passed': True, 'outer_metrics': {'macro_f1': .7},
             'activity': {'trained_llm_treatment_received': False}}
        self.assertEqual(m.compare(a, b)['outcome'], 'win')
        self.assertFalse(m.compare(a, b, require_treatment=True)['available'])
        b['activity']['trained_llm_treatment_received'] = True
        self.assertEqual(m.compare(a, b, require_treatment=True)['outcome'], 'win')
        b['passed'] = False
        self.assertFalse(m.compare(a, b)['available'])

    def test_no_selected_weight_requirement(self):
        row = {'passed': True, 'outer_metrics': {'macro_f1': .7},
               'activity': {'trained_llm_treatment_received': True,
                            'selected_llm_provenance': {'any_llm_provenance_weight': 0}}}
        self.assertEqual(m.compare(row, row, require_treatment=True)['outcome'], 'tie')

    def test_both_archive_projections_use_live_features_and_exact_long_limits(self):
        quick, executor = m.helpers()
        plan = m.read(m.QUICK_PLAN)
        plan['settings'] = dict(m.SETTINGS)
        synthetic = {'OPENAI_API_KEY': 'synthetic-secret', 'OPENAI_BASE_URL': 'https://example.invalid',
                     'OPENAI_MODEL': 'minimax-m3.1-flash-free'}
        with patch.dict(os.environ, synthetic), patch.object(executor.legacy, 'provider_identity', return_value=plan['provider']):
            for arm in m.ARMS:
                projected, job = quick.shadow(plan, {'arm': arm})
                self.assertEqual(job['arm'], 'optuna_llm')
                expected = 'previous_v21' if arm == 'previous_v21_llm' else 'current'
                self.assertEqual(projected['archives']['current'], plan['archives'][expected])
                env = quick.environment(plan, {'arm': arm}, Path('/synthetic'), executor)
                for key in ('FRANKEN_LLM', 'FRANKEN_LLM_FEATURES', 'FRANKEN_LLM_TOOLKIT'):
                    self.assertEqual(env[key], '1')
                self.assertEqual(env['FRANKEN_SECONDS'], '10620')
                self.assertEqual(env['FRANKEN_MAX_TRIALS'], '72')
                self.assertEqual(env['FRANKEN_LLM_MAX_CALLS'], '12')
                self.assertEqual(env['FRANKEN_LLM_MAX_TOKENS'], '64000')
                self.assertEqual(env['FRANKEN_POLICY'], 'portfolio')

    def test_cpu_pool_lock_acquired_before_runtime_verification(self):
        import fcntl
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'comparison_plan.json'
            p.write_text('{}')
            with (Path(tmp) / '.cpu_pool_0.lock').open('a') as stream:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                with patch.object(m, 'verify') as verify:
                    with self.assertRaises(BlockingIOError):
                        m.run(SimpleNamespace(protocol=p, arm=m.ARMS[0], case=m.CASES[0]))
                    verify.assert_not_called()

    def test_barrier_precedes_any_array_read(self):
        b = base()
        b.completed.side_effect = ValueError('missing fourth receipt')
        with patch.object(m, 'verify', return_value=({}, None, b)), patch('numpy.load') as load:
            with self.assertRaisesRegex(ValueError, 'fourth'):
                m.evaluate(SimpleNamespace(protocol=Path('unrun.json')))
            load.assert_not_called()

    def test_exclusive_evaluation_marker_precedes_target_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'comparison_plan.json'
            p.write_text('{}')
            write(Path(tmp) / 'evaluation_started.json', {})
            b = base()
            b.completed.return_value = {}
            with patch.object(m, 'verify', return_value=({}, None, b)), patch('numpy.load') as load:
                with self.assertRaises(FileExistsError):
                    m.evaluate(SimpleNamespace(protocol=p))
                load.assert_not_called()

    def test_finished_failure_is_retained_and_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / 'run'
            r = d / 'harness_receipt.json'
            write(r, {'completed': True, 'passed': False})
            self.assertTrue(m.await_existing(d, r, Path(tmp) / 'launch.json'))

    def test_interrupted_attempt_is_not_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / 'run'
            d.mkdir()
            launch = Path(tmp) / 'launch.json'
            write(launch, {'process': {'pid': 123, 'start_ticks': '44'}})
            with patch.object(m, 'active_process', return_value=False):
                with self.assertRaisesRegex(ValueError, 'Interrupted'):
                    m.await_existing(d, d / 'harness_receipt.json', launch)

    def test_unknown_partial_directory_is_not_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / 'run'
            d.mkdir()
            with self.assertRaisesRegex(ValueError, 'Unregistered'):
                m.await_existing(d, d / 'harness_receipt.json', Path(tmp) / 'launch.json')

    def test_new_attempt_is_pending(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / 'run'
            self.assertFalse(m.await_existing(d, d / 'harness_receipt.json', Path(tmp) / 'launch.json'))

    def test_pid_reuse_is_not_active_process(self):
        record = {'process': {'pid': 123, 'start_ticks': '11'}}
        with patch.object(m, 'process_identity', return_value={'pid': 123, 'start_ticks': '12'}):
            self.assertFalse(m.active_process(record))

    def test_secret_env_map_is_bounded_and_only_returned_in_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'env.json'
            p.write_text(json.dumps({'OPENAI_API_KEY': 'synthetic-secret', 'OPENAI_MODEL': 'minimax-m3.1-flash-free'}))
            before = p.read_bytes()
            result = m.credential_environment(p)
            self.assertEqual(result['OPENAI_API_KEY'], 'synthetic-secret')
            self.assertEqual(p.read_bytes(), before)
            p.write_text(json.dumps({'OPENAI_API_KEY': 'synthetic-secret', 'LD_PRELOAD': 'unexpected'}))
            with self.assertRaisesRegex(ValueError, 'supported'):
                m.credential_environment(p)

    def test_suite_resume_skips_completed_failure_and_runs_only_unstarted_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / 'comparison_plan.json'
            path.write_text('{}')
            plan = {'schedule': m.schedule()}
            write(root / 'suite_started.json', {'plan_sha256': m.sha(path)})
            b = base()
            q = SimpleNamespace(resource_preflight=Mock())
            first = plan['schedule'][0]
            _, first_receipt, _ = m.job_paths(root, first, b)
            write(first_receipt, {'completed': True, 'passed': False})
            launched = []

            def popen(command, **kwargs):
                arm = command[command.index('--arm') + 1]
                case = command[command.index('--case') + 1]
                launched.append((arm, case))
                job = next(j for j in plan['schedule'] if (j['arm'], j['case']) == (arm, case))
                _, receipt, _ = m.job_paths(root, job, b)
                write(receipt, {'completed': True, 'passed': False})
                return SimpleNamespace(pid=123, wait=lambda: 1)

            with patch.object(m, 'verify', return_value=(plan, q, b)), patch.object(m.subprocess, 'Popen', side_effect=popen), \
                    patch.object(m, 'process_identity', return_value={'pid': 123, 'start_ticks': '1'}), \
                    patch.object(m, 'evaluate', return_value=1) as evaluate:
                self.assertEqual(m.suite(SimpleNamespace(protocol=path, resume=True)), 1)
                self.assertEqual(len(launched), 3)
                b.completed.assert_called_once()
                evaluate.assert_called_once()
                self.assertTrue(read_json(root / 'suite_completed.json')['all_four_attempts_completed'])

    def test_suite_crash_window_intent_blocks_duplicate_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / 'comparison_plan.json'
            path.write_text('{}')
            plan = {'schedule': m.schedule()}
            b = base()
            q = SimpleNamespace(resource_preflight=Mock())
            _, _, launch = m.job_paths(root, plan['schedule'][0], b)
            write(launch.with_suffix('.intent.json'), {'job': plan['schedule'][0]})
            with patch.object(m, 'verify', return_value=(plan, q, b)), patch.object(m.subprocess, 'Popen') as start:
                with self.assertRaisesRegex(ValueError, 'launch intent'):
                    m.suite(SimpleNamespace(protocol=path, resume=False))
                start.assert_not_called()

    def test_detached_launch_is_new_session_and_log_contains_no_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            protocol = root / 'comparison_plan.json'
            protocol.write_text('{}')
            credentials = root / 'private.json'
            credentials.write_text('{"OPENAI_API_KEY":"synthetic-secret"}')
            b = base()
            with patch.object(m, 'verify', return_value=({}, None, b)), \
                    patch.object(m.subprocess, 'Popen', return_value=SimpleNamespace(pid=123)) as start, \
                    patch.object(m, 'process_identity', return_value={'pid': 123, 'start_ticks': '1'}):
                m.launch(SimpleNamespace(protocol=protocol, credentials_env_file=credentials, resume=False))
            self.assertTrue(start.call_args.kwargs['start_new_session'])
            self.assertEqual(start.call_args.kwargs['env']['OPENAI_API_KEY'], 'synthetic-secret')
            for p in root.glob('detached*'):
                self.assertNotIn('synthetic-secret', p.read_text())


def read_json(path):
    return json.loads(path.read_text())


if __name__ == '__main__':
    unittest.main()
