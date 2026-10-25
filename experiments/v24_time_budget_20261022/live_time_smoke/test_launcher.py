"""Pure/synthetic launcher checks; never imports the agent or sends HTTP."""
from contextlib import ExitStack
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

spec = importlib.util.spec_from_file_location('v24_smoke_launcher', Path(__file__).with_name('launch_smoke.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

CREDENTIALS = {'OPENAI_API_KEY': 'synthetic-private-key-123', 'OPENAI_MODEL': 'mimo-v2.6-flash',
               'OPENAI_BASE_URL': 'https://invalid.example/v1', 'FRANKEN_LLM_PROVIDER_HEADERS': 'none'}


class LauncherTests(unittest.TestCase):
    def test_environment_discards_inherited_caps_and_unrelated_keys(self):
        inherited = {name: '1' for name in m.CAP_NAMES}
        inherited.update({'FRANKEN_BUDGET_MODE': 'count', 'FRANKEN_LLM_EXECUTION': 'sync',
                          'FRANKEN_REFIT': '1', 'OTHER_API_KEY': 'private', 'PATH': '/bin'})
        env = m.child_environment(inherited, CREDENTIALS, Path('/tmp/synthetic-fresh-cache'))
        self.assertFalse(set(m.CAP_NAMES) & env.keys())
        self.assertNotIn('OTHER_API_KEY', env)
        self.assertEqual(env['FRANKEN_BUDGET_MODE'], 'time')
        self.assertEqual(env['FRANKEN_TRIAL_SECONDS'], '60')
        self.assertEqual(env['FRANKEN_LLM_EXECUTION'], 'async')
        self.assertEqual(env['FRANKEN_REFIT'], '0')
        self.assertEqual(env['FRANKEN_SECONDS'], '600')

    def test_model_change_is_rejected_without_fallback(self):
        with self.assertRaisesRegex(ValueError, 'predeclared'):
            m.child_environment({}, {**CREDENTIALS, 'OPENAI_MODEL': 'different-model'}, Path('/tmp/cache'))

    def test_untrusted_env_and_private_endpoint_fields_are_rejected(self):
        for mutation in ({'PYTHONPATH': '/untrusted'}, {'OPENAI_API_KEY': 'secret\nother'},
                         {'OPENAI_BASE_URL': 'https://user:password@invalid.example/v1'},
                         {'OPENAI_BASE_URL': 'https://invalid.example/v1?secret=value'}):
            with self.subTest(mutation=list(mutation)), self.assertRaises(ValueError):
                m.child_environment({}, {**CREDENTIALS, **mutation}, Path('/tmp/cache'))

    def test_redactor_removes_exact_key_and_bearer_tokens(self):
        text = m.redact('synthetic-private-key-123 Bearer other-token sk-abcd12345678', CREDENTIALS['OPENAI_API_KEY'])
        self.assertNotIn(CREDENTIALS['OPENAI_API_KEY'], text)
        self.assertNotIn('other-token', text)
        self.assertNotIn('abcd12345678', text)

    def test_existing_attempt_marker_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'attempt_started.json'
            m.write_new(path, {'first': True})
            with self.assertRaises(FileExistsError):
                m.write_new(path, {'replacement': True})
            self.assertEqual(m.read_json(path), {'first': True})

    def test_prepared_plan_is_draft_with_exact_inputs_and_no_cap_overrides(self):
        plan = m.check_plan()
        self.assertEqual(plan['state'], 'awaiting_reviewed_source_archive_freeze')
        self.assertEqual((plan['train_rows'], plan['test_rows']), (600, 160))
        self.assertIsNone(plan['source_archive'])
        self.assertFalse(plan['outer_labels_saved'])
        self.assertFalse(set(m.CAP_NAMES) & plan['environment'].keys())

    def synthetic_run(self, watchdog=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'runtime').mkdir()
            (root / 'runtime/solution.py').write_text('# synthetic only')
            (root / 'source_freeze.json').write_text('{}')
            (root / 'frankenml_runtime.json').write_text(json.dumps({'submission_verified': True, 'status': 'completed'}))
            (root / 'frankenml_report.json').write_text('{}')
            credentials = root / 'private.json'
            credentials.write_text(json.dumps(CREDENTIALS))
            frozen = {'archive_sha256': 'synthetic-archive', 'input_sha256': {},
                      'source_files': {'solution.py': m.sha(root / 'runtime/solution.py')}}
            process = Mock()
            process.stdout = io.StringIO('transport ' + CREDENTIALS['OPENAI_API_KEY'] + '\n')
            process.returncode = None if watchdog else 0
            process.poll.side_effect = lambda: process.returncode

            def stop(*args, **kwargs):
                process.returncode = -9

            sandbox = types.SimpleNamespace(_proc_self_pid=lambda: 123,
                _process_tree=lambda pid: (0, {123, 456}), _stop_processes=stop)
            with ExitStack() as stack:
                stack.enter_context(patch.object(m, 'HERE', root))
                stack.enter_context(patch.object(m, 'INPUT_NAMES', ()))
                stack.enter_context(patch.object(m, 'verify', return_value=({'watchdog_seconds': 630}, frozen)))
                stack.enter_context(patch.dict(sys.modules, {'frankenml_sandbox': sandbox}))
                spawn = stack.enter_context(patch.object(m.subprocess, 'Popen', return_value=process))
                if watchdog:
                    clock = iter([0, 0, 629, 629])
                    stack.enter_context(patch.object(m.time, 'monotonic', side_effect=lambda: next(clock)))
                before = list(sys.path)
                try:
                    result = m.run(credentials)
                finally:
                    sys.path[:] = before
                self.assertEqual(spawn.call_count, 1)
            for name in ['attempt_started.json', 'launch_receipt.json', 'launch.log']:
                self.assertNotIn(CREDENTIALS['OPENAI_API_KEY'], (root / name).read_text())
            self.assertFalse(result['outer_evaluation_performed'])
            self.assertFalse(result['credentials_saved'])
            return result

    def test_mocked_process_logs_and_receipt_do_not_store_secret(self):
        self.assertTrue(self.synthetic_run()['passed_runtime'])

    def test_watchdog_terminates_mocked_tree_and_preserves_failure(self):
        result = self.synthetic_run(watchdog=True)
        self.assertEqual(result['launcher_stop_reason'], 'external_watchdog')
        self.assertEqual(result['returncode'], -9)
        self.assertFalse(result['passed_runtime'])


if __name__ == '__main__':
    unittest.main()
