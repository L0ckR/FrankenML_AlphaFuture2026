import importlib.util
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('manual_runner', Path(__file__).with_name('run_study.py'))
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


class QueueContracts(unittest.TestCase):
    def test_no_secrets_to_models(self):
        with patch.dict(r.os.environ, {'OPENAI_API_KEY': 'private-value', 'OTHER_TOKEN': 'other-value'}):
            env = r.child_environment({'code_root': '/tmp/code', 'source_path': '/tmp/source', 'settings': r.SETTINGS})
            self.assertNotIn('OPENAI_API_KEY', env)
            self.assertNotIn('OTHER_TOKEN', env)

    def test_old_twelve_not_done_never_reads_current_results(self):
        modern = types.SimpleNamespace(assert_process_namespace=lambda _: None,
                                       predecessor_ready=lambda *a, **k: False)
        with patch.object(r, 'read', side_effect=AssertionError('Unexpected file read')):
            self.assertFalse(r.predecessor_ready({}, modern, {}, None))

    def test_live_queue_blocks_manual_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            r.write_new(root / 'queued_launch.json', {'plan_sha256': r.PRIOR_PLAN_SHA,
                                                    'process': {'pid': 123, 'start_ticks': '456'}})
            modern = types.SimpleNamespace(assert_process_namespace=lambda _: None,
                predecessor_ready=lambda *a, **k: True,
                legacy=lambda: types.SimpleNamespace(active_process=lambda _: True))
            self.assertFalse(r.predecessor_ready({'predecessor': {'protocol': str(root / 'plan.json')}}, modern, {}, None))

    def test_dead_incomplete_series_fails_without_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            r.write_new(root / 'queued_launch.json', {'plan_sha256': r.PRIOR_PLAN_SHA,
                                                    'process': {'pid': 123, 'start_ticks': '456'}})
            modern = types.SimpleNamespace(assert_process_namespace=lambda _: None,
                predecessor_ready=lambda *a, **k: True,
                legacy=lambda: types.SimpleNamespace(active_process=lambda _: False))
            with self.assertRaises(ValueError):
                r.predecessor_ready({'predecessor': {'protocol': str(root / 'plan.json')}}, modern, {'cases': {}}, None)

    def test_external_reads_only_after_manual_terminals(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = types.SimpleNamespace(protocol=Path(tmp) / 'plan.json')
            with patch.object(r, 'verify', return_value=({}, None, None, None)), \
                    patch.object(r, 'predecessor_ready', return_value=True), \
                    patch.object(r, 'manual_completed', side_effect=ValueError('not terminal')), \
                    patch.object(r, 'historical_results', side_effect=AssertionError('outer results opened')), \
                    patch.object(r, 'score_manual', side_effect=AssertionError('outer targets opened')):
                with self.assertRaisesRegex(ValueError, 'not terminal'):
                    r.evaluate(args)
            self.assertFalse((Path(tmp) / 'evaluation_started.json').exists())

    def test_research_notes_are_sealed_with_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / 'module.py').write_text('pass\n')
            (p / 'research_notes.json').write_text('{}')
            inventory = r.code_inventory(p)
            self.assertEqual(len(inventory), 2)
            self.assertIn(str(p / 'research_notes.json'), inventory)


if __name__ == '__main__':
    unittest.main()
