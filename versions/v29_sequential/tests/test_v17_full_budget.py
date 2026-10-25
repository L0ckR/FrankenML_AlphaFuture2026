"""The full-budget comparison is four new runs with immutable prediction origins."""
from __future__ import annotations

from contextlib import redirect_stdout
import copy
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_v17_full_budget as full
import run_v16_transfer as executor


ROOT = Path(__file__).resolve().parents[1]
CASES = ('original_regression', 'original_classification_shift')
MODES = ('offline', 'adaptive')


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + '\n')


class FullBudgetProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.environment = patch.dict(os.environ, {
            'OPENAI_API_KEY': 'test-only-credential',
            'OPENAI_BASE_URL': 'https://example.invalid/v1',
            'OPENAI_MODEL': 'minimax-m3.1-flash-free',
            'FRANKEN_LLM_PROVIDER_HEADERS': 'opencode_go',
        })
        self.environment.start()
        self.addCleanup(self.environment.stop)
        entries = []
        for index, name in enumerate(CASES):
            directory = self.root / 'cases' / name
            (directory / 'data').mkdir(parents=True)
            data = {
                'task.md': 'Diagnostic test fixture. Predict target.\n',
                'data/train.csv': 'row_id,x,target\na,1,0\nb,2,1\nc,3,0\nd,4,1\n',
                'data/test.csv': 'row_id,x\ne,5\nf,6\n',
                'data/sample_submission.csv': 'row_id,target\ne,0\nf,0\n',
                'data/data_dictionary.csv': 'column,role\nrow_id,id\nx,feature\ntarget,target\n',
            }
            for filename, content in data.items():
                (directory / filename).write_text(content)
            labels = self.root / 'evaluator' / (name + '.npz')
            labels.parent.mkdir(exist_ok=True)
            # Intentionally not a readable NumPy archive: freeze/run may hash
            # evaluator bytes, but must never try to inspect their contents.
            labels.write_bytes(b'opaque evaluator bytes ' + name.encode())
            metadata = {
                'name': name, 'task_type': 'regression' if index == 0 else 'classification',
                'metric': 'rmse' if index == 0 else 'macro_f1', 'target': 'target',
                'id_columns': ['row_id'], 'class_labels': [0, 1],
                'diagnostic': True, 'audit_labels_previously_revealed': True,
                'evaluator_path': str(labels), 'evaluator_sha256': executor.digest(labels),
                'task_sha256': executor.digest(directory / 'task.md'),
                'case_sha256': {p: executor.digest(directory / p) for p in data if p != 'task.md'},
                'split': {'kind': 'fixed_external_npz', 'sha256': 'existing-split-' + name,
                          'no_new_split_or_seed_selection': True},
            }
            write_json(directory / 'metadata.json', metadata)
            entries.append({'case_directory': str(directory), 'metadata': metadata})
        self.manifest = self.root / 'manifest.json'
        write_json(self.manifest, {'cases': entries})
        self.archive = self.root / 'unchanged_v17.zip'
        shutil.copy2(ROOT / 'submissions/frankenml_solution_v17_flat.zip', self.archive)
        self.output = self.root / 'comparison'
        source_args = SimpleNamespace(
            manifest=self.manifest, archive=self.archive, previous_archive=self.archive,
            output_root=self.root / 'source', case=None, seconds=900, trials=24, threads=4,
            memory_mb=26000, seed=20261025, llm_max_calls=12,
            llm_max_tokens=64000, llm_context_chars=18000,
        )
        self.args = SimpleNamespace(source_protocol=source_args.output_root / 'protocol.json',
                                    output_root=self.output)
        with patch('numpy.load') as labels, redirect_stdout(io.StringIO()):
            executor.freeze(source_args)
            full.freeze(self.args)
        labels.assert_not_called()
        self.path = self.output / 'comparison_plan.json'
        self.plan, self.protocol = full.verify(self.path)
        self.protocol_path = self.output / 'protocol.json'

    def origins(self, *, predictions=True, passed=True):
        """Create sealed worker receipts, without loading evaluator answers."""
        for name in CASES:
            for mode in MODES:
                directory = self.output / 'runs' / mode / name
                prediction = directory / 'task/submission.csv'
                if predictions:
                    prediction.parent.mkdir(parents=True, exist_ok=True)
                    prediction.write_text('row_id,target\ne,0\nf,1\n')
                receipt = {
                    'completed': True, 'protocol_sha256': executor.digest(self.protocol_path),
                    'case': name, 'mode': mode, 'archive_sha256': self.protocol['archive_sha256'],
                    'outer_labels_opened': False,
                    'submission_sha256': executor.digest(prediction) if predictions else None,
                }
                write_json(directory / 'prediction_freeze.json', receipt)
                write_json(directory / 'result.json', {
                    **receipt, 'passed_pre_outer': passed, 'wall_seconds': 10,
                    'report': {'split_hash': 'same-split-' + name,
                               'config': copy.deepcopy(self.protocol['settings']),
                               'llm_usage': {'max_calls': 12, 'max_output_tokens': 64000}},
                    'runtime': {'budget_seconds': 10620, 'threads': 8,
                                'memory_limit_mb': 26000,
                                'affinity_cpus': list(range(0, 8) if mode == 'offline' else range(8, 16))},
                    'llm_audit': {'passed': passed}, 'research_audit': {'passed': passed},
                    'checks': {'full_refit_complete': passed}, 'failure_diagnostics': {},
                })
                write_json(directory / 'launch.json', {
                    'protocol_sha256': executor.digest(self.protocol_path), 'case': name,
                    'mode': mode, 'archive_sha256': self.protocol['archive_sha256'],
                    'settings': self.protocol['settings'],
                    'cpus': '0-7' if mode == 'offline' else '8-15',
                })

    def test_freeze_preserves_v17_bytes_full_settings_and_only_four_expected_runs(self):
        self.assertEqual(self.protocol['archive_sha256'], executor.digest(self.archive))
        self.assertEqual(self.protocol['archive_sha256'], self.protocol['previous_archive_sha256'])
        expected = {'seconds': 10620, 'trials': 72, 'threads': 8, 'memory_mb': 26000,
                    'seed': 20261025, 'llm_max_calls': 12, 'llm_max_tokens': 64000,
                    'llm_context_chars': 18000}
        self.assertEqual({k: self.protocol['settings'][k] for k in expected}, expected)
        self.assertEqual(set(self.protocol['cases']), set(CASES))
        self.assertEqual(self.protocol['provider']['model'], 'minimax-m3.1-flash-free')
        self.origins()
        with patch('numpy.load') as labels:
            records = full.completed(self.path, self.plan, self.protocol)
        labels.assert_not_called()
        self.assertEqual(set(records), {(case, mode) for case in CASES for mode in MODES})

    def test_missing_fourth_completion_blocks_evaluation_before_labels_or_lock(self):
        self.origins()
        (self.output / 'runs/adaptive/original_classification_shift/result.json').unlink()
        with patch('numpy.load') as labels, self.assertRaises((ValueError, FileNotFoundError)):
            full.evaluate(SimpleNamespace(protocol=self.path))
        labels.assert_not_called()
        self.assertFalse((self.output / 'evaluation_started.json').exists())

    def test_failed_runs_without_predictions_are_retained_by_four_run_barrier(self):
        self.origins(predictions=False, passed=False)
        with patch('numpy.load') as labels:
            records = full.completed(self.path, self.plan, self.protocol)
        labels.assert_not_called()
        self.assertEqual(len(records), 4)

    def test_result_and_receipt_identity_and_literal_booleans_are_enforced(self):
        invalid = [('protocol_sha256', 'wrong'), ('case', 'another-case'),
                   ('mode', 'previous_offline'), ('archive_sha256', 'wrong'),
                   ('completed', False), ('completed', 1),
                   ('outer_labels_opened', True), ('outer_labels_opened', 0)]
        for filename in ('result.json', 'prediction_freeze.json'):
            for field, value in invalid:
                with self.subTest(filename=filename, field=field, value=value):
                    self.origins()
                    path = self.output / 'runs/offline/original_regression' / filename
                    data = json.loads(path.read_text())
                    data[field] = value
                    write_json(path, data)
                    with patch('numpy.load') as labels, self.assertRaises(ValueError):
                        full.completed(self.path, self.plan, self.protocol)
                    labels.assert_not_called()

    def test_tampered_prediction_or_mismatched_receipt_hash_blocks_whole_suite(self):
        for change in ('prediction', 'receipt'):
            with self.subTest(change=change):
                self.origins()
                directory = self.output / 'runs/adaptive/original_regression'
                if change == 'prediction':
                    (directory / 'task/submission.csv').write_text('row_id,target\ne,9\nf,9\n')
                else:
                    path = directory / 'prediction_freeze.json'
                    data = json.loads(path.read_text())
                    data['submission_sha256'] = 'different'
                    write_json(path, data)
                with patch('numpy.load') as labels, self.assertRaises(ValueError):
                    full.completed(self.path, self.plan, self.protocol)
                labels.assert_not_called()

    def test_changed_archive_invalidates_plan_before_any_label_access(self):
        self.archive.write_bytes(self.archive.read_bytes() + b'changed')
        with patch('numpy.load') as labels, self.assertRaises(ValueError):
            full.verify(self.path)
        labels.assert_not_called()

    def test_executor_settings_or_provider_cannot_change_after_freeze(self):
        original = self.protocol_path.read_bytes()
        for field in ('settings', 'provider'):
            with self.subTest(field=field):
                self.protocol_path.write_bytes(original)
                data = json.loads(original)
                if field == 'settings':
                    data[field]['seconds'] = 900
                else:
                    data[field]['model'] = 'different-model'
                write_json(self.protocol_path, data)
                with patch('numpy.load') as labels, self.assertRaises(ValueError):
                    full.verify(self.path)
                labels.assert_not_called()

    def test_public_schedule_or_settings_cannot_be_reinterpreted(self):
        original = self.path.read_bytes()
        for field in ('schedule', 'settings', 'executor_compatibility'):
            with self.subTest(field=field):
                self.path.write_bytes(original)
                plan = json.loads(original)
                if field == 'schedule':
                    plan[field][0]['cpus'] = '8-15'
                elif field == 'settings':
                    plan[field]['seconds'] = 900
                else:
                    plan[field]['three_mode_executor_completion_claimed'] = True
                write_json(self.path, plan)
                with self.assertRaises(ValueError):
                    full.verify(self.path)

    def test_launch_budget_or_cpu_tamper_blocks_completion(self):
        for field, value in [('cpus', '0-3'), ('settings', {'seconds': 900}),
                             ('case', CASES[1]), ('mode', 'previous_offline'),
                             ('protocol_sha256', 'wrong'), ('archive_sha256', 'wrong')]:
            with self.subTest(field=field):
                self.origins()
                path = self.output / 'runs/offline/original_regression/launch.json'
                launch = json.loads(path.read_text())
                launch[field] = value
                write_json(path, launch)
                with patch('numpy.load') as labels, self.assertRaises(ValueError):
                    full.completed(self.path, self.plan, self.protocol)
                labels.assert_not_called()

    def test_run_rejects_unused_mode_without_dispatch_or_labels(self):
        with patch.object(executor, 'run') as dispatched, patch('numpy.load') as labels:
            with self.assertRaises(ValueError):
                full.run(SimpleNamespace(protocol=self.path, case=CASES[0],
                                         mode='previous_offline', cpus='0-7'))
        dispatched.assert_not_called()
        labels.assert_not_called()

    def test_run_delegates_only_declared_case_mode_without_opening_labels(self):
        with patch.object(executor, 'run', return_value=0) as dispatched, patch('numpy.load') as labels:
            code = full.run(SimpleNamespace(protocol=self.path, case=CASES[0],
                                           mode='adaptive', cpus='8-15'))
        self.assertEqual(code, 0)
        labels.assert_not_called()
        dispatched.assert_called_once()
        actual = dispatched.call_args.args[0]
        self.assertEqual(Path(actual.protocol), self.protocol_path)
        self.assertEqual((actual.case, actual.mode, actual.cpus), (CASES[0], 'adaptive', '8-15'))

    def test_adaptive_provider_change_is_rejected_before_process_start(self):
        with (patch.dict(os.environ, {'OPENAI_MODEL': 'different-model'}),
              patch.object(executor.subprocess, 'Popen') as process,
              patch('numpy.load') as labels):
            with self.assertRaises(ValueError):
                full.run(SimpleNamespace(protocol=self.path, case=CASES[0],
                                         mode='adaptive', cpus='8-15'))
        process.assert_not_called()
        labels.assert_not_called()

    def test_existing_evaluation_lock_blocks_repeated_label_access(self):
        self.origins()
        lock = self.output / 'evaluation_started.json'
        lock.write_text('{"prior_evaluation": true}\n')
        before = lock.read_bytes()
        with patch('numpy.load') as labels, self.assertRaises(FileExistsError):
            full.evaluate(SimpleNamespace(protocol=self.path))
        labels.assert_not_called()
        self.assertEqual(lock.read_bytes(), before)

    def test_runtime_budget_gate_requires_actual_wall_cpu_affinity_and_llm_limits(self):
        self.origins()
        for mode in MODES:
            result = json.loads((self.output / 'runs' / mode / CASES[0] / 'result.json').read_text())
            self.assertTrue(full.runtime_budget_matches(result, mode))
            self.assertFalse(full.runtime_budget_matches(result, 'adaptive' if mode == 'offline' else 'offline'))
            for container, field, value in [
                ('runtime', 'budget_seconds', 900), ('runtime', 'threads', 4),
                ('runtime', 'affinity_cpus', list(range(4))),
                ('usage', 'max_calls', 8), ('usage', 'max_output_tokens', 32000),
            ]:
                with self.subTest(mode=mode, field=field):
                    changed = copy.deepcopy(result)
                    destination = changed['runtime'] if container == 'runtime' else changed['report']['llm_usage']
                    destination[field] = value
                    self.assertFalse(full.runtime_budget_matches(changed, mode))
                    destination.pop(field)
                    self.assertFalse(full.runtime_budget_matches(changed, mode))
        self.assertFalse(full.runtime_budget_matches({}, 'offline'))

    def test_resource_mismatch_marks_result_failed_while_retaining_its_score(self):
        import numpy as np
        self.origins()
        path = self.output / 'runs/adaptive/original_regression/result.json'
        result = json.loads(path.read_text())
        result['runtime']['budget_seconds'] = 900
        write_json(path, result)

        class FakeLabels:
            def __enter__(self):
                return {'y_true': np.array([0, 1]), 'row_ids': np.array(['e', 'f'])}

            def __exit__(self, *args):
                pass

        with patch('numpy.load', return_value=FakeLabels()), redirect_stdout(io.StringIO()):
            code = full.evaluate(SimpleNamespace(protocol=self.path))
        self.assertEqual(code, 1)
        comparison = json.loads((self.output / 'comparison.json').read_text())
        self.assertIs(comparison['passed'], False)
        row = next(r for r in comparison['cases'] if r['case'] == CASES[0])['modes']['adaptive']
        self.assertIs(row['passed_pre_outer'], True)
        self.assertIs(row['runtime_budget_matches_plan'], False)
        self.assertIs(row['passed'], False)
        self.assertEqual(row['outer_metrics']['rmse'], 0)
        self.assertEqual(row['activity']['actual_wall_budget_seconds'], 900)

    def test_suite_waits_for_both_regression_modes_before_classification_even_on_failure(self):
        starts, finished = [], []

        def process(command, **kwargs):
            case = command[command.index('--case') + 1]
            mode = command[command.index('--mode') + 1]
            cpus = command[command.index('--cpus') + 1]
            self.assertEqual(cpus, '0-7' if mode == 'offline' else '8-15')
            if case == CASES[1]:
                self.assertEqual(set(finished), {(CASES[0], m) for m in MODES})
            starts.append((case, mode))

            def wait():
                finished.append((case, mode))
                return 1 if (case, mode) == (CASES[0], 'adaptive') else 0

            return SimpleNamespace(wait=wait)

        with (patch.object(full.subprocess, 'Popen', side_effect=process),
              patch('numpy.load') as labels, redirect_stdout(io.StringIO())):
            code = full.suite(SimpleNamespace(protocol=self.path))
        labels.assert_not_called()
        self.assertEqual(code, 1)
        self.assertEqual(starts, [(case, mode) for case in CASES for mode in MODES])
        self.assertEqual(finished, starts)
        receipt = json.loads((self.output / 'suite_finished.json').read_text())
        self.assertIs(receipt['outer_labels_opened'], False)
        self.assertEqual(len(receipt['completed']), 4)

    def test_equal_quality_is_valid_and_each_case_is_loaded_only_after_all_four_receipts(self):
        import numpy as np
        self.origins()

        class FakeLabels:
            def __enter__(self):
                return {'y_true': np.array([0, 1]), 'row_ids': np.array(['e', 'f'])}

            def __exit__(self, *args):
                pass

        def labels_after_barrier(*args, **kwargs):
            self.assertTrue((self.output / 'evaluation_started.json').is_file())
            self.assertEqual(len(full.completed(self.path, self.plan, self.protocol)), 4)
            return FakeLabels()

        with patch('numpy.load', side_effect=labels_after_barrier) as labels, redirect_stdout(io.StringIO()):
            code = full.evaluate(SimpleNamespace(protocol=self.path))
        self.assertEqual(code, 0)
        self.assertEqual(labels.call_count, 2)
        comparison = json.loads((self.output / 'comparison.json').read_text())
        self.assertIs(comparison['quality_gain_required'], False)
        self.assertIs(comparison['passed'], True)
        self.assertTrue(all(row['adaptive_vs_offline_utility_gain'] == 0 for row in comparison['cases']))


if __name__ == '__main__':
    unittest.main()
