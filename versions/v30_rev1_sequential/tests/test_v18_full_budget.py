"""Synthetic protocol, adapter and all-twelve-origin barrier contracts; no fits."""
from __future__ import annotations

from contextlib import redirect_stdout
import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_v18_full_budget as full
import run_v16_transfer as executor
import v18_benchmark_adapter as adapter

CASES = ('diagnostic_reg', 'diagnostic_cls', 'new_reg', 'new_auc', 'new_text', 'new_cluster')
METRICS = ('rmse', 'macro_f1', 'rmse', 'roc_auc', 'macro_f1', 'adjusted_rand')


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + '\n')


class FullBudgetProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        environment = patch.dict(os.environ, {'OPENAI_API_KEY': 'test-only-credential',
            'OPENAI_BASE_URL': 'https://example.invalid/v1', 'OPENAI_MODEL': full.MODEL,
            'FRANKEN_LLM_PROVIDER_HEADERS': 'opencode_go'})
        environment.start()
        self.addCleanup(environment.stop)
        entries = []
        for index, (name, metric) in enumerate(zip(CASES, METRICS)):
            directory = self.root / 'cases' / name
            (directory / 'data').mkdir(parents=True)
            train = 'row_id,x,target\na,1,0\nb,2,1\n'
            if metric == 'adjusted_rand':
                train = 'row_id,x\na,1\nb,2\n'
            data = {'task.md': 'Synthetic protocol fixture.\n', 'data/train.csv': train,
                'data/test.csv': 'row_id,x\ne,5\nf,6\n',
                'data/sample_submission.csv': 'row_id,target\ne,0\nf,0\n',
                'data/data_dictionary.csv': 'column,role\nrow_id,id\nx,feature\n'}
            for filename, value in data.items():
                (directory / filename).write_text(value)
            evaluator = self.root / 'evaluator' / (name + '.npz')
            evaluator.parent.mkdir(exist_ok=True)
            evaluator.write_bytes(b'opaque evaluator fixture ' + name.encode())
            meta = {'name': name, 'task_type': adapter.METRIC_TASKS[metric], 'metric': metric,
                'target': None if metric == 'adjusted_rand' else 'target', 'output_column': 'target',
                'id_columns': ['row_id'], 'diagnostic': index < 2,
                'audit_labels_previously_revealed': index < 2,
                'class_labels': ['b', 'e', 'm', 't'] if name == 'new_text' else ['0', '1'],
                'positive_class': 1, 'n_clusters': 10,
                'evaluator_path': str(evaluator), 'evaluator_sha256': executor.digest(evaluator),
                'task_sha256': executor.digest(directory / 'task.md'),
                'case_sha256': {p: executor.digest(directory / p) for p in data if p != 'task.md'},
                'split': {'kind': 'fixed_fixture', 'seed': 20261025}}
            write_json(directory / 'metadata.json', meta)
            entries.append({'case_directory': str(directory), 'metadata': meta})
        self.manifest = self.root / 'manifest.json'
        write_json(self.manifest, {'cases': entries})
        self.archive = self.root / 'fixture.zip'
        with zipfile.ZipFile(self.archive, 'w') as archive:
            archive.writestr('solution.py', '# Not executed; fixture archive only.\n')
            archive.write(ROOT / 'official/requirements.txt', 'requirements.txt')
        self.output = self.root / 'comparison'
        self.args = SimpleNamespace(manifest=self.manifest, archive=self.archive, output_root=self.output)
        with patch('numpy.load') as labels, redirect_stdout(io.StringIO()):
            full.freeze(self.args)
        labels.assert_not_called()
        self.path = self.output / 'comparison_plan.json'
        self.plan, self.protocol = full.verify(self.path)
        self.protocol_path = self.output / 'protocol.json'

    def make_origin(self, case, mode, predictions=True, passed=True, harness=True, values=None):
        directory = self.output / 'runs' / mode / case
        prediction = directory / 'task/submission.csv'
        if predictions:
            prediction.parent.mkdir(parents=True, exist_ok=True)
            default = ['b', 'e'] if case == 'new_text' else ([0.1, 0.9] if case == 'new_auc' else [0, 1])
            a, b = default if values is None else values
            prediction.write_text('row_id,target\ne,' + str(a) + '\nf,' + str(b) + '\n')
        receipt = {'completed': True, 'outer_labels_opened': False,
            'protocol_sha256': executor.digest(self.protocol_path), 'case': case, 'mode': mode,
            'archive_sha256': self.protocol['archive_sha256'],
            'submission_sha256': executor.digest(prediction) if predictions else None}
        write_json(directory / 'prediction_freeze.json', receipt)
        result = {**receipt, 'passed_pre_outer': passed, 'wall_seconds': 10,
            'report': {'split_hash': 'same-' + case, 'llm_usage': {'max_calls': 12, 'max_output_tokens': 64000}},
            'runtime': {'budget_seconds': 10620, 'threads': 8, 'memory_limit_mb': 26000,
                        'affinity_cpus': list(range(8) if mode == 'offline' else range(8, 16))},
            'llm_audit': {'passed': passed}, 'research_audit': {'passed': passed},
            'checks': {'full_refit_complete': passed}, 'failure_diagnostics': {}}
        write_json(directory / 'result.json', result)
        write_json(directory / 'launch.json', {'protocol_sha256': executor.digest(self.protocol_path),
            'case': case, 'mode': mode, 'archive_sha256': self.protocol['archive_sha256'],
            'settings': self.protocol['settings'], 'cpus': full.CPUS[mode]})
        if harness:
            self.seal_harness(case, mode)
        return result

    def seal_harness(self, case, mode):
        row = full.origin_receipt(self.protocol_path, self.protocol, case, mode)
        receipt = full.harness_origin(self.path, self.plan, row, case, mode)
        write_json(Path(row['result_path']).parent / 'harness_receipt.json', receipt)

    def origins(self, **kwargs):
        for case in CASES:
            for mode in full.MODES:
                self.make_origin(case, mode, **kwargs)

    def fake_labels(self, path, **kwargs):
        import numpy as np
        self.assertTrue((self.output / 'evaluation_started.json').is_file())
        self.assertEqual(len(full.completed(self.path, self.plan, self.protocol)), 12)
        truth = np.array(['b', 'e']) if Path(path).stem == 'new_text' else np.array([0, 1])

        class Labels:
            def __enter__(self):
                return {'y_true': truth, 'row_ids': np.array(['e', 'f'])}

            def __exit__(self, *args):
                pass

        return Labels()

    def test_freeze_exact_twelve_runs_identical_source_settings_and_declared_scopes(self):
        self.assertEqual(self.plan['cases'], list(CASES))
        self.assertEqual(self.plan['expected_runs'], 12)
        self.assertEqual(self.protocol['settings'], full.SETTINGS)
        self.assertEqual(self.protocol['archive_sha256'], self.protocol['previous_archive_sha256'])
        self.assertEqual(self.protocol['archive_sha256'], executor.digest(self.archive))
        self.assertEqual(self.plan['modes'], ['offline', 'adaptive'])
        self.assertFalse(self.plan['independent_references'])
        self.assertEqual(set(self.plan['dependency_sha256']), set(full.DEPENDENCIES))
        self.assertEqual(self.plan['case_evaluation_scope'][CASES[0]]['scope'],
                         'previously_exposed_original_task_development_diagnostic')
        self.origins()
        with patch('numpy.load') as labels:
            self.assertEqual(len(full.completed(self.path, self.plan, self.protocol)), 12)
        labels.assert_not_called()

    def test_missing_twelfth_completion_blocks_every_label_and_evaluation_lock(self):
        self.origins()
        (self.output / 'runs/adaptive/new_cluster/result.json').unlink()
        with patch('numpy.load') as labels, self.assertRaises((ValueError, FileNotFoundError)):
            full.evaluate(SimpleNamespace(protocol=self.path))
        labels.assert_not_called()
        self.assertFalse((self.output / 'evaluation_started.json').exists())

    def test_failed_completed_runs_without_predictions_are_included(self):
        self.origins(predictions=False, passed=False)
        with patch('numpy.load', side_effect=self.fake_labels) as labels, redirect_stdout(io.StringIO()):
            code = full.evaluate(SimpleNamespace(protocol=self.path))
        self.assertEqual(code, 1)
        self.assertEqual(labels.call_count, 6)
        result = executor.read_json(self.output / 'comparison.json')
        self.assertEqual(len(result['cases']), 6)
        self.assertTrue(all(row['error'] and not row['passed'] for case in result['cases'] for row in case['modes'].values()))

    def test_tampered_result_receipt_prediction_or_adapter_origin_blocks_before_labels(self):
        for item in ('result.json', 'prediction_freeze.json', 'harness_receipt.json', 'task/submission.csv'):
            with self.subTest(item=item):
                self.origins()
                path = self.output / 'runs/adaptive/new_cluster' / item
                if item.endswith('.csv'):
                    path.write_text('row_id,target\ne,7\nf,8\n')
                else:
                    data = executor.read_json(path)
                    data['case'] = 'wrong-case'
                    write_json(path, data)
                with patch('numpy.load') as labels, self.assertRaises(ValueError):
                    full.evaluate(SimpleNamespace(protocol=self.path))
                labels.assert_not_called()

    def test_adapter_receipt_binds_actual_result_bytes_not_only_completion_fields(self):
        self.origins()
        path = self.output / 'runs/offline/new_reg/result.json'
        result = executor.read_json(path)
        result['passed_pre_outer'] = False
        write_json(path, result)
        with patch('numpy.load') as labels, self.assertRaises(ValueError):
            full.completed(self.path, self.plan, self.protocol)
        labels.assert_not_called()

    def test_runtime_budget_gate_requires_actual_ram_cpu_affinity_and_limits(self):
        for mode in full.MODES:
            result = self.make_origin(CASES[0], mode)
            self.assertTrue(full.runtime_budget_matches(result, mode))
            for container, key, value in [('runtime', 'budget_seconds', 900), ('runtime', 'threads', 4),
                ('runtime', 'memory_limit_mb', 8192), ('runtime', 'affinity_cpus', list(range(4))),
                ('usage', 'max_calls', 8), ('usage', 'max_output_tokens', 32000)]:
                with self.subTest(mode=mode, key=key):
                    changed = copy.deepcopy(result)
                    dest = changed['runtime'] if container == 'runtime' else changed['report']['llm_usage']
                    dest[key] = value
                    self.assertFalse(full.runtime_budget_matches(changed, mode))
                    dest.pop(key)
                    self.assertFalse(full.runtime_budget_matches(changed, mode))

    def test_equal_quality_is_valid_each_case_loaded_once_after_entire_barrier(self):
        self.origins()
        with patch('numpy.load', side_effect=self.fake_labels) as labels, redirect_stdout(io.StringIO()):
            code = full.evaluate(SimpleNamespace(protocol=self.path))
        self.assertEqual(code, 0)
        self.assertEqual(labels.call_count, 6)
        result = executor.read_json(self.output / 'comparison.json')
        self.assertTrue(result['passed'])
        self.assertFalse(result['quality_gain_required'])
        self.assertTrue(all(row['adaptive_vs_offline_utility_gain'] == 0 for row in result['cases']))
        self.assertEqual({row['metric'] for row in result['cases']}, set(METRICS))

    def test_negative_gain_does_not_invalidate_completed_honest_comparison(self):
        self.origins()
        self.make_origin(CASES[0], 'adaptive', values=[1, 2])
        with patch('numpy.load', side_effect=self.fake_labels), redirect_stdout(io.StringIO()):
            code = full.evaluate(SimpleNamespace(protocol=self.path))
        self.assertEqual(code, 0)
        result = executor.read_json(self.output / 'comparison.json')
        self.assertEqual(result['cases'][0]['adaptive_vs_offline_utility_gain'], -1.)

    def test_existing_comparison_lock_prevents_rescoring(self):
        self.origins()
        lock = self.output / 'evaluation_started.json'
        lock.write_text('{}')
        with patch('numpy.load') as labels, self.assertRaises(FileExistsError):
            full.evaluate(SimpleNamespace(protocol=self.path))
        labels.assert_not_called()

    def test_archive_input_evaluator_and_adapter_hashes_are_immutable(self):
        locations = [self.archive, self.root / 'cases/new_reg/data/test.csv',
                     self.root / 'evaluator/new_auc.npz']
        for path in locations:
            with self.subTest(path=path):
                original = path.read_bytes()
                path.write_bytes(original + b'changed')
                try:
                    with patch('numpy.load') as labels, self.assertRaises(ValueError):
                        full.verify(self.path)
                    labels.assert_not_called()
                finally:
                    path.write_bytes(original)
        data = copy.deepcopy(self.plan)
        data['dependency_sha256']['scripts/v18_benchmark_adapter.py'] = 'wrong'
        write_json(self.path, data)
        with self.assertRaises(ValueError):
            full.verify(self.path)

    def test_provider_schedule_settings_and_case_order_cannot_be_reinterpreted(self):
        original = self.path.read_bytes()
        for item in ('settings', 'schedule', 'cases', 'provider', 'executor_compatibility'):
            with self.subTest(item=item):
                plan = json.loads(original)
                if item == 'settings':
                    plan[item]['seconds'] = 900
                elif item == 'schedule':
                    plan[item][0]['cpus'] = '8-15'
                elif item == 'cases':
                    plan[item] = list(reversed(plan[item]))
                elif item == 'provider':
                    plan[item]['model'] = 'different-model'
                else:
                    plan[item]['three_mode_executor_completion_claimed'] = True
                write_json(self.path, plan)
                with self.assertRaises(ValueError):
                    full.verify(self.path)
                self.path.write_bytes(original)

    def test_missing_or_altered_harness_and_launch_are_rejected(self):
        for item in ('harness_receipt.json', 'launch.json'):
            self.origins()
            path = self.output / 'runs/offline/new_auc' / item
            path.unlink()
            with self.assertRaises(ValueError):
                full.completed(self.path, self.plan, self.protocol)
        self.origins()
        path = self.output / 'runs/offline/new_auc/launch.json'
        data = executor.read_json(path)
        data['cpus'] = '0-3'
        write_json(path, data)
        with self.assertRaises(ValueError):
            full.completed(self.path, self.plan, self.protocol)

    def test_run_rejects_undeclared_mode_cpu_case_and_changed_provider_before_dispatch(self):
        for case, mode, cpus in [(CASES[0], 'previous_offline', '0-7'),
                                  (CASES[0], 'offline', '8-15'), ('unknown', 'offline', '0-7')]:
            with patch.object(executor, 'run') as dispatched, patch('numpy.load') as labels:
                with self.assertRaises(ValueError):
                    full.run(SimpleNamespace(protocol=self.path, case=case, mode=mode, cpus=cpus))
            dispatched.assert_not_called()
            labels.assert_not_called()
        with patch.dict(os.environ, {'OPENAI_MODEL': 'different-model'}), patch.object(executor, 'run') as dispatched:
            with self.assertRaises(ValueError):
                full.run(SimpleNamespace(protocol=self.path, case=CASES[0], mode='adaptive', cpus='8-15'))
        dispatched.assert_not_called()

    def test_run_scopes_adapter_restores_old_functions_and_seals_failed_receipt(self):
        original_prediction, original_audit = executor.prediction_frame, executor.audit_research

        def dispatch(args):
            self.assertIs(executor.prediction_frame, adapter.prediction_frame)
            self.assertIs(executor.audit_research, adapter.audit_research)
            self.assertEqual(Path(args.protocol), self.protocol_path)
            self.make_origin(args.case, args.mode, passed=False, harness=False)
            return 1

        with patch.object(executor, 'run', side_effect=dispatch), patch('numpy.load') as labels:
            code = full.run(SimpleNamespace(protocol=self.path, case=CASES[0], mode='adaptive', cpus='8-15'))
        labels.assert_not_called()
        self.assertEqual(code, 1)
        self.assertIs(executor.prediction_frame, original_prediction)
        self.assertIs(executor.audit_research, original_audit)
        saved = executor.read_json(self.output / 'runs/adaptive' / CASES[0] / 'harness_receipt.json')
        self.assertEqual(saved['plan_sha256'], executor.digest(self.path))
        with patch.object(executor, 'run', side_effect=RuntimeError('prelaunch failure')):
            with self.assertRaises(RuntimeError):
                full.run(SimpleNamespace(protocol=self.path, case=CASES[1], mode='offline', cpus='0-7'))
        self.assertIs(executor.prediction_frame, original_prediction)
        self.assertIs(executor.audit_research, original_audit)
        self.assertFalse((self.output / 'runs/offline' / CASES[1] / 'harness_receipt.json').exists())

    def test_csv_adapter_validates_each_metric_schema_ids_and_public_sample_without_answers(self):
        self.origins()
        for name in CASES:
            info = self.protocol['cases'][name]
            path = self.output / 'runs/offline' / name / 'task/submission.csv'
            with patch('numpy.load') as labels:
                frame, test, sample, outputs = adapter.prediction_frame(path, info)
            labels.assert_not_called()
            self.assertEqual(outputs, ['target'])
            self.assertEqual(frame['row_id'].tolist(), ['e', 'f'])
        invalid = [('new_auc', 'e,1.01\nf,.9'), ('new_auc', 'e,nan\nf,.9'),
                   ('new_cluster', 'e,1.5\nf,2'), ('new_cluster', 'e,10\nf,2'),
                   ('new_text', 'e,unknown\nf,b'), ('new_text', 'e,\nf,b'),
                   ('new_reg', 'e,inf\nf,1'), ('new_reg', 'f,0\ne,1'),
                   ('new_reg', 'e,0\ne,1')]
        for name, body in invalid:
            with self.subTest(case=name, body=body):
                path = self.output / 'runs/offline' / name / 'task/submission.csv'
                path.write_text('row_id,target\n' + body + '\n')
                with patch('numpy.load') as labels, self.assertRaises(ValueError):
                    adapter.prediction_frame(path, self.protocol['cases'][name])
                labels.assert_not_called()

    def test_evaluation_retains_runtime_resource_failure_and_its_score(self):
        self.origins()
        path = self.output / 'runs/adaptive/new_reg/result.json'
        data = executor.read_json(path)
        data['runtime']['memory_limit_mb'] = 8192
        write_json(path, data)
        self.seal_harness('new_reg', 'adaptive')
        with patch('numpy.load', side_effect=self.fake_labels), redirect_stdout(io.StringIO()):
            self.assertEqual(full.evaluate(SimpleNamespace(protocol=self.path)), 1)
        result = executor.read_json(self.output / 'comparison.json')
        case = next(row for row in result['cases'] if row['case'] == 'new_reg')
        row = case['modes']['adaptive']
        self.assertFalse(row['passed'])
        self.assertFalse(row['runtime_budget_matches_plan'])
        self.assertEqual(row['outer_metrics'], {'rmse': 0.})

    def test_suite_waits_for_both_modes_before_next_case_even_on_failure(self):
        starts, finished = [], []

        def process(command, **kwargs):
            case, mode = command[command.index('--case') + 1], command[command.index('--mode') + 1]
            self.assertEqual(command[command.index('--cpus') + 1], full.CPUS[mode])
            prior = CASES[:CASES.index(case)]
            self.assertEqual(set(finished), {(name, m) for name in prior for m in full.MODES})
            starts.append((case, mode))

            def wait():
                finished.append((case, mode))
                return int((case, mode) == (CASES[0], 'adaptive'))

            return SimpleNamespace(wait=wait)

        with patch.object(full.subprocess, 'Popen', side_effect=process), patch('numpy.load') as labels, redirect_stdout(io.StringIO()):
            self.assertEqual(full.suite(SimpleNamespace(protocol=self.path)), 1)
        labels.assert_not_called()
        self.assertEqual(starts, [(case, mode) for case in CASES for mode in full.MODES])
        self.assertEqual(starts, finished)


class AdapterTests(unittest.TestCase):
    def test_roc_auc_positive_class_probabilities_and_original_direction(self):
        import numpy as np
        meta = {'task_type': 'classification', 'metric': 'roc_auc', 'id_columns': ['id'],
                'class_labels': ['negative', 'positive'], 'positive_class': 'positive'}
        scores = adapter.metric_values(meta, ['negative', 'positive', 'positive'], np.array([.1, .8, .7]), None, None)
        self.assertEqual(scores['roc_auc'], 1.)
        for invalid in ([0, 1.2, .5], [0, float('nan'), 1]):
            with self.assertRaises(ValueError):
                adapter.metric_values(meta, ['negative', 'positive', 'positive'], invalid, None, None)
        with self.assertRaises(ValueError):
            adapter.metric_values(meta, ['unexpected', 'positive'], [0, 1], None, None)

    def test_adjusted_rand_is_label_permutation_invariant_and_validates_contract(self):
        meta = {'task_type': 'clustering', 'metric': 'adjusted_rand', 'id_columns': ['id'], 'n_clusters': 10}
        self.assertEqual(adapter.metric_values(meta, [0, 0, 1, 1], [7, 7, 3, 3], None, None), {'adjusted_rand': 1.})
        for invalid in ([0.1, 0, 1, 1], [10, 10, 1, 1], [-1, -1, 0, 0], [0, 1], [0, float('inf'), 1, 1]):
            with self.assertRaises(ValueError):
                adapter.metric_values(meta, [0, 0, 1, 1], invalid, None, None)

    def test_string_macro_f1_keeps_declared_absent_classes(self):
        meta = {'task_type': 'classification', 'metric': 'macro_f1', 'id_columns': ['id'],
                'class_labels': ['b', 'e', 'm', 't']}
        scores = adapter.metric_values(meta, ['b', 'e'], ['b', 'e'], None, None)
        self.assertEqual(scores['macro_f1'], .5)
        self.assertEqual(scores['accuracy'], 1.)

    def research_fixture(self):
        trials = [{'trial_id': 'candidate', 'status': 'ok', 'candidate': {'family': 'a'}, 'semantic_fingerprint': 'a'},
                  {'trial_id': 'baseline', 'status': 'ok', 'candidate': {'family': 'b'}, 'semantic_fingerprint': 'b'}]
        fits, evaluations = [], {}
        for side, recipe, score in [('candidate', trials[0], .8), ('baseline', trials[1], .7)]:
            fit = {'trial_id': 'fit_' + side, 'purpose': 'secondary_validation', 'split_hash': 'train-only-hash',
                   'candidate': recipe['candidate'], 'semantic_fingerprint': recipe['semantic_fingerprint'],
                   'status': 'ok', 'score': score, 'worker_started': True, 'training_completed': True}
            fits.append(fit)
            evaluations[side] = [{'fit_trial_id': fit['trial_id'], 'fold_id': 'fold_0', 'split_hash': fit['split_hash'],
                                  'metric': 'roc_auc', 'status': 'ok', 'score': score}]
        result = {'trial_id': 'research_1', 'tool': 'validate_recipe_pair', 'status': 'ok',
            'action': {'tool': 'validate_recipe_pair', 'trial_id': 'candidate', 'baseline_trial_id': 'baseline'},
            'evaluations': evaluations, 'diagnostics': {'validation_audit': {
                'paired_folds': 1, 'mean_utility_gain': .1, 'min_utility_gain': .1}}}
        return trials, result, fits

    def test_roc_auc_research_audit_preserves_recipe_split_and_arithmetic_checks(self):
        trials, result, fits = self.research_fixture()
        self.assertTrue(adapter.audit_research(trials, [], [result], fits, 'adaptive')['passed'])
        self.assertFalse(executor.audit_research(trials, [], [result], fits, 'adaptive')['passed'])
        for field, value in [('candidate', {'family': 'wrong'}), ('split_hash', 'wrong'), ('score', .2)]:
            with self.subTest(field=field):
                changed = copy.deepcopy(fits)
                changed[0][field] = value
                self.assertFalse(adapter.audit_research(trials, [], [result], changed, 'adaptive')['passed'])
        changed = copy.deepcopy(result)
        changed['diagnostics']['validation_audit']['mean_utility_gain'] = .9
        self.assertFalse(adapter.audit_research(trials, [], [changed], fits, 'adaptive')['passed'])
        fact = {'fact_id': 'research_1:validation_audit.mean_utility_gain', 'value': .1}
        event = {'event': 'request', 'call': 1, 'evidence_summary': {
            'research_result_evidence': [{key: result.get(key) for key in
                ('trial_id', 'tool', 'action', 'status', 'score', 'utility', 'cached_from', 'retrieved_trial_id')}],
            'observed_facts': [fact]}}
        self.assertTrue(adapter.audit_research(trials, [event], [result], fits, 'adaptive')['passed'])
        event['evidence_summary']['observed_facts'][0]['value'] = .8
        self.assertFalse(adapter.audit_research(trials, [event], [result], fits, 'adaptive')['passed'])
        second = copy.deepcopy(result)
        second['trial_id'] = 'research_2'
        self.assertFalse(adapter.audit_research(trials, [], [result, second], fits, 'adaptive')['passed'])


if __name__ == '__main__':
    unittest.main()
