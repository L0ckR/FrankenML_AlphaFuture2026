"""Synthetic contracts and mocked subprocesses only; no fitting or API calls."""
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
from unittest.mock import Mock, patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_v19_toolkit_comparison as full


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + '\n')


class ToolkitComparisonTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        env = patch.dict(os.environ, {'OPENAI_API_KEY': 'synthetic-private-key',
            'OPENAI_BASE_URL': 'https://example.invalid/v1', 'OPENAI_MODEL': full.MODEL,
            'FRANKEN_LLM_PROVIDER_HEADERS': 'opencode_go'})
        env.start(); self.addCleanup(env.stop)
        entries = []
        for index, name in enumerate(full.CASES):
            path = self.root / 'cases' / name; (path / 'data').mkdir(parents=True)
            regression = index % 2 == 0
            target = 'target' if index < 2 else ('Appliances' if regression else 'category')
            data = {'task.md': 'Synthetic fixture only.',
                'data/train.csv': f'row_id,x,{target}\na,1,0\nb,2,1\n',
                'data/test.csv': 'row_id,x\nc,3\nd,4\n',
                'data/sample_submission.csv': f'row_id,{target}\nc,0\nd,0\n',
                'data/data_dictionary.csv': f'column,role\nrow_id,id\nx,feature\n{target},target\n'}
            for filename, contents in data.items(): (path / filename).write_text(contents)
            labels = self.root / 'evaluator' / (name + '.npz')
            labels.parent.mkdir(exist_ok=True); labels.write_bytes(b'not an actual NPZ: never load')
            meta = {'name': name, 'task_type': 'regression' if regression else 'classification',
                'metric': 'rmse' if regression else 'macro_f1', 'target': target,
                'output_kind': 'values' if regression else 'labels', 'output_column': target,
                'output_columns': ['row_id', target], 'id_columns': ['row_id'], 'train_rows': 2, 'test_rows': 2,
                'class_labels': ['0', '1'], 'audit_labels_previously_revealed': index < 2,
                'evaluator_path': str(labels), 'evaluator_sha256': full.executor.digest(labels),
                'task_sha256': full.executor.digest(path / 'task.md'),
                'case_sha256': {p: full.executor.digest(path / p) for p in data if p != 'task.md'}}
            put(path / 'metadata.json', meta)
            entries.append({'case_directory': str(path), 'metadata': meta})
        self.old, self.fresh = self.root / 'original.json', self.root / 'fresh.json'
        put(self.old, {'cases': entries[:2]}); put(self.fresh, {'cases': entries[2:]})
        archive = self.root / 'synthetic.zip'
        with zipfile.ZipFile(archive, 'w') as zip:
            zip.writestr('solution.py', '# never executed\n')
            zip.write(ROOT / 'official/requirements.txt', 'requirements.txt')
        self.output = self.root / 'comparison'
        self.freeze_args = SimpleNamespace(original_manifest=self.old, fresh_manifest=self.fresh,
            archive=archive, output_root=self.output)
        with patch('numpy.load') as load, patch('pandas.read_csv') as csv, redirect_stdout(io.StringIO()):
            full.freeze(self.freeze_args)
        load.assert_not_called(); csv.assert_not_called()
        self.path = self.output / 'comparison_plan.json'
        self.plan, self.executions = full.verify(self.path)

    def agent(self, case, arm, prediction=True, passed=True, scores=None):
        pp = Path(self.plan['executor_protocols'][arm]['path'])
        directory = pp.parent / 'runs/adaptive' / case
        task = directory / 'task'; work = task / 'frankenml_runs/synthetic'
        work.mkdir(parents=True, exist_ok=True)
        target = self.executions[arm]['cases'][case]['metadata']['target']
        path = task / 'submission.csv'
        if prediction:
            a, b = scores or (0, 1)
            path.write_text(f'row_id,{target}\nc,{a}\nd,{b}\n')
        usage = {'enabled': True, 'configured': True, 'toolkit_enabled': full.ENABLED[arm],
            'max_calls': 12, 'max_output_tokens': 64000}
        report = {'llm_usage': usage, 'split_hash': 'same-' + case}
        put(task / 'frankenml_report.json', report)
        configuration = {**usage, 'event': 'configuration', 'model': full.MODEL,
            'loop': 'adaptive', 'features_enabled': True}
        (work / 'llm_events.jsonl').write_text(json.dumps(configuration) + '\n')
        for kind in ('trials/t001', 'research_fits/s001', 'refits/r001'):
            p = work / kind
            put(p / 'request.json', {'candidate': {}, 'work_dir': str(p), 'toolkit_enabled': full.ENABLED[arm]})
            put(p / 'result.json', {'actual_training_rows': 2, 'toolkit_enabled': full.ENABLED[arm]})
        start, end = map(int, full.CPUS[arm].split('-'))
        runtime = {'budget_seconds': 10620, 'threads': 8, 'memory_limit_mb': 26000,
            'affinity_cpus': list(range(start, end + 1))}
        put(task / 'frankenml_runtime.json', runtime)
        receipt = {'completed': True, 'outer_labels_opened': False, 'case': case, 'mode': 'adaptive',
            'protocol_sha256': full.executor.digest(pp), 'archive_sha256': self.plan['archive_sha256'],
            'submission_sha256': full.executor.digest(path) if prediction else None}
        put(directory / 'prediction_freeze.json', receipt)
        put(directory / 'result.json', {**receipt, 'passed_pre_outer': passed, 'runtime': runtime,
            'report': report, 'wall_seconds': 10, 'failure_diagnostics': {}, 'llm_audit': {'passed': passed}})
        put(directory / 'launch.json', {'case': case, 'mode': 'adaptive', 'settings': full.SETTINGS,
            'cpus': full.CPUS[arm], 'protocol_sha256': full.executor.digest(pp), 'archive_sha256': self.plan['archive_sha256']})
        attempt = self.output / 'receipts' / arm / case
        put(attempt / 'environment_injection.json', {'arm': arm, 'toolkit_enabled': full.ENABLED[arm],
            'only_injected_key': 'FRANKEN_LLM_TOOLKIT',
            'controlled_environment': {'FRANKEN_LLM_TOOLKIT': str(int(full.ENABLED[arm]))}})
        saved = full.agent_receipt(self.path, self.plan, self.executions, case, arm, 0 if passed else 1, None)
        put(attempt / 'harness_receipt.json', saved)
        return directory

    def reference(self, case, prediction=True, passed=True):
        directory = self.output / 'references/runs' / case
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / 'submission.csv'
        target = full.references.RECIPES[case]['target']
        if prediction: path.write_text(f'row_id,{target}\nc,0\nd,1\n')
        result = {'status': 'ok', 'prediction_sha256': full.executor.digest(path)} if prediction else None
        if result is not None: put(directory / 'worker_result.json', result)
        receipt = {'case': case, 'completed': True, 'passed': passed, 'returncode': 0 if passed else 1,
            'timeout': False, 'reference_plan_sha256': self.plan['reference_plan_sha256'],
            'prediction_sha256': full.executor.digest(path) if prediction else None,
            'prediction_usable': passed, 'worker_result': result, 'outer_scored': False}
        put(directory / 'harness_receipt.json', receipt)
        origin = full.reference_origin(self.plan, case)
        start, end = map(int, full.REFERENCE_CPUS[case].split('-'))
        put(self.output / 'receipts/reference' / case / 'harness_receipt.json', {
            'kind': 'reference', 'case': case, 'completed': True, 'plan_sha256': full.executor.digest(self.path),
            'reference_plan_sha256': self.plan['reference_plan_sha256'], 'returncode': 0 if passed else 1,
            'error': None, 'origin_error': None, 'origin': origin, 'passed': passed,
            'artifacts_sha256': full.reference_artifacts(self.plan, case),
            'affinity_cpus': list(range(start, end + 1)), 'outer_labels_opened': False})

    def all_origins(self, **kwargs):
        for case in full.CASES:
            for arm in full.ARMS: self.agent(case, arm, **kwargs)
        for case in full.FRESH: self.reference(case, **kwargs)

    def labels(self, path, **kwargs):
        import numpy as np
        self.assertTrue((self.output / 'evaluation_started.json').exists())
        agents, refs = full.completed(self.path, self.plan, self.executions)
        self.assertEqual((len(agents), len(refs)), (8, 2))
        class Labels:
            def __enter__(self): return {'y_true': np.array([0, 1]), 'row_ids': np.array(['c', 'd'])}
            def __exit__(self, *args): pass
        return Labels()

    def test_freeze_both_adaptive_same_source_and_complete_ten_run_plan(self):
        self.assertEqual(self.plan['settings'], full.SETTINGS)
        self.assertEqual(self.plan['reference_settings']['seconds'], 600)
        self.assertEqual(len(self.plan['schedule']), 10)
        for p in self.executions.values():
            self.assertEqual(p['archive_sha256'], self.plan['archive_sha256'])
        self.assertTrue(self.plan['case_evaluation_scope']['original_regression']['audit_labels_previously_revealed'])
        self.assertNotIn('synthetic-private-key', self.path.read_text())
        with self.assertRaises(FileExistsError): full.freeze(self.freeze_args)

    def test_frozen_archive_or_reference_settings_change_blocks_verification(self):
        p = Path(self.plan['reference_plan']); value = full.executor.read_json(p)
        value['seconds'] = 601; put(p, value)
        with self.assertRaisesRegex(ValueError, 'changed'): full.verify(self.path)

    def test_injection_changes_only_flag_preserves_private_env_and_does_not_log_key(self):
        before = {'FRANKEN_LLM': '1', 'FRANKEN_SECONDS': '10620', 'OPENAI_API_KEY': 'do-not-save', 'PATH': '/bin'}
        observed = []
        for arm in full.ARMS:
            delegate = Mock(); path = self.root / (arm + '.json')
            proxy = full.ToolkitSubprocess(delegate, arm, full.CPUS[arm], path)
            command = ['taskset', '-c', full.CPUS[arm], sys.executable, 'solution.py', 'task.md']
            proxy.Popen(command, env=before, cwd='/synthetic')
            env = delegate.Popen.call_args.kwargs['env']; observed.append(env)
            self.assertEqual({k: v for k, v in env.items() if k != 'FRANKEN_LLM_TOOLKIT'}, before)
            self.assertNotIn('do-not-save', path.read_text())
            with self.assertRaises(ValueError): proxy.Popen(command, env=before)
        self.assertEqual(observed[0]['FRANKEN_LLM_TOOLKIT'], '0')
        self.assertEqual(observed[1]['FRANKEN_LLM_TOOLKIT'], '1')
        self.assertNotIn('FRANKEN_LLM_TOOLKIT', before)

    def test_worker_flags_include_primary_secondary_and_refit(self):
        directory = self.agent('original_regression', 'toolkit_off')
        evidence = full.toolkit_evidence(directory, 'toolkit_off')
        self.assertTrue(evidence['passed']); self.assertEqual(evidence['worker_results'], 3)
        changed = directory / 'task/frankenml_runs/synthetic/refits/r001/result.json'
        put(changed, {'actual_training_rows': 2, 'toolkit_enabled': True})
        self.assertFalse(full.toolkit_evidence(directory, 'toolkit_off')['passed'])

    def test_orphan_worker_result_cannot_escape_arm_flag_audit(self):
        directory = self.agent('original_regression', 'toolkit_off')
        put(directory / 'task/frankenml_runs/synthetic/refits/orphan/result.json',
            {'actual_training_rows': 2, 'toolkit_enabled': True})
        evidence = full.toolkit_evidence(directory, 'toolkit_off')
        self.assertFalse(evidence['passed'])
        self.assertTrue(any('Orphan' in e for e in evidence['errors']))

    def test_missing_any_of_ten_receipts_blocks_before_lock_and_labels(self):
        self.all_origins()
        last = self.output / 'receipts/reference/pricerunner_text/harness_receipt.json'; last.unlink()
        with patch('numpy.load') as load, self.assertRaises((ValueError, FileNotFoundError)):
            full.evaluate(SimpleNamespace(protocol=self.path))
        load.assert_not_called(); self.assertFalse((self.output / 'evaluation_started.json').exists())

    def test_all_failed_completed_origins_remain_and_no_scores_are_fabricated(self):
        self.all_origins(prediction=False, passed=False)
        with patch('numpy.load', side_effect=self.labels) as load, redirect_stdout(io.StringIO()):
            self.assertEqual(full.evaluate(SimpleNamespace(protocol=self.path)), 1)
        self.assertEqual(load.call_count, 4)
        result = full.executor.read_json(self.output / 'comparison.json')
        self.assertEqual(len(result['cases']), 4)
        self.assertTrue(all(not arm['passed'] and arm['outer_metrics'] == {} for row in result['cases'] for arm in row['arms'].values()))

    def test_tampered_worker_evidence_blocks_even_with_unchanged_legacy_result(self):
        self.all_origins()
        path = self.output / 'arms/toolkit_on/runs/adaptive/appliances_energy/task/frankenml_runs/synthetic/research_fits/s001/result.json'
        put(path, {'toolkit_enabled': True, 'actual_training_rows': 9999})
        with patch('numpy.load') as load, self.assertRaisesRegex(ValueError, 'changed agent receipt'):
            full.evaluate(SimpleNamespace(protocol=self.path))
        load.assert_not_called()

    def test_failed_reference_partial_artifact_cannot_change_after_completion(self):
        self.all_origins(prediction=False, passed=False)
        put(self.output / 'references/runs/appliances_energy/worker_result.json', {'status': 'late-result'})
        with patch('numpy.load') as load, self.assertRaisesRegex(ValueError, 'artifacts changed'):
            full.evaluate(SimpleNamespace(protocol=self.path))
        load.assert_not_called()

    def test_metric_direction_and_one_shot_evaluation(self):
        self.all_origins()
        self.agent('original_regression', 'toolkit_off', scores=(2, 3))
        self.agent('original_classification_shift', 'toolkit_off', scores=(1, 0))
        with patch('numpy.load', side_effect=self.labels), redirect_stdout(io.StringIO()):
            self.assertEqual(full.evaluate(SimpleNamespace(protocol=self.path)), 0)
        rows = full.executor.read_json(self.output / 'comparison.json')['cases']
        self.assertEqual(rows[0]['toolkit_on_vs_off_utility_gain'], 2.)
        self.assertEqual(rows[1]['toolkit_on_vs_off_utility_gain'], 1.)
        self.assertTrue(rows[2]['reference']['unequal_agent_wall_budget'])
        with patch('numpy.load') as load, self.assertRaises(FileExistsError):
            full.evaluate(SimpleNamespace(protocol=self.path))
        load.assert_not_called()

    def test_admitted_executor_exception_retained_without_retry_or_global_proxy_leak(self):
        args = SimpleNamespace(protocol=self.path, case='original_regression', arm='toolkit_off', cpus='0-7')
        original = full.executor.subprocess
        with patch.object(full.executor, 'run', side_effect=RuntimeError('synthetic execution failure')), redirect_stdout(io.StringIO()):
            self.assertEqual(full.run(args), 1)
        self.assertIs(full.executor.subprocess, original)
        path = self.output / 'receipts/toolkit_off/original_regression/harness_receipt.json'
        value = full.executor.read_json(path)
        self.assertTrue(value['completed']); self.assertFalse(value['passed']); self.assertTrue(value['failure_retained'])
        self.assertFalse(value['origin_available'])
        with patch.object(full.executor, 'run') as rerun, self.assertRaises(FileExistsError): full.run(args)
        rerun.assert_not_called()


if __name__ == '__main__': unittest.main()
