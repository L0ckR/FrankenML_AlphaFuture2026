"""Synthetic files, mocked providers/children; no model fitting or real labels."""
from contextlib import redirect_stdout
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
import run_v20_agent_comparison as r
import v20_benchmark_adapter as a


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + '\n')


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup); self.root = Path(tmp.name)
        env = patch.dict(os.environ, {'OPENAI_API_KEY': 'synthetic-secret',
            'OPENAI_BASE_URL': 'https://example.invalid/v1', 'OPENAI_MODEL': r.MODEL,
            'FRANKEN_LLM_PROVIDER_HEADERS': 'opencode_go'})
        env.start(); self.addCleanup(env.stop)
        entries = []
        tasks = [('classification', 'macro_f1'), ('regression', 'rmse'), ('classification', 'macro_f1'),
                 ('clustering', 'silhouette'), ('anomaly_detection', 'roc_auc'), ('ranking', 'ndcg_at_10'), ('regression', 'rmse')]
        for name, (task, metric) in zip(r.CASES, tasks):
            case = self.root / 'cases' / name; (case / 'data').mkdir(parents=True)
            output, target = 'prediction', None if task in {'clustering', 'anomaly_detection'} else 'prediction'
            files = {'task.md': 'Synthetic only.', 'data/train.csv': 'row_id,x\na,1\nb,2\n',
                'data/test.csv': 'row_id,x\nc,3\nd,4\n', 'data/data_dictionary.csv': 'column,role\nx,feature\n',
                'data/sample_submission.csv': f'row_id,{output}\nc,0\nd,0\n'}
            for filename, text in files.items(): (case / filename).write_text(text)
            labels = self.root / 'evaluator' / (name + '.npz'); labels.parent.mkdir(exist_ok=True)
            labels.write_bytes(b'not an NPZ: freeze/run cannot deserialize')
            meta = {'name': name, 'task_type': task, 'metric': metric, 'id_columns': ['row_id'],
                'target': target, 'output_column': output, 'class_labels': ['0', '1'],
                'n_clusters': 10, 'evaluation_transform': 'standardize_train', 'group_column': 'query_id',
                'audit_labels_previously_revealed': False, 'outer_split_seed': r.SEEDS[0],
                'planned_engine_seeds': list(r.SEEDS), 'selection_based_on_agent_performance': False,
                'evaluator_path': str(labels), 'evaluator_sha256': r.executor.digest(labels),
                'task_sha256': r.executor.digest(case / 'task.md'),
                'case_sha256': {f: r.executor.digest(case / f) for f in files if f != 'task.md'}}
            put(case / 'metadata.json', meta); entries.append({'case_directory': str(case), 'metadata': meta})
        self.manifest = self.root / 'manifest.json'; put(self.manifest, {'cases': entries})
        archive = self.root / 'archive.zip'
        with zipfile.ZipFile(archive, 'w') as z:
            z.writestr('solution.py', '# not executed\n'); z.write(ROOT / 'official/requirements.txt', 'requirements.txt')
        prev = patch.object(r, 'PREVIOUS_SHA256', r.executor.digest(archive)); prev.start(); self.addCleanup(prev.stop)
        self.args = SimpleNamespace(manifest=self.manifest, archive=archive, previous_archive=archive,
                                    output_root=self.root / 'comparison')
        with patch('numpy.load') as load, patch('pandas.read_csv') as csv, redirect_stdout(io.StringIO()):
            r.freeze(self.args)
        load.assert_not_called(); csv.assert_not_called()
        self.path = self.args.output_root / 'comparison_plan.json'; self.plan, self.executions = r.verify(self.path)

    def failed_receipts(self):
        for job in r.schedule():
            value = r.agent_receipt(self.path, self.plan, self.executions, job, 1, 'synthetic failure')
            put(self.path.parent / 'receipts' / r.job_id(job) / 'harness_receipt.json', value)

    def labels(self, path, **kwargs):
        import numpy as np
        self.assertTrue((self.path.parent / 'evaluation_started.json').exists())
        self.assertEqual(len(r.completed(self.path, self.plan, self.executions)), 32)
        class Context:
            def __enter__(self): return {'y_true': np.array([0, 1]), 'row_ids': np.array(['c', 'd'])}
            def __exit__(self, *args): pass
        return Context()

    def evidence(self, job, live=False):
        directory = r.run_directory(self.plan, job); work = directory / 'task/frankenml_runs/test'
        usage = {'enabled': live, 'toolkit_enabled': True, 'max_calls': 12, 'max_output_tokens': 64000,
            'calls_attempted': int(live), 'http_successful_calls': int(live), 'successful_calls': int(live)}
        put(directory / 'task/frankenml_report.json', {'llm_usage': usage, 'trials_attempted': 1,
            'refits_successful': 1, 'secondary_fit_budget': {'limit': 8, 'actual': 0, 'cache_hits': 0}})
        config = {'event': 'configuration', **usage, 'model': r.MODEL, 'configured': live}
        work.mkdir(parents=True, exist_ok=True); (work / 'llm_events.jsonl').write_text(json.dumps(config) + '\n')
        put(work / 'trials/t0/request.json', {'candidate': {}, 'work_dir': 'synthetic', 'toolkit_enabled': True,
            'seed': job['seed'], 'threads': 8})
        put(work / 'trials/t0/result.json', {'toolkit_enabled': True, 'actual_training_rows': 2})
        put(directory / 'trials.json', [{'trial_id': 't0', 'status': 'ok', 'semantic_fingerprint': 'abc', 'candidate': {}}])
        put(directory / 'research_results.json', [])
        return directory

    def success(self, job):
        directory = self.evidence(job, live=job['mode'] == 'adaptive')
        prediction = directory / 'task/submission.csv'; prediction.write_text('row_id,prediction\nc,0\nd,1\n')
        report = r.executor.read_json(directory / 'task/frankenml_report.json')
        a, b = map(int, job['cpus'].split('-'))
        runtime = {'budget_seconds': 10620, 'threads': 8, 'memory_limit_mb': 26000, 'affinity_cpus': list(range(a, b+1))}
        pp = Path(self.plan['executor_protocols'][str(job['seed'])]['path'])
        saved = {'completed': True, 'outer_labels_opened': False, 'case': job['case'], 'mode': job['mode'],
            'protocol_sha256': r.executor.digest(pp), 'archive_sha256': self.plan['archive_sha256'],
            'submission_sha256': r.executor.digest(prediction)}
        put(directory / 'prediction_freeze.json', saved)
        put(directory / 'result.json', {**saved, 'report': report, 'runtime': runtime, 'passed_pre_outer': True})
        put(directory / 'launch.json', {'settings': r.settings(job['seed']), 'cpus': job['cpus'],
            'protocol_sha256': r.executor.digest(pp), 'archive_sha256': self.plan['archive_sha256'],
            'case': job['case'], 'mode': job['mode']})
        attempt = self.path.parent / 'receipts' / r.job_id(job)
        put(attempt / 'environment_injection.json', {'job': job, 'llm_enabled': job['mode'] == 'adaptive',
            'controlled_environment': {'FRANKEN_LLM': str(int(job['mode'] == 'adaptive')),
                'FRANKEN_LLM_TOOLKIT': '1', 'FRANKEN_MAX_SECONDARY_FITS': '8'}})
        receipt = r.agent_receipt(self.path, self.plan, self.executions, job, 0, None)
        put(attempt / 'harness_receipt.json', receipt)
        return receipt, directory

    def test_exact_schedule_and_alternating_affinity(self):
        jobs = r.schedule(); self.assertEqual(len(jobs), 32); self.assertEqual(len({r.job_id(j) for j in jobs}), 32)
        self.assertEqual(sum(j['mode'] == 'previous_offline' for j in jobs), 4)
        for case in r.CASES:
            pairs = [[j for j in jobs if j['case'] == case and j['seed'] == seed and j['mode'] in r.MODES] for seed in r.SEEDS]
            self.assertEqual([{j['cpus'] for j in pair} for pair in pairs], [{'0-7', '8-15'}] * 2)
            self.assertNotEqual(pairs[0][0]['cpus'], pairs[1][0]['cpus'])
        self.assertEqual(self.executions[r.SEEDS[0]]['cases'], self.executions[r.SEEDS[1]]['cases'])
        self.assertNotIn('synthetic-secret', self.path.read_text())
        with self.assertRaises(FileExistsError): r.freeze(self.args)

    def test_source_provider_and_policy_tampering_fail_closed(self):
        plan = r.executor.read_json(self.path)
        for key, value in [('previous_archive_sha256', 'wrong'), ('win_rule', 'pick convenient margin'),
                           ('provider', {'model': 'changed', 'provider_headers': 'opencode_go'})]:
            with self.subTest(key=key):
                put(self.path, {**plan, key: value})
                with self.assertRaises(ValueError): r.verify(self.path)
        put(self.path, plan)
        self.args.archive.write_bytes(b'tampered')
        with self.assertRaises(ValueError): r.verify(self.path)

    def test_true_off_environment_and_new_only_secondary_cap(self):
        for mode in ('offline', 'adaptive', 'previous_offline'):
            job = next(j for j in r.schedule() if j['mode'] == mode)
            live = mode == 'adaptive'; env = {'FRANKEN_LLM': str(int(live)), 'PATH': '/bin'}
            if live: env['OPENAI_API_KEY'] = 'synthetic-secret'
            delegate = Mock(); dest = self.root / (mode + '.json')
            proxy = r.ControlledSubprocess(delegate, job, dest)
            command = ['taskset', '-c', job['cpus'], sys.executable, 'solution.py', 'task.md']
            proxy.Popen(command, env=env)
            actual = delegate.Popen.call_args.kwargs['env']
            self.assertEqual(actual['FRANKEN_LLM'], str(int(live))); self.assertEqual(actual['FRANKEN_LLM_TOOLKIT'], '1')
            self.assertEqual('FRANKEN_MAX_SECONDARY_FITS' in actual, mode != 'previous_offline')
            self.assertNotIn('synthetic-secret', dest.read_text())
            with self.assertRaises(ValueError): proxy.Popen(command, env=env)
        job = r.schedule()[0]
        with self.assertRaises(ValueError):
            r.ControlledSubprocess(Mock(), job, self.root / 'bad.json').Popen(
                ['taskset', '-c', job['cpus'], sys.executable, 'solution.py', 'task.md'],
                env={'FRANKEN_LLM': '0', 'OPENAI_API_KEY': 'should-not-be-in-off'})

    def test_missing_32nd_receipt_prevents_any_label_read_or_evaluation_marker(self):
        self.failed_receipts(); last = r.schedule()[-1]
        (self.path.parent / 'receipts' / r.job_id(last) / 'harness_receipt.json').unlink()
        with patch('numpy.load') as load, self.assertRaises(ValueError): r.evaluate(SimpleNamespace(protocol=self.path))
        load.assert_not_called(); self.assertFalse((self.path.parent / 'evaluation_started.json').exists())

    def test_all_failures_retained_and_each_labels_loaded_once_with_no_retry(self):
        self.failed_receipts()
        with patch('numpy.load', side_effect=self.labels) as load, redirect_stdout(io.StringIO()):
            self.assertEqual(r.evaluate(SimpleNamespace(protocol=self.path)), 1)
        self.assertEqual(load.call_count, 7)
        result = r.executor.read_json(self.path.parent / 'comparison.json')
        self.assertEqual(sum(len(c['runs']) for c in result['cases']), 32)
        self.assertTrue(all(not x['passed'] and x['outer_metrics'] == {} for c in result['cases'] for x in c['runs']))
        with patch('numpy.load') as load, self.assertRaises(FileExistsError): r.evaluate(SimpleNamespace(protocol=self.path))
        load.assert_not_called()

    def test_late_partial_artifact_and_receipt_tampering_block_barrier(self):
        self.failed_receipts(); job = r.schedule()[0]
        put(r.run_directory(self.plan, job) / 'late.json', {'unexpected': True})
        with patch('numpy.load') as load, self.assertRaisesRegex(ValueError, 'Changed completion'):
            r.evaluate(SimpleNamespace(protocol=self.path))
        load.assert_not_called()

    def test_actual_off_flag_calls_primary_and_secondary_counts_are_checked(self):
        job = r.schedule()[0]; directory = self.evidence(job)
        self.assertTrue(r.execution_evidence(directory, job)['passed'])
        report_path = directory / 'task/frankenml_report.json'; report = r.executor.read_json(report_path)
        report['llm_usage']['calls_attempted'] = 1; put(report_path, report)
        self.assertFalse(r.execution_evidence(directory, job)['passed'])
        report['llm_usage']['calls_attempted'] = 0; report['secondary_fit_budget']['actual'] = 9; put(report_path, report)
        self.assertFalse(r.execution_evidence(directory, job)['passed'])
        report['secondary_fit_budget']['actual'] = 0; report['trials_attempted'] = 2; put(report_path, report)
        self.assertFalse(r.execution_evidence(directory, job)['passed'])

    def test_run_failed_attempt_has_exclusive_receipt_and_no_label_access(self):
        job = r.schedule()[0]
        args = SimpleNamespace(protocol=self.path, case=job['case'], seed=job['seed'], mode=job['mode'], cpus=job['cpus'])
        with patch.object(r.executor, 'run', side_effect=RuntimeError('synthetic failure')), patch('numpy.load') as load, redirect_stdout(io.StringIO()):
            self.assertEqual(r.run(args), 1)
        load.assert_not_called()
        receipt = r.executor.read_json(self.path.parent / 'receipts' / r.job_id(job) / 'harness_receipt.json')
        self.assertTrue(receipt['completed']); self.assertFalse(receipt['passed'])
        with self.assertRaises(FileExistsError): r.run(args)

    def test_success_receipt_binds_prediction_and_actual_resources(self):
        self.failed_receipts(); job = r.schedule()[0]
        receipt, directory = self.success(job)
        self.assertTrue(receipt['passed']); self.assertEqual(len(r.completed(self.path, self.plan, self.executions)), 32)
        self.assertFalse(r.budget_matches({'runtime': {'budget_seconds': 10620, 'threads': 8,
            'memory_limit_mb': 26000, 'affinity_cpus': list(range(8,16))}}, job))
        (directory / 'task/submission.csv').write_text('row_id,prediction\nc,1\nd,0\n')
        with patch('numpy.load') as load, self.assertRaises(ValueError): r.evaluate(SimpleNamespace(protocol=self.path))
        load.assert_not_called()

    def test_live_receipt_can_be_output_valid_without_claiming_treatment(self):
        job = next(j for j in r.schedule() if j['mode'] == 'adaptive')
        receipt, _ = self.success(job)
        self.assertTrue(receipt['passed'])
        self.assertFalse(receipt['evidence']['treatment_received'])


class MetricTests(unittest.TestCase):
    def meta(self, task, metric):
        return {'task_type': task, 'metric': metric, 'id_columns': ['row_id'], 'output_column': 'prediction',
            'target': None if task in {'clustering', 'anomaly_detection'} else 'target',
            'class_labels': ['-1', '1'], 'n_clusters': 10, 'evaluation_transform': 'standardize_train', 'group_column': 'query_id'}

    def test_string_macro_f1_and_unrestricted_anomaly_scores(self):
        import pandas as pd
        table = pd.DataFrame({'row_id': ['a', 'b'], 'x': [1., 2.]})
        self.assertEqual(a.metric_values(self.meta('classification', 'macro_f1'), ['-1', '1'], ['-1', '1'], table, table)['macro_f1'], 1.)
        values = a.metric_values(self.meta('anomaly_detection', 'roc_auc'), [0, 1], [-200., 300.], table, table)
        self.assertEqual(values['roc_auc'], 1.)

    def test_clustering_fixed_geometry_and_undefined_assignments(self):
        import numpy as np
        import pandas as pd
        train = pd.DataFrame({'row_id': list('abcd'), 'x': [0., 1., 10., 11.]})
        test = pd.DataFrame({'row_id': list('efgh'), 'x': [0., .1, 10., 10.1]})
        meta = self.meta('clustering', 'silhouette')
        result = a.metric_values(meta, ['a', 'a', 'b', 'b'], [0, 0, 1, 1], train, test)
        self.assertGreater(result['silhouette'], .9); self.assertEqual(result['adjusted_rand_index'], 1.)
        with self.assertRaises(ValueError): a.metric_values(meta, [0]*4, [0]*4, train, test)
        changed = test.copy(); changed['x'] += 1000
        self.assertTrue(np.isfinite(a.metric_values(meta, ['a','a','b','b'], [0,0,1,1], train, changed)['silhouette']))

    def test_ndcg_exponential_gain_ties_and_query_boundaries(self):
        import numpy as np
        import pandas as pd
        table = pd.DataFrame({'row_id': range(20), 'query_id': [0]*10+[1]*10})
        truth = np.tile(np.arange(10), 2); meta = self.meta('ranking', 'ndcg_at_10')
        self.assertAlmostEqual(a.metric_values(meta, truth, truth, table, table)['ndcg_at_10'], 1.)
        self.assertLess(a.metric_values(meta, truth, np.zeros(20), table, table)['ndcg_at_10'], 1.)
        with self.assertRaises(ValueError): a.metric_values(meta, truth[:-1], truth[:-1], table, table.iloc[:-1])

    def test_retaining_anchor_after_real_request_is_not_forced_to_train_novel_recipe(self):
        report = {'llm_usage': {'calls_attempted': 1, 'http_successful_calls': 1, 'successful_calls': 1}}
        events = [{'event': 'request', 'call': 1, 'request_sha256': 'a'*64, 'evidence_summary': {}},
            {'event': 'response', 'call': 1, 'request_sha256': 'a'*64, 'status': 'ok',
             'response_model': r.MODEL, 'response': {'decision': 'retain baseline'}}]
        audit = a.audit_llm(report, [], events, 'adaptive')
        self.assertTrue(audit['passed']); self.assertTrue(audit['treatment_received'])
        self.assertFalse(audit['legacy_activity_gates']['novel_llm_candidate_trained'])
        events[-1]['request_sha256'] = 'wrong'
        self.assertFalse(a.audit_llm(report, [], events, 'adaptive')['passed'])

    def test_provider_failure_retained_separately_without_inventing_success(self):
        report = {'llm_usage': {'calls_attempted': 1, 'http_successful_calls': 0, 'successful_calls': 0}}
        events = [{'event': 'request', 'call': 1, 'request_sha256': 'a'*64, 'evidence_summary': {}},
            {'event': 'response', 'call': 1, 'request_sha256': 'a'*64, 'status': 'error', 'error': 'synthetic timeout'}]
        audit = a.audit_llm(report, [], events, 'adaptive')
        self.assertTrue(audit['passed']); self.assertTrue(audit['treatment_received'])
        self.assertFalse(audit['provider_success_observed']); self.assertEqual(len(audit['provider_failures']), 1)


if __name__ == '__main__': unittest.main()
