"""Observer-only synthetic fixtures; no real study answers, fits or HTTP."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('interim_v25', ROOT / 'scripts/log_v25_interim_metrics.py')
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(m.canonical(value))


class InterimTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('interim_runner_fixture', ROOT / 'scripts/run_v25_subset_comparison.py')
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        cls.scoring = runner.helpers()[1].scoring

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def fixture(self, classification=False, label_ids=None):
        case = self.root / 'public' / 'tiny'
        (case / 'data').mkdir(parents=True)
        (case / 'task.md').write_text('synthetic task')
        (case / 'data/train.csv').write_text('id,x,y\na,0,0\nb,1,1\n')
        (case / 'data/test.csv').write_text('id,x\n001,2\n002,3\n')
        (case / 'data/sample_submission.csv').write_text('id,y\n001,0\n002,0\n')
        meta = {'task_type': 'classification' if classification else 'regression',
                'metric': 'macro_f1' if classification else 'rmse',
                'target': 'y', 'output_column': 'y', 'id_columns': ['id']}
        if classification:
            # Leading-zero labels must remain strings, including absent class.
            meta['class_labels'] = ['01', '02', '03']
        labels = self.root / 'evaluator.npz'
        np.savez(labels, y_true=np.array(['01', '02']) if classification else np.array([2., 4.]),
                 row_ids=np.array(['001', '002'] if label_ids is None else label_ids))
        entry = {'path': str(case), 'metadata': meta, 'evaluator_path': str(labels),
                 'evaluator_sha256': m.file_sha(labels), 'input_sha256': {
                     str(p.relative_to(case)): m.file_sha(p) for p in case.rglob('*') if p.is_file()}}
        job = {'arm': 'subset_v25', 'case': 'tiny', 'seed': 1}
        plan = {'cases': {'tiny': entry}, 'schedule': [job]}
        protocol = self.root / 'comparison_plan.json'
        write(protocol, plan)
        write(self.root / 'interim_evaluation_amendment.json', {
            'plan_sha256': m.file_sha(protocol), 'authorization': 'explicit synthetic request',
            'all_eight_completed_before_first_external_evaluation': False,
            'metrics_returned_to_training_agents': False})
        task = self.root / 'runs/subset_v25/tiny/task'
        task.mkdir(parents=True)
        (task / 'task.md').write_text('synthetic task')
        directory = task / 'frankenml_runs/20261022T000000_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
        state_path = directory / 'submission_state.json'
        prediction = b'id,y\n001,01\n002,01\n' if classification else b'id,y\n001,2\n002,2\n'
        self.publish(task, state_path, prediction)
        return m.Observer(protocol, plan, self.scoring), job, task, state_path

    def publish(self, task, state_path, data, full=False):
        prediction = task / 'submission.csv'
        prediction.write_bytes(data)
        trial = 't000_12345678'
        evidence_id = ('refit_' if full else '') + trial
        evidence = state_path.parent / ('refits' if full else 'trials') / evidence_id / 'evidence.json'
        write(evidence, {'trial_id': evidence_id, 'status': 'ok', 'training_completed': True,
                         'split_hash': 'full_training' if full else 'inner'})
        state = {'schema_version': 1, 'run_id': state_path.parent.name,
            'task_path': str(task / 'task.md'), 'task_sha256': m.file_sha(task / 'task.md'),
            'output_path': str(prediction), 'artifact_path': str(prediction), 'written_at_unix': 1.,
            'source': 'full_data_refit' if full else 'selected_validation_models', 'trained_prediction': True,
            'csv_sha256': m.digest(data), 'csv_bytes': len(data), 'rows': 2, 'columns': ['id', 'y'],
            'members': [{'trial_id': trial, 'weight': 1., 'full_data_refit': full,
                         'fit_evidence_sha256': m.file_sha(evidence)}],
            'refits_successful': int(full), 'full_refit_complete': full}
        state['state_sha256'] = m.digest(m.canonical(state))
        write(state_path, state)

    def receipt(self, observer, job, task, passed=False):
        write(task.parent / 'harness_receipt.json', {'completed': True, 'job': job,
            'plan_sha256': observer.plan_sha, 'prediction_path': str(task / 'submission.csv'),
            'prediction_sha256': m.file_sha(task / 'submission.csv'), 'passed': passed,
            'checks': {'prediction_contract': True, 'release_context_policy': passed}, 'error': None})

    def test_canonical_rmse_and_no_repeat_but_final_transition(self):
        observer, job, task, state = self.fixture()
        one = observer.tick()['rows'][0]
        self.assertAlmostEqual(one['metrics']['rmse'], 2 ** .5)
        self.assertFalse(one['full_refit_complete'])
        self.assertFalse(one['completed'])
        with patch.object(self.scoring, 'metric_values', side_effect=AssertionError('Repeated scoring')):
            observer.tick()
            self.receipt(observer, job, task)
            final = observer.tick()['rows'][0]
        rows = (observer.output / 'metrics.jsonl').read_text().splitlines()
        self.assertEqual(len(rows), 2)
        self.assertTrue(final['final_snapshot_processed'])
        self.assertFalse(final['raw_technical_pass'])
        self.assertEqual(final['raw_failed_checks'], ['release_context_policy'])
        self.assertEqual(final['prediction_sha256'], one['prediction_sha256'])
        self.assertEqual(len((observer.output / 'latest.csv').read_text().splitlines()), 2)

    def test_real_canonical_f1_declared_classes_and_string_labels(self):
        observer, _, _, _ = self.fixture(classification=True)
        row = observer.tick()['rows'][0]
        self.assertAlmostEqual(row['metrics']['macro_f1'], (2 / 3) / 3)
        self.assertEqual(row['metrics']['accuracy'], .5)

    def test_provenance_transition_same_bytes_logs_full_refit(self):
        observer, job, task, state = self.fixture()
        observer.tick()
        self.publish(task, state, (task / 'submission.csv').read_bytes(), full=True)
        row = observer.tick()['rows'][0]
        self.assertTrue(row['full_refit_complete'])
        self.assertEqual(len((observer.output / 'metrics.jsonl').read_text().splitlines()), 2)

    def test_ids_rejected_without_loading_answers(self):
        observer, _, task, state = self.fixture()
        self.publish(task, state, b'id,y\n002,2\n001,4\n')
        with patch.object(observer, 'case_data', side_effect=AssertionError('Must reject IDs before answers')):
            row = observer.tick()['rows'][0]
        self.assertIsNone(row['metrics'])
        self.assertIn('CSV schema', row['diagnostic_error'])

    def test_evaluator_ids_must_match_order_no_reindex(self):
        observer, _, _, _ = self.fixture(label_ids=['002', '001'])
        with patch.object(self.scoring, 'metric_values', side_effect=AssertionError('Must not score')):
            row = observer.tick()['rows'][0]
        self.assertIn('evaluator IDs differ', row['diagnostic_error'])

    def test_malformed_publication_retry_then_recovery(self):
        observer, _, task, state = self.fixture()
        self.publish(task, state, b'id,y\n001,broken\n002,2\n')
        self.assertIsNone(observer.tick()['rows'][0]['metrics'])
        self.publish(task, state, b'id,y\n001,2\n002,4\n')
        self.assertEqual(observer.tick()['rows'][0]['metrics']['rmse'], 0.)

    def test_changed_csv_or_state_during_read_is_not_scored(self):
        observer, _, task, state = self.fixture()
        (task / 'submission.csv').write_bytes(b'id,y\n001,999\n002,2\n')
        with patch.object(observer, 'score', side_effect=AssertionError('Mismatching publication')):
            self.assertIn('CSV and provenance differ', observer.tick()['rows'][0]['diagnostic_error'])
        self.publish(task, state, b'id,y\n001,2\n002,4\n')
        original = Path.read_bytes
        count = 0
        def changing(path):
            nonlocal count
            data = original(path)
            if path == state:
                count += 1
                if count == 2:
                    return data + b' '
            return data
        with patch.object(Path, 'read_bytes', changing):
            with self.assertRaisesRegex(ValueError, 'Publication changed'):
                m.stable_snapshot(task, state)

    def test_amendment_and_evaluator_hash_are_required(self):
        observer, _, _, _ = self.fixture()
        (self.root / 'evaluator.npz').write_bytes(b'changed')
        self.assertIn('Evaluator hash changed', observer.tick()['rows'][0]['diagnostic_error'])
        write(observer.amendment, {'plan_sha256': 'wrong'})
        with self.assertRaisesRegex(ValueError, 'Protocol or observer amendment changed'):
            observer.tick()
        with self.assertRaisesRegex(ValueError, 'amendment required'):
            m.Observer(observer.protocol, observer.plan, self.scoring)

    def test_final_receipt_hash_and_fit_evidence_cannot_be_bypassed(self):
        observer, job, task, state = self.fixture()
        self.receipt(observer, job, task)
        path = task.parent / 'harness_receipt.json'
        value = m.read_json(path)
        value['prediction_sha256'] = 'wrong'
        write(path, value)
        row = observer.tick()['rows'][0]
        self.assertIn('receipt prediction hash mismatch', row['diagnostic_error'])
        self.assertIsNone(row['metrics'])
        self.receipt(observer, job, task)
        next(state.parent.glob('trials/*/evidence.json')).write_text('{}')
        self.assertIn('fit evidence hash changed', observer.tick()['rows'][0]['diagnostic_error'])


if __name__ == '__main__':
    unittest.main()
