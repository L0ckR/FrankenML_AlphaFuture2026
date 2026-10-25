"""Actual isolated workers: subset identity, labels, refit and transport safety."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'src'),
               str(Path(__file__).resolve().parent)]
from frankenml_config import Config
from frankenml_engine import Engine
from frankenml_async import AsyncSearch
from frankenml_harness import HarnessJournal
from frankenml_screening import make_screening_plan
from frankenml_screening_runtime import HypothesisScreening
from test_confirmation_engine_v20 import synthetic_task


class WorkerScreeningTests(unittest.TestCase):
    @staticmethod
    def _runtime_engine(root, kind, execution):
        task = synthetic_task(root, kind)
        config = Config(seconds=600, threads=1, memory_mb=4096,
                        llm=False, llm_execution=execution, screening=True,
                        refit=False, trial_seconds=15)
        with patch('frankenml_engine.Config.from_env', return_value=config), \
                patch('frankenml_engine.load_task', return_value=task):
            engine = Engine(task.task_path, time.monotonic())
        # A scheduling fixture, not a measured speed claim. This makes the
        # otherwise very cheap synthetic linear model eligible for screening.
        engine.records.append({'trial_id': 'parent_fixture', 'status': 'ok',
            'elapsed_seconds': 40.,
            'candidate': {'family': 'linear', 'params': {'alpha': 1., 'C': 1.}}})
        engine.async_search = AsyncSearch(engine)
        candidate = {'family': 'linear', 'params': {'alpha': 2., 'C': 2.},
                     'parent_id': 'parent_fixture', 'origin': 'llm'}
        return engine, candidate

    def test_previous_screening_keyword_fails_in_real_lifecycle_before_any_worker(self):
        """Replay the exact old call without changing source or saved archives."""
        for execution in ('sync', 'async'):
            with self.subTest(execution=execution), tempfile.TemporaryDirectory() as tmp:
                engine, candidate = self._runtime_engine(Path(tmp), 'classification', execution)
                screening = HypothesisScreening(engine)
                lifecycle = engine.async_search.lifecycle
                self.assertIsInstance(lifecycle, HarnessJournal)
                real_start = lifecycle.start

                def previous_keyword(kind, identifier, **metadata):
                    if metadata.get('phase') == 'hypothesis_screening':
                        metadata['purpose'] = metadata.pop('phase')
                    return real_start(kind, identifier, **metadata)

                with patch.object(lifecycle, 'start', side_effect=previous_keyword), \
                        patch.object(engine, 'run_trial', wraps=engine.run_trial) as worker:
                    result = screening.evaluate(candidate, protected_seconds=10.)
                self.assertEqual(result['status'], 'error')
                self.assertEqual(result['error'], 'ValueError: Non-allowlisted lifecycle metadata')
                self.assertEqual(result['action'], 'promote_full')
                self.assertEqual(result['physical_fit_attempts'], 0)
                worker.assert_not_called()
                self.assertFalse(screening.fits)
                self.assertEqual(lifecycle.summary()['active'], [])
                self.assertEqual(lifecycle.summary()['completed_intervals'], 0)

    def test_real_screening_runtime_journals_subset_workers_and_full_promotion(self):
        """Exercise evaluate -> _fit -> real lifecycle -> isolated ML worker."""
        for execution in ('sync', 'async'):
            for kind in ('regression', 'classification'):
                with self.subTest(execution=execution, kind=kind), \
                        tempfile.TemporaryDirectory() as tmp, \
                        patch.dict(os.environ, {'OPENBLAS_NUM_THREADS': '1',
                                                'OMP_NUM_THREADS': '1'}, clear=False):
                    engine, candidate = self._runtime_engine(Path(tmp), kind, execution)
                    coordinator = engine.async_search
                    self.assertIsInstance(coordinator.lifecycle, HarnessJournal)
                    self.assertEqual(coordinator.allow_overlap, execution == 'async')
                    screening = HypothesisScreening(engine)
                    output_snapshot = lambda: (engine.task.output_path.read_bytes()
                                               if engine.task.output_path.exists() else None)
                    output_before = output_snapshot()
                    primary_ids = [row['trial_id'] for row in engine.records]
                    with patch.object(coordinator, 'worker_tick',
                                      wraps=coordinator.worker_tick) as observed:
                        result = screening.evaluate(candidate, protected_seconds=10.)
                    self.assertEqual(result['status'], 'ok', result.get('error', result.get('reason')))
                    self.assertGreaterEqual(result['physical_fit_attempts'], 2)
                    self.assertEqual(result['physical_fit_attempts'], len(screening.fits))
                    self.assertTrue(observed.called, 'Real subprocess must use the owner polling hook')
                    self.assertIsNone(coordinator.worker)
                    self.assertFalse(result['publication_authorized'])
                    self.assertTrue(result['full_promotion_required'])
                    self.assertEqual([row['trial_id'] for row in engine.records], primary_ids)
                    self.assertFalse(engine.successes)
                    self.assertFalse(engine.confirmation_predictions)
                    self.assertEqual(output_snapshot(), output_before)
                    starts = [row for row in engine.journal.events
                              if row['event'] == 'harness_execution_started']
                    finishes = [row for row in engine.journal.events
                                if row['event'] == 'harness_execution_finished']
                    fit_ids = [row['trial_id'] for row in screening.fits]
                    self.assertEqual([row['identifier'] for row in starts], fit_ids)
                    self.assertEqual([row['identifier'] for row in finishes], fit_ids)
                    self.assertTrue(all(row['kind'] == 'model' and
                                        row['phase'] == 'hypothesis_screening' for row in starts))
                    self.assertTrue(all('purpose' not in row for row in starts))
                    self.assertTrue(all(row['status'] == 'ok' for row in finishes))
                    self.assertEqual(coordinator.lifecycle.summary()['active'], [])
                    self.assertEqual(coordinator.lifecycle.summary()['completed_intervals'], len(fit_ids))
                    for record in screening.fits:
                        self.assertEqual(record['status'], 'ok', record.get('error'))
                        self.assertTrue(record['worker_started'])
                        self.assertTrue(record['training_started'])
                        self.assertTrue(record['training_completed'])
                        self.assertEqual(record['purpose'], 'hypothesis_screening')
                        self.assertFalse(record['publication_authorized'])
                        self.assertLess(record['actual_training_rows'], len(engine.train_idx))
                        self.assertEqual(record['actual_validation_rows'], len(engine.valid_idx))
                        directory = Path(record['path'])
                        self.assertEqual(directory.parent.name, 'screen_fits')
                        self.assertFalse((directory / 'input.pkl').exists())
                        worker_result = json.loads((directory / 'result.json').read_text())
                        self.assertEqual(worker_result['actual_confirmation_rows'], 0)
                        split_path = directory / 'screen_split.npz'
                        self.assertEqual(record['fidelity']['split_file_sha256'],
                                         hashlib.sha256(split_path.read_bytes()).hexdigest())
                        with np.load(split_path) as split:
                            self.assertTrue(set(split['train_idx']) < set(engine.train_idx))
                            self.assertFalse(set(split['train_idx']) & set(engine.confirmation_idx))
                            np.testing.assert_array_equal(split['valid_idx'], engine.valid_idx)
                    # Do not assert that these arbitrary synthetic models win.
                    # A screened-out recipe also has the existing full-fidelity
                    # second-chance route; either route must train again.
                    if result['action'] != 'promote_full':
                        result = screening.evaluate(candidate, protected_seconds=10.)
                        self.assertEqual(result['reason'], 'previously_screened_full_fidelity_second_chance')
                        self.assertEqual(result['physical_fit_attempts'], 0)
                    self.assertEqual(result['action'], 'promote_full')
                    full, _, _ = engine.run_trial(candidate, 'primary_promotion', 15.)
                    self.assertEqual(full['status'], 'ok', full.get('error'))
                    screening.record_full_result(result['trial_id'], full)
                    self.assertEqual(result['full_trial_id'], 'primary_promotion')
                    self.assertTrue(result['full_training_completed'])
                    self.assertEqual(result['full_training_rows'], len(engine.train_idx))
                    self.assertEqual(full['purpose'], 'primary_search')
                    self.assertEqual(set(engine.confirmation_predictions), {'primary_promotion'})
                    self.assertEqual(coordinator.lifecycle.summary()['active'], [])
                    self.assertFalse(screening.summary()['subset_predictions_enter_ensemble'])
                    self.assertEqual(output_snapshot(), output_before)

    def test_real_subset_workers_do_not_publish_or_read_confirmation_labels(self):
        for kind in ('regression', 'classification'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp, \
                    patch.dict(os.environ, {'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}, clear=False):
                root = Path(tmp)
                task = synthetic_task(root, kind)
                config = Config(seconds=120, threads=1, memory_mb=4096,
                                llm=False, screening=True, refit=True, trial_seconds=15)
                with patch('frankenml_engine.Config.from_env', return_value=config), \
                        patch('frankenml_engine.load_task', return_value=task):
                    e = Engine(task.task_path, time.monotonic())
                initial_output = task.output_path.read_bytes() if task.output_path.exists() else None
                rungs, plan = make_screening_plan(task.X, e.train_idx, e.valid_idx, e.split_info,
                    task_type=kind, y_train=task.y[e.train_idx], groups=task.groups,
                    n_classes=len(task.classes), seed=config.seed)
                self.assertTrue(plan['available'], plan)
                rung = rungs[0]
                recipe = {'family': 'linear', 'params': {'alpha': 1., 'C': 1.}}
                record, pred, _ = e.run_trial(recipe, 'screen_worker', 15.,
                    evaluation={**rung, 'purpose': 'hypothesis_screening'})
                self.assertEqual(record['status'], 'ok', record.get('error'))
                self.assertEqual(record['purpose'], 'hypothesis_screening')
                self.assertEqual(record['actual_training_rows'], rung['train_rows'])
                self.assertEqual(record['actual_validation_rows'], len(e.valid_idx))
                self.assertFalse(record['publication_authorized'])
                self.assertFalse(e.records)
                self.assertFalse(e.successes)
                self.assertFalse(e.confirmation_predictions)
                self.assertEqual(task.output_path.read_bytes() if task.output_path.exists() else None, initial_output)
                directory = Path(record['path'])
                self.assertEqual(directory.parent.name, 'screen_fits')
                self.assertFalse((directory/'input.pkl').exists())
                output = json.loads((directory/'result.json').read_text())
                self.assertEqual(output['actual_confirmation_rows'], 0)
                split_path = directory/'screen_split.npz'
                self.assertEqual(record['fidelity']['split_file_sha256'],
                                 hashlib.sha256(split_path.read_bytes()).hexdigest())
                with np.load(split_path) as split:
                    self.assertTrue(set(split['train_idx']) < set(e.train_idx))
                    self.assertFalse(set(split['train_idx']) & set(e.confirmation_idx))
                    np.testing.assert_array_equal(split['valid_idx'], e.valid_idx)
                # A primary promotion always executes again at full fidelity;
                # it cannot reuse the reduced-data prediction as a primary fit.
                full, _, _ = e.run_trial(recipe, 'primary_worker', 15.)
                self.assertEqual(full['status'], 'ok', full.get('error'))
                self.assertEqual(full['purpose'], 'primary_search')
                self.assertEqual(full['actual_training_rows'], len(e.train_idx))
                self.assertIn('primary_worker', e.confirmation_predictions)
                self.assertNotIn('screen_worker', e.confirmation_predictions)


if __name__ == '__main__':
    unittest.main()
