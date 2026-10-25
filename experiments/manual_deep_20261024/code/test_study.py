"""Small synthetic contract tests, never benchmark/model-selection evidence."""
import importlib.util
import json
from pathlib import Path
import pickle
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

SPEC = importlib.util.spec_from_file_location('manual_study', Path(__file__).with_name('study.py'))
s = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(s)


class Contracts(unittest.TestCase):
    def test_weak_member_can_improve_complete_blend(self):
        y = np.zeros(20)
        records = {'good': {'valid': np.ones(20), 'score': 1., 'recipe': {'family': 'a'}},
                   'weak': {'valid': np.full(20, -3.), 'score': 3., 'recipe': {'family': 'b'}}}
        result = s.ensemble_search(records, y, 'regression')
        self.assertLess(result['score'], .01)
        self.assertIn('weak', result['weights'])
        self.assertAlmostEqual(sum(result['weights'].values()), 1.)

    def test_exact_partition_integrity(self):
        good = dict(train_indices=[1, 3], valid_indices=[0], confirmation_indices=[2], excluded_indices=[])
        self.assertEqual(sum(len(p) for p in s.validate_partitions(good, 4)), 4)
        good['confirmation_indices'] = [1]
        with self.assertRaises(ValueError):
            s.validate_partitions(good, 4)

    def test_global_macro_f1_missing_class(self):
        self.assertAlmostEqual(s.score(np.array([0, 0]), np.array([[1., 0.], [1., 0.]]), 'classification'), .5)

    def test_worker_real_naive_bayes_fit_and_fixed_refit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            X = pd.DataFrame({'value': np.r_[np.arange(12), np.arange(12) + 20], 'category': ['a', 'b'] * 12})
            y = np.repeat([0, 1], 12)
            payload = root / 'payload.pkl'
            with payload.open('wb') as f:
                pickle.dump(dict(X_fit=X, y_fit=y, X_stop=X.iloc[:4], y_stop=y[:4],
                                 X_query=X.iloc[4:8], task_metadata={}), f)
            source = Path(__file__).resolve().parents[3] / 'versions/v30_rev1_sequential/src'
            plan = dict(modules={'c': str(Path(__file__).with_name('classification') / 'research.py')},
                        source_path=str(source), settings=dict(seed=17, threads=1),
                        cases={'c': {'metadata': dict(task_type='classification', class_labels=['a', 'b'])}})
            recipe = dict(family='gaussian_nb', params={'var_smoothing': 1e-6})
            rec, pred = s.run_fit(root, plan, 'c', payload, recipe, 0, 20.)
            self.assertTrue(rec['passed'], rec)
            self.assertEqual(pred['query'].shape, (4, 2))
            self.assertGreater(rec['result']['best_iteration'], 0)

    def test_controller_locks_before_confirmation_and_refit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'case' / 'data'
            data.mkdir(parents=True)
            pd.DataFrame({'id': range(8), 'x': range(8), 'target': ['a', 'b'] * 4}).to_csv(data / 'train.csv', index=False)
            pd.DataFrame({'id': [8, 9], 'x': [8, 9]}).to_csv(data / 'test.csv', index=False)
            split = root / 'split.json'
            s.write_new(split, dict(train_indices=[0, 1, 2, 3], valid_indices=[4, 5], confirmation_indices=[6, 7], excluded_indices=[]))
            ctor = root / 'constructor.json'
            s.write_new(ctor, {'split_info': {'kind': 'stratified_group'}})
            adapter = root / 'adapter.py'
            adapter.write_text('def initial_candidates():\n return [{"family":"lightgbm","params":{},"name":str(i)} for i in range(8)]\n')
            # Different fingerprints needed; name is deliberately excluded.
            adapter.write_text('def initial_candidates():\n return [{"family":"lightgbm","params":{"depth":i+1}} for i in range(8)]\n')
            case = dict(path=str(data.parent), input_sha256={f'data/{n}': s.sha(data / n) for n in ('train.csv', 'test.csv')},
                        metadata=dict(task_type='classification', metric='macro_f1', class_labels=['a', 'b'],
                                      target='target', output_column='target', id_columns=['id']))
            plan = dict(settings=dict(seconds=3600, seed=17, threads=1), modules={'c': str(adapter)}, source_path=str(root),
                        cases={'c': case}, splits={'c': dict(path=str(split), sha256=s.sha(split))},
                        constructors={'c': dict(path=str(ctor), sha256=s.sha(ctor))})
            protocol = root / 'study_plan.json'
            s.write_new(protocol, plan)
            clock = [0.]
            refits = []

            def fake_fit(out, _, case_name, payload, recipe, number, seconds, refit=False):
                with Path(payload).open('rb') as f:
                    p = pickle.load(f)
                self.assertNotIn('y_confirmation', p)
                self.assertNotIn('y_outer', p)
                if refit:
                    self.assertTrue((out / 'decision_locked.json').exists())
                    self.assertTrue((out / 'confirmation.json').exists())
                    self.assertIsNone(p['X_stop'])
                    self.assertIsNone(p['y_stop'])
                    self.assertEqual(recipe['params']['best_iteration'], 3)
                    refits.append(recipe)
                clock[0] += 100. if refit else 400.
                directory = out / ('refits' if refit else 'trials') / str(number).zfill(5)
                directory.mkdir(parents=True)
                valid = np.array([[.8, .2], [.2, .8]])
                query = np.tile(valid, (1 if refit else 2, 1))
                np.savez_compressed(directory / 'predictions.npz', valid=valid, query=query)
                return dict(passed=True, wall_seconds=10., hard_timeout=False, result={'best_iteration': 3}), dict(valid=valid, query=query)

            with patch.object(s, 'time', types.SimpleNamespace(monotonic=lambda: clock[0], time=lambda: 0.)), \
                    patch.object(s, 'no_network'), patch.object(s, 'run_fit', fake_fit):
                result = s.attempt(protocol, 'c')
            self.assertEqual(result, 0, s.read(root / 'runs/c/receipt.json'))
            self.assertTrue(refits)
            receipt = s.read(root / 'runs/c/receipt.json')
            self.assertTrue(receipt['passed'])
            self.assertFalse(receipt['outer_labels_read'])
            self.assertEqual(list(pd.read_csv(receipt['prediction_path'])['id']), [8, 9])


if __name__ == '__main__':
    unittest.main()
