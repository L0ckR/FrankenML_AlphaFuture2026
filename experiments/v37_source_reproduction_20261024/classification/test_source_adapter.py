"""Synthetic contracts only: no optimizer steps, source data, API or CUDA fits."""
import copy
import json
import pickle
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import source_adapter as a
import reproduce as r


class FeatureContracts(unittest.TestCase):
    def frame(self):
        return pd.DataFrame({'n': [0., 1., 2., 3., 4., np.nan, 6., 7.],
            'constant': np.ones(8), 'cat': ['b', 'a', 'a', None, 'b', 'a', 'b', 'a']})

    def test_vendor_exact_and_importable(self):
        manifest = a.verified_vendor()
        self.assertEqual(manifest['tabnet_commit'], '02f394f039024a16eec6ce548e2cb9961b65c18b')
        import imblearn
        self.assertEqual(imblearn.__version__, '0.12.4')

    def test_fit_only_state_unchanged_by_future(self):
        prep = a.FitOnlyFeatures().fit(self.frame())
        before = pickle.dumps(prep)
        future = pd.DataFrame({'n': [1e15, -1e15, np.nan], 'constant': [3., 7., np.inf], 'cat': ['unseen', 'a', None]})
        transformed = prep.transform(future)
        self.assertTrue(np.isfinite(transformed).all())
        self.assertEqual(before, pickle.dumps(prep))

    def test_predict_batch_invariance(self):
        prep = a.FitOnlyFeatures().fit(self.frame())
        whole = prep.transform(self.frame())
        separate = np.vstack([prep.transform(self.frame().iloc[[i]]) for i in range(8)])
        np.testing.assert_array_equal(whole, separate)

    def test_schema_order_rejected(self):
        prep = a.FitOnlyFeatures().fit(self.frame())
        with self.assertRaisesRegex(ValueError, 'schema'):
            prep.transform(self.frame()[['cat', 'n', 'constant']])

    def test_real_synthetic_resampling_preserves_class_set(self):
        rng = np.random.default_rng(13)
        y = np.repeat(np.arange(3), [120, 40, 20])
        x = rng.normal(size=(len(y), 5)) + y[:, None] * .9
        xx, yy, meta = a.resample_fit(x, y, n_classes=3, seed=31, threads=1)
        self.assertEqual(set(yy), {0, 1, 2})
        self.assertTrue(meta['training_only'])
        self.assertEqual(meta['counts_before'], [120, 40, 20])
        self.assertEqual(len(xx), len(yy))

    def test_missing_class_refused_without_fallback(self):
        with self.assertRaisesRegex(ValueError, 'at least two'):
            a.resample_fit(np.zeros((7, 2)), np.array([0] * 6 + [1]), n_classes=2, seed=1, threads=1)

    def test_adasyn_rounding_failure_remains_explicit(self):
        rng = np.random.default_rng(13)
        y = np.repeat(np.arange(3), [120, 90, 55])
        x = rng.normal(size=(len(y), 5)) + y[:, None] * .9
        with self.assertRaisesRegex(ValueError, 'No samples will be generated'):
            a.resample_fit(x, y, n_classes=3, seed=31, threads=1)

    def test_full_preprocessing_query_state_is_fixed(self):
        rng = np.random.default_rng(13)
        y = np.repeat(np.arange(3), [120, 40, 20])
        frame = pd.DataFrame(rng.normal(size=(len(y), 5)) + y[:, None] * .9)
        pipeline = a.CorePipeline()
        matrix, labels = pipeline.fit_transform(frame, y, n_classes=3, seed=31, threads=1)
        before = pickle.dumps(pipeline)
        future = frame.iloc[:4].copy(); future.iloc[0, :] = 1e10
        query = pipeline.transform(future)
        self.assertEqual(before, pickle.dumps(pipeline))
        self.assertEqual(query.shape[1], matrix.shape[1]); self.assertEqual(len(matrix), len(labels))

    def test_probability_contract(self):
        self.assertEqual(a.check_probabilities(np.array([[.1, .9]]), 1, 2).shape, (1, 2))
        for invalid in [np.array([[1., 1.]]), np.array([[np.nan, 1.]]), np.array([[-.1, 1.1]])]:
            with self.assertRaises(ValueError): a.check_probabilities(invalid, 1, 2)

    def test_refit_rejects_validation_before_pipeline(self):
        with patch.object(a.CorePipeline, 'fit_transform') as transformed:
            with self.assertRaisesRegex(ValueError, 'Refit cannot inspect'):
                a.fit_model(self.frame(), np.arange(8) % 2, self.frame(), np.arange(8) % 2,
                    family='cnn_bilstm', n_classes=2, seed=1, threads=1, seconds=10,
                    device='cpu', locked_epochs=1)
            transformed.assert_not_called()


class ArchitectureContracts(unittest.TestCase):
    def test_cnn_forward_no_training(self):
        import torch
        torch.set_num_threads(1)
        for features in (1, 4, 17):
            model = a.make_cnn(features, 10).eval()
            with torch.no_grad(): value = model(torch.ones(3, features))
            self.assertEqual(tuple(value.shape), (3, 10))
            self.assertTrue(torch.isfinite(value).all())
            self.assertEqual(model.lstm1.hidden_size, 64)
            self.assertEqual(model.lstm2.hidden_size, 128)
            self.assertEqual(model.dropout.p, .6)

    def test_tabnet_constructor_no_fit(self):
        from pytorch_tabnet.tab_model import TabNetClassifier
        model = TabNetClassifier(n_d=64, n_a=64, n_steps=5, n_shared=2, n_independent=2,
            gamma=1.5, device_name='cpu', verbose=0)
        self.assertEqual((model.n_d, model.n_a, model.n_steps, model.gamma), (64, 64, 5, 1.5))
        self.assertFalse(hasattr(model, 'network'))

    def test_untrained_cnn_serialization(self):
        import torch
        from types import SimpleNamespace
        torch.manual_seed(3)
        pipeline = SimpleNamespace(selected=np.arange(5))
        model = a.make_cnn(5, 3).eval()
        bundle = {'family': 'cnn_bilstm', 'pipeline': pipeline, 'n_classes': 3, 'device': 'cpu',
                  'model': model, 'metadata': {'never_fitted': True}}
        with tempfile.TemporaryDirectory() as td:
            a.save_model(bundle, Path(td) / 'model')
            loaded = a.load_model(Path(td) / 'model'); loaded['model'].eval()
            x = torch.arange(20, dtype=torch.float32).reshape(4, 5)
            with torch.no_grad():
                np.testing.assert_array_equal(model(x).numpy(), loaded['model'](x).numpy())


class SelectionContracts(unittest.TestCase):
    def rows(self):
        return {'anchor_catboost': {'status': 'PASS', 'development': {'macro_f1': .6}},
                'tabnet': {'status': 'PASS', 'development': {'macro_f1': .64}},
                'cnn_bilstm': {'status': 'PASS', 'development': {'macro_f1': .62}}}

    def test_choose_primary_before_confirmation(self):
        lock = r.choose_lock(self.rows())
        self.assertEqual(lock['selected_family'], 'tabnet')
        self.assertTrue(lock['confirmation_not_yet_scored'])

    def test_tie_favors_fixed_anchor(self):
        rows = self.rows()
        for row in rows.values(): row['development']['macro_f1'] = .6
        self.assertEqual(r.choose_lock(rows)['selected_family'], 'anchor_catboost')

    def test_unavailable_source_is_not_retried(self):
        rows = self.rows(); rows['tabnet'] = {'status': 'FAIL'}
        lock = r.choose_lock(rows)
        self.assertEqual(lock['selected_family'], 'cnn_bilstm')
        self.assertEqual(lock['ineligible'], ['tabnet'])

    def test_missing_anchor_stops(self):
        rows = self.rows(); rows['anchor_catboost']['status'] = 'FAIL'
        with self.assertRaisesRegex(ValueError, 'anchor'): r.choose_lock(rows)

    def test_duplicate_groups_cannot_cross_split(self):
        frame = pd.DataFrame({'x': [1., 2., 1., 4., 5., 6.]})
        split = dict(train_indices=[0, 1], valid_indices=[2, 3], confirmation_indices=[4, 5])
        with self.assertRaisesRegex(ValueError, 'Duplicate'): r.validate_partitions(frame, split)

    def test_partition_coverage_exact(self):
        frame = pd.DataFrame({'x': range(6)})
        split = dict(train_indices=[0, 1], valid_indices=[2, 3], confirmation_indices=[4, 5])
        self.assertEqual([len(v) for v in r.validate_partitions(frame, split)], [2, 2, 2])
        split['confirmation_indices'] = [4, 4]
        with self.assertRaisesRegex(ValueError, 'partition'): r.validate_partitions(frame, split)

    def test_row_id_hash_tracks_order(self):
        frame = pd.DataFrame({'id': [1, 2]})
        self.assertNotEqual(r.row_id_sha(frame, ['id']), r.row_id_sha(frame.iloc[::-1], ['id']))

    def test_missing_target_class_counts_in_macro(self):
        out = r.score(np.array([0, 0]), np.array([[.9, .1], [.8, .2]]), ['a', 'b'])
        self.assertEqual(out['macro_f1'], .5)
        self.assertEqual(out['class_support'], [2, 0])

    def test_development_does_not_inspect_confirmation_targets(self):
        split = dict(train_indices=[0, 1], valid_indices=[2, 3], confirmation_indices=[4, 5])
        frame = pd.DataFrame({'id': range(6), 'x': range(6), 'target': ['a', 'b', 'a', 'b', None, 'unknown']})
        with patch.object(r, 'validate_request', return_value=(split, ['a', 'b'])), patch.object(r.pd, 'read_csv', return_value=frame):
            _, y, _, _ = r.load_inputs({'train_csv': 'synthetic.csv', 'target': 'target', 'id_columns': ['id']},
                                      20261028, label_scope='development')
        np.testing.assert_array_equal(y, [0, 1, 0, 1, -1, -1])


class WorkerContracts(unittest.TestCase):
    def fixture(self, td, stage):
        root = Path(td)
        barrier = root / 'barrier.json'
        r.write_new(barrier, {'ready': True, 'terminal_count': 2, 'plan_sha256': r.PROTOCOL_SHA})
        request = root / 'input.json'
        r.write_new(request, {'target': 'target', 'id_columns': ['id'], 'test_features_csv': 'not_read.csv'})
        output = root / stage; output.mkdir()
        spec = {'stage': stage, 'input_request': str(request), 'barrier_receipt': str(barrier),
            'barrier_sha256': r.sha(barrier), 'seed': 20261028, 'threads': 1,
            'output': str(output), 'study_output': str(root), 'seconds': 10}
        frame = pd.DataFrame({'x': range(12)})
        inputs = frame, np.arange(12) % 2, [np.arange(6), np.arange(6, 10), np.arange(10, 12)], ['a', 'b']
        return root, output, spec, inputs

    def test_search_uses_fit_and_valid_only(self):
        with tempfile.TemporaryDirectory() as td:
            root, output, spec, inputs = self.fixture(td, 'search'); spec['family'] = 'tabnet'
            path = root / 'stage.json'; r.write_new(path, spec)
            bundle = {'metadata': {'best_epoch': 3}}
            with (patch.object(r, 'load_inputs', return_value=inputs), patch.object(r, 'fit_dispatch', return_value=bundle) as fit,
                  patch.object(r, 'bundle_save'), patch.object(r, 'predict', return_value=np.tile([.6, .4], (4, 1)))):
                r.worker(path)
            args = fit.call_args.args
            self.assertEqual(list(args[0].index), list(range(6)))
            self.assertEqual(list(args[2].index), list(range(6, 10)))
            self.assertFalse(r.read(output / 'result.json')['confirmation_queried'])

    def test_confirmation_compares_only_locked_and_anchor(self):
        with tempfile.TemporaryDirectory() as td:
            root, output, spec, inputs = self.fixture(td, 'confirmation')
            lock = root / 'locked.json'
            r.write_new(lock, {'selected_family': 'tabnet', 'anchor_family': 'anchor_catboost'})
            spec.update(lock_path=str(lock), lock_sha256=r.sha(lock))
            path = root / 'stage.json'; r.write_new(path, spec)
            def predictions(bundle, frame, classes):
                self.assertEqual(list(frame.index), [10, 11])
                return np.array([[.8, .2], [.8, .2]]) if bundle == 'tabnet' else np.array([[.8, .2], [.2, .8]])
            with (patch.object(r, 'load_inputs', return_value=inputs), patch.object(r, 'bundle_load', side_effect=lambda p:p.parent.name) as load,
                  patch.object(r, 'predict', side_effect=predictions)):
                r.worker(path)
            result = r.read(output / 'result.json')
            self.assertEqual(result['final_family'], 'anchor_catboost')
            self.assertEqual(result['compared_families'], ['tabnet', 'anchor_catboost'])
            self.assertEqual(load.call_count, 2)

    def test_refit_all_train_no_validation_and_prediction_order(self):
        with tempfile.TemporaryDirectory() as td:
            root, output, spec, inputs = self.fixture(td, 'refit')
            conf = root / 'confirmation.json'; r.write_new(conf, {'final_family': 'tabnet'})
            (root / 'tabnet').mkdir()
            r.write_new(root / 'tabnet/result.json', {'status': 'PASS', 'family': 'tabnet', 'fit': {'best_epoch': 7}})
            spec.update(confirmation_result=str(conf), confirmation_sha256=r.sha(conf))
            path = root / 'stage.json'; r.write_new(path, spec)
            bundle = {'metadata': {'full_refit_completed': True}}
            test = pd.DataFrame({'id': [99, 32], 'x': [13, 15]})
            with (patch.object(r, 'load_inputs', return_value=inputs), patch.object(r, 'fit_dispatch', return_value=bundle) as fit,
                  patch.object(r, 'bundle_save'), patch.object(r.pd, 'read_csv', return_value=test),
                  patch.object(r, 'predict', return_value=np.array([[.4, .6], [.2, .8]]))):
                r.worker(path)
            self.assertEqual(len(fit.call_args.args[0]), 12)
            self.assertIsNone(fit.call_args.args[2]); self.assertIsNone(fit.call_args.args[3])
            self.assertEqual(fit.call_args.kwargs['locked_epochs'], 7)
            result = r.read(output / 'result.json')
            self.assertEqual(result['classes'], ['a', 'b'])
            self.assertEqual(result['test_row_id_sha256'], r.row_id_sha(test, ['id']))
            self.assertFalse(result['external_labels_read'])

    def test_corrupt_barrier_refused_before_training_input_read(self):
        with tempfile.TemporaryDirectory() as td:
            root, output, spec, inputs = self.fixture(td, 'search')
            spec['barrier_sha256'] = '0' * 64
            path = root / 'stage.json'; r.write_new(path, spec)
            with patch.object(r, 'load_inputs') as load:
                with self.assertRaisesRegex(ValueError, 'barrier'): r.worker(path)
                load.assert_not_called()


if __name__ == '__main__': unittest.main()
