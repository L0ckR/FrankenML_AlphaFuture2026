"""Tiny real predictors and trusted workers on synthetic data; one thread, no API."""
import copy
import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from frankenml_fitted_transforms import FittedTransforms
from frankenml_models import fit_predict, predict_bundle
from frankenml_sandbox import _landlock_abi, run_worker


def data():
    rng = np.random.default_rng(1921)
    train = pd.DataFrame({'x': np.linspace(-2., 2., 60), 'z': rng.normal(size=60),
                          'cohort': np.tile(['a', 'b', 'c'], 20)})
    valid = pd.DataFrame({'x': np.linspace(10., 20., 18), 'z': np.linspace(-20., 20., 18),
                          'cohort': ['new'] * 9 + ['a'] * 9})
    test = pd.DataFrame({'x': np.linspace(-1000., 1000., 18), 'z': np.linspace(50., 100., 18),
                         'cohort': ['test_only'] * 9 + ['b'] * 9})
    return train, valid, test


def controls():
    return {'fitted_transforms': {
        'numeric': [{'column': 'x', 'kind': 'quantile_normal', 'n_quantiles': 16},
                    {'column': 'z', 'kind': 'winsorize', 'lower': .1, 'upper': .9}],
        'groups': [{'by': ['cohort'], 'columns': ['x'], 'statistics': ['count', 'mean', 'deviation']}]}}


def train(X, y, valid, yv, test, recipe, task_type='regression', **kwargs):
    with threadpool_limits(limits=1):
        return fit_predict(X, y, valid, test, y_valid=yv, candidate=recipe,
            task_type=task_type, metric='macro_f1' if task_type == 'classification' else 'ndcg@3' if task_type == 'ranking' else 'rmse',
            n_classes=3 if task_type == 'classification' else 0, seed=1921, threads=1, max_seconds=3., **kwargs)


class FittedPipelineTests(unittest.TestCase):
    def assert_fitted_state_equal(self, expected, actual):
        """Exact values/types across objects, without assuming pickle aliasing."""
        self.assertIs(type(expected), type(actual))
        if isinstance(expected, np.ndarray):
            self.assertEqual(expected.dtype, actual.dtype)
            self.assertEqual(expected.shape, actual.shape)
            np.testing.assert_array_equal(expected, actual, strict=True)
        elif isinstance(expected, dict):
            self.assertEqual(expected.keys(), actual.keys())
            for key in expected:
                self.assert_fitted_state_equal(expected[key], actual[key])
        elif isinstance(expected, (list, tuple)):
            self.assertEqual(len(expected), len(actual))
            for left, right in zip(expected, actual):
                self.assert_fitted_state_equal(left, right)
        elif hasattr(expected, '__dict__'):
            self.assert_fitted_state_equal(vars(expected), vars(actual))
        else:
            self.assertEqual(expected, actual)

    def assert_serialized_shard_invariance(self, bundle, X):
        state = pickle.dumps(bundle.features.fitted_transforms_)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pkl'
            path.write_bytes(pickle.dumps(bundle, protocol=pickle.HIGHEST_PROTOCOL))
            restored = pickle.loads(path.read_bytes())
            self.assert_fitted_state_equal(bundle.features.fitted_transforms_, restored.features.fitted_transforms_)
            # Reload can change shared string identities (e.g. sklearn's
            # n_quantiles key) and pickle memo layout before any inference.
            # Mutation checks compare each object's own before/after bytes.
            restored_state = pickle.dumps(restored.features.fitted_transforms_)
            together = predict_bundle(restored, X)
            shards = np.concatenate([predict_bundle(restored, X.iloc[:3]), predict_bundle(restored, X.iloc[3:11]),
                                     predict_bundle(restored, X.iloc[11:])], axis=0)
            np.testing.assert_allclose(together, shards, rtol=1e-12, atol=1e-12)
            order = np.arange(len(X))[::-1]
            np.testing.assert_allclose(together[order], predict_bundle(restored, X.iloc[order]), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(together, predict_bundle(bundle, X), rtol=1e-12, atol=1e-12)
            self.assertEqual(restored_state, pickle.dumps(restored.features.fitted_transforms_))
            self.assertEqual(state, pickle.dumps(bundle.features.fitted_transforms_))
            self.assert_fitted_state_equal(bundle.features.fitted_transforms_, restored.features.fitted_transforms_)
            self.assertTrue(np.isfinite(together).all())
            return together

    def test_real_supervised_models_train_only_states_pickle_and_full_refit(self):
        X, valid, test = data()
        original = [x.copy(deep=True) for x in (X, valid, test)]
        recipe = {'family': 'extra_trees', 'params': {'n_estimators': 20, 'max_depth': 4}, 'features': controls()}
        recorded = []
        actual_fit = FittedTransforms.fit
        def spy(instance, frame):
            recorded.append(frame.copy(deep=True))
            return actual_fit(instance, frame)
        with patch.dict(os.environ, {'FRANKEN_LLM_TOOLKIT': '1'}, clear=False):
            with patch.object(FittedTransforms, 'fit', spy):
                baseline_state = None
                for task in ('regression', 'classification'):
                    y = np.tile([0, 1, 2], 20) if task == 'classification' else np.sin(X.x.to_numpy()) + .2 * X.z.to_numpy()
                    yv = np.tile([0, 1, 2], 6) if task == 'classification' else np.sin(valid.x.to_numpy())
                    first = train(X, y, valid, yv, test, copy.deepcopy(recipe), task)
                    self.assertGreater(first['best_iteration'], 0)
                    self.assertEqual(first['metadata']['threads'], 1)
                    transformer = first['model'].features.fitted_transforms_
                    self.assertEqual(transformer.training_rows_, 60)
                    self.assertEqual([len(r) for r in recorded][-1], 60)
                    pd.testing.assert_frame_equal(recorded[-1], X)
                    if baseline_state is None:
                        baseline_state = copy.deepcopy(transformer)
                    else:
                        # Different target type/values do not reach fitted feature state.
                        self.assert_fitted_state_equal(transformer, baseline_state)
                    xstate = next(s for s in transformer.numeric_states_ if s['spec']['column'] == 'x')
                    self.assertEqual((xstate['minimum'], xstate['maximum']), (-2., 2.))
                    self.assertEqual(transformer.group_states_[0]['key_count'], 3)
                    prediction = self.assert_serialized_shard_invariance(first['model'], test)
                    expected = (18, 3) if task == 'classification' else (18,)
                    self.assertEqual(prediction.shape, expected)
                    self.assertEqual(first['valid_pred'].shape, expected)
                    if task == 'classification':
                        np.testing.assert_allclose(prediction.sum(axis=1), 1., atol=1e-12)
                        self.assertTrue((prediction >= 0.).all())
                    full_X = pd.concat([X, valid], ignore_index=True)
                    refit_recipe = copy.deepcopy(recipe)
                    refit_recipe['params']['best_iteration'] = first['best_iteration']
                    refit = train(full_X, np.concatenate([y, yv]), None, None, test, refit_recipe, task)
                    self.assertIsNone(refit['valid_pred'])
                    self.assertEqual(refit['model'].features.fitted_transforms_.training_rows_, 78)
                    pd.testing.assert_frame_equal(recorded[-1], full_X)
                    self.assertEqual(refit['model'].features.fitted_transforms_.group_states_[0]['key_count'], 4)
                    self.assert_serialized_shard_invariance(refit['model'], test)
                # A separate run changes training targets and every holdout value.
                hostile_valid, hostile_test = valid.copy(), test.copy()
                hostile_valid['x'], hostile_test['x'] = 1.e8, -1.e8
                altered = train(X, np.arange(60, dtype=float) * 100., hostile_valid, np.full(18, -1.e7), hostile_test, recipe)
                self.assert_fitted_state_equal(altered['model'].features.fitted_transforms_, baseline_state)
        for actual, before in zip((X, valid, test), original):
            pd.testing.assert_frame_equal(actual, before)

    def test_real_ranker_train_only_group_exclusion_pickle_and_full_refit(self):
        X, valid, test = data()
        groups, vg = np.repeat(np.arange(10), 6), np.repeat(np.arange(10, 13), 6)
        X['query'], valid['query'], test['query'] = groups, vg, np.repeat(np.arange(20, 23), 6)
        y, yv = np.tile([0, 1, 2, 0, 1, 2], 10), np.tile([0, 1, 2, 0, 1, 2], 3)
        recipe = {'family': 'lightgbm_ranker', 'params': {'n_estimators': 8, 'num_leaves': 7, 'min_child_samples': 2},
                  'features': controls()}
        with patch.dict(os.environ, {'FRANKEN_LLM_TOOLKIT': '1'}, clear=False):
            result = train(X, y, valid, yv, test, recipe, 'ranking', groups_train=groups, groups_valid=vg,
                           task_metadata={'group_column': 'query', 'ndcg_at': 3})
            bundle = result['model']
            self.assertNotIn('query', bundle.features.input_columns_)
            self.assertNotIn('query', dict(bundle.features.fitted_transforms_.schema_))
            self.assertEqual(bundle.features.fitted_transforms_.training_rows_, 60)
            self.assertGreater(result['best_iteration'], 0)
            pred = self.assert_serialized_shard_invariance(bundle, test)
            self.assertEqual(pred.shape, (18,))
            np.testing.assert_allclose(pred, result['test_pred'])
            full = pd.concat([X, valid], ignore_index=True)
            refit_recipe = copy.deepcopy(recipe)
            refit_recipe['params']['best_iteration'] = result['best_iteration']
            refit = train(full, np.concatenate([y, yv]), None, None, test, refit_recipe, 'ranking',
                          groups_train=np.concatenate([groups, vg]), task_metadata={'group_column': 'query', 'ndcg_at': 3})
            self.assertIsNone(refit['valid_pred'])
            self.assertEqual(refit['model'].features.fitted_transforms_.training_rows_, 78)
            self.assert_serialized_shard_invariance(refit['model'], test)

    @unittest.skipUnless(sys.platform == 'linux' and _landlock_abi()[0] >= 3, 'Requires Linux Landlock ABI>=3')
    def test_real_clean_environment_worker_receives_trusted_toolkit_flag(self):
        X, valid, test = data()
        recipe = {'family': 'extra_trees', 'params': {'n_estimators': 20, 'max_depth': 3},
                  'features': {**controls(), 'pairwise': [['x', 'unknown_requested_source', 'ratio']]}}
        for enabled in (False, True):
            with self.subTest(enabled=enabled), tempfile.TemporaryDirectory() as directory:
                work = Path(directory)
                (work / 'input.pkl').write_bytes(pickle.dumps({'X_train': X, 'y_train': X.x.to_numpy(),
                    'X_valid': None, 'X_test': test}, protocol=pickle.HIGHEST_PROTOCOL))
                request = {'work_dir': str(work), 'package_root': str(ROOT / 'src'), 'threads': 1,
                    'task_type': 'regression', 'metric': 'rmse', 'n_classes': 0, 'candidate': recipe,
                    'seed': 1921, 'max_seconds': 3., 'save_model': True, 'toolkit_enabled': enabled}
                path = work / 'request.json'
                path.write_text(json.dumps(request))
                with patch.dict(os.environ, {'FRANKEN_LLM_TOOLKIT': str(int(not enabled))}):
                    execution = run_worker(path, work, ROOT / 'src', 8., 1, 1500)
                if enabled:
                    self.assertNotEqual(execution['returncode'], 0)
                    self.assertIn('Unknown requested feature column', execution['stderr_tail'])
                    self.assertFalse((work / 'model.pkl').exists())
                else:
                    self.assertEqual(execution['returncode'], 0, execution['stderr_tail'])
                    report = json.loads((work / 'result.json').read_text())
                    self.assertFalse(report['toolkit_enabled'])
                    self.assertEqual(report['actual_training_rows'], 60)
                    self.assertEqual(report['actual_validation_rows'], 0)
                    self.assertTrue(report['isolation']['filesystem_isolated'])
                    model = pickle.loads((work / 'model.pkl').read_bytes())
                    self.assertEqual(model.features.fitted_transforms_.training_rows_, 60)
                    with np.load(work / 'predictions.npz') as predictions:
                        np.testing.assert_allclose(predictions['test_pred'], predict_bundle(model, test))


if __name__ == '__main__':
    unittest.main()
