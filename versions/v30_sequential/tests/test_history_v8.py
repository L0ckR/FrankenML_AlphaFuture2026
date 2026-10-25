"""Leakage and inference contract checks for temporal residual candidates."""
from __future__ import annotations
import copy
import pickle
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from frankenml_hypotheses import temporal_history_hypotheses
from frankenml_models import fit_predict, predict_bundle
from frankenml_search import initial_portfolio, ExperimentGraph, sanitize
from frankenml_supervised_features import TemporalHistoryEncoder


class TemporalResidualTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(81)
        entity = np.tile(np.arange(80), 4)
        period = np.repeat(np.arange(1, 5), 80)
        self.X = pd.DataFrame({'period': period, 'anchor': entity + .25,
                               'kind': np.where(entity % 2, 'odd', 'even'),
                               'vintage': 1800 + entity % 45,
                               'varying': rng.normal(size=len(entity))})
        self.y = 40 + 2.5 * entity + 3 * period + 6 * self.X.varying.to_numpy()
        self.config = {'time_column': 'period', 'keys': [['anchor', 'kind']],
                       'smoothing': 2., 'residual_baseline': 'last_mean'}

    def test_same_period_and_future_labels_cannot_change_earlier_offsets(self):
        X = self.X.copy()
        original = TemporalHistoryEncoder(self.config)
        before = original.fit_transform(X, self.y)
        changed_y = self.y.copy()
        changed_y[X.period >= 3] += 100000
        changed = TemporalHistoryEncoder(self.config)
        after = changed.fit_transform(X, changed_y)
        mask = X.period <= 3
        np.testing.assert_allclose(original.prediction_baseline(before)[mask],
                                   changed.prediction_baseline(after)[mask])
        self.assertTrue(np.all(original.prediction_baseline(before)[X.period == 1] == 0))
        self.assertTrue(np.all(original.prediction_baseline(before)[X.period == 4] > 0))

    def test_prediction_uses_collision_safe_history_names(self):
        X = self.X.copy()
        X['__history_0_last_mean'] = -10000.
        encoder = TemporalHistoryEncoder(self.config)
        encoded = encoder.fit_transform(X, self.y)
        actual = encoder.prediction_baseline(encoded)
        self.assertEqual(encoder.groups_[0].feature_names['last_mean'], '__history_0_last_mean_')
        self.assertTrue(np.all(actual[X.period == 4] > 0))

    def test_full_fit_and_pickle_restore_baseline_exactly_once(self):
        train = self.X.loc[self.X.period <= 3].reset_index(drop=True)
        future = self.X.loc[self.X.period == 4].reset_index(drop=True)
        y = self.y[self.X.period <= 3]
        for family, params in [('lightgbm', {'n_estimators': 32, 'num_leaves': 7, 'min_child_samples': 5}),
                               ('catboost', {'iterations': 32, 'depth': 4})]:
            with self.subTest(family=family):
                candidate = {'family': family, 'params': params,
                             'features': {'temporal_history': copy.deepcopy(self.config)}}
                kwargs = dict(task_type='regression', metric='rmse', n_classes=0,
                              seed=81, threads=2, max_seconds=20)
                result = fit_predict(train, y, None, future, candidate=candidate, **kwargs)
                bundle = result['model']
                encoded = bundle.supervised_features.transform(future)
                transformed = bundle.features.transform(encoded)
                offset = bundle.supervised_features.prediction_baseline(encoded)
                expected = bundle.estimator.predict(transformed) + offset
                np.testing.assert_allclose(result['test_pred'], expected)
                np.testing.assert_allclose(predict_bundle(bundle, future), expected)
                restored = pickle.loads(pickle.dumps(bundle))
                np.testing.assert_allclose(predict_bundle(restored, future), expected)
                self.assertEqual(result['metadata']['target_baseline'], 'last_mean')
                self.assertTrue(result['metadata']['temporal_history']['strictly_earlier_periods_only'])
                self.assertEqual(len(predict_bundle(restored, future.iloc[:0])), 0)

    def test_validation_predictions_and_metric_stay_on_raw_target_scale(self):
        train = self.X.loc[self.X.period <= 2].reset_index(drop=True)
        valid = self.X.loc[self.X.period == 3].reset_index(drop=True)
        test = self.X.loc[self.X.period == 4].reset_index(drop=True)
        y = self.y[self.X.period <= 2]
        yv = self.y[self.X.period == 3]
        candidate = {'family': 'lightgbm', 'params': {'n_estimators': 50, 'num_leaves': 7, 'min_child_samples': 4},
                     'features': {'temporal_history': copy.deepcopy(self.config)}}
        kwargs = dict(task_type='regression', metric='rmse', n_classes=0, seed=81, threads=2, max_seconds=20)
        result = fit_predict(train, y, valid, test, y_valid=yv, candidate=candidate, **kwargs)
        enc = TemporalHistoryEncoder(self.config)
        a = enc.fit_transform(train, y); b = enc.transform(valid); c = enc.transform(test)
        raw_candidate = copy.deepcopy(candidate); raw_candidate['features'] = {}
        manual = fit_predict(a, y - enc.prediction_baseline(a), b, c,
                             y_valid=yv - enc.prediction_baseline(b), candidate=raw_candidate, **kwargs)
        np.testing.assert_allclose(result['valid_pred'], manual['valid_pred'] + enc.prediction_baseline(b))
        np.testing.assert_allclose(result['test_pred'], manual['test_pred'] + enc.prediction_baseline(c))
        self.assertEqual(result['best_iteration'], manual['best_iteration'])

    def test_unsupported_offset_combinations_fail(self):
        for metric, transform in [('r2', 'none'), ('rmse', 'log1p')]:
            candidate = {'family': 'lightgbm', 'features': {'temporal_history': self.config},
                         'target_transform': transform}
            with self.subTest(metric=metric, transform=transform), self.assertRaises(ValueError):
                fit_predict(self.X, self.y, None, self.X, candidate=candidate,
                            task_type='regression', metric=metric, n_classes=0, seed=1, threads=1, max_seconds=10)

    def test_refinement_requires_no_target_or_dataset_specific_names(self):
        task = SimpleNamespace(task_type='regression', metric='rmse', X=self.X.drop(columns='varying'))
        info = {'kind': 'temporal_last_period', 'details': {'column': 'period'}}
        recipes, evidence = temporal_history_hypotheses(task, info, initial_portfolio('regression', 'rmse'))
        self.assertTrue(evidence['eligible'])
        self.assertTrue(evidence['refinements'])
        self.assertTrue(any(row['added_column'] == 'vintage' for row in evidence['refinements']))
        residuals = [c for c in recipes if c['changed_component'] == 'historical_residual']
        self.assertEqual(len(residuals), 2)
        self.assertTrue(all(c['target_transform'] == 'none' for c in residuals))
        self.assertTrue(all(len(k) <= 5 for c in recipes for k in c['features']['temporal_history']['keys']))

class ResidualMutationTests(unittest.TestCase):
    def test_residual_mutations_separate_frequency_and_interactions(self):
        for aliases in [{}, {'frequency': True, 'category_interactions': True},
                        {'frequency_encoding': True, 'category_interactions': True},
                        {'frequency_encoding': False, 'frequency': True, 'category_interactions': True}]:
            with self.subTest(aliases=aliases):
                candidate = sanitize({'family': 'catboost', 'features': {
                    'temporal_history': {'time_column': 'period', 'keys': [['entity', 'kind']],
                                         'residual_baseline': 'last_mean'}, **aliases}})
                before = copy.deepcopy(candidate)
                parent = {'trial_id': 'parent', 'candidate': candidate, 'utility': -1.}
                graph = ExperimentGraph('regression', 'rmse', 'graph', 1)
                other = {'trial_id': 'other', 'candidate': copy.deepcopy(candidate), 'utility': -2.}
                other['candidate']['features'].update(frequency_encoding=True, category_interactions=True)
                variants = graph._mutations(parent, [parent, other])
                residuals = [c for c in variants if c['features'].get('temporal_history', {}).get('residual_baseline')]
                self.assertTrue(residuals)
                for row in residuals:
                    f = row['features']
                    frequency = f.get('frequency_encoding', f.get('frequency', False))
                    self.assertFalse(f.get('category_interactions') and frequency)
                self.assertTrue(any(c['features'].get('frequency') for c in residuals))
                self.assertTrue(any(c['features'].get('category_interactions') for c in residuals))
                self.assertEqual(candidate, before)
                # Explicit proposals retain their exact experiment settings.
                explicit = sanitize(other['candidate'])
                self.assertTrue(explicit['features']['frequency_encoding'])
                self.assertTrue(explicit['features']['category_interactions'])

    def test_nonresidual_feature_recipe_stays_combined(self):
        candidate = sanitize({'family': 'catboost'})
        parent = {'trial_id': 'parent', 'candidate': candidate, 'utility': -1.}
        graph = ExperimentGraph('regression', 'rmse', 'portfolio', 1)
        variants = graph._mutations(parent, [parent])
        self.assertTrue(any(c['features'].get('frequency') and c['features'].get('category_interactions')
                            for c in variants))


if __name__ == '__main__': unittest.main()
