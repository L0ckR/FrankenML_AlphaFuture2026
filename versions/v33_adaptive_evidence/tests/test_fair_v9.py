"""Contracts for the optional, training-scaled Fair residual objective."""
from __future__ import annotations
import copy
import pickle
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from frankenml_hypotheses import temporal_history_hypotheses
from frankenml_journal import fingerprint
from frankenml_models import _clean_parameters, fit_predict, predict_bundle
from frankenml_search import ExperimentGraph, initial_portfolio, sanitize
from frankenml_supervised_features import TemporalHistoryEncoder


class FairResidualTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(512)
        entity = np.tile(np.arange(90), 5)
        period = np.repeat(np.arange(1, 6), 90)
        self.X = pd.DataFrame({'period': period, 'anchor': entity + .125,
                               'kind': np.where(entity % 2, 'a', 'b'),
                               'vintage': 1800 + entity % 45,
                               'signal': rng.normal(size=len(entity))})
        self.y = 50 + 1.8 * entity + 2 * period + 7 * self.X.signal.to_numpy() + rng.normal(size=len(entity))
        self.y[np.arange(0, len(entity), 37)] += 150
        self.history = {'time_column': 'period', 'keys': [['anchor', 'kind']],
                        'smoothing': 2., 'residual_baseline': 'last_mean'}
        self.candidate = sanitize({'family': 'lightgbm', 'params': {
            'n_estimators': 350, 'learning_rate': .08, 'num_leaves': 7,
            'min_child_samples': 5, 'early_stopping_rounds': 12, 'residual_loss': 'fair'},
            'features': {'temporal_history': self.history}})
        self.kwargs = dict(task_type='regression', metric='rmse', n_classes=0,
                           seed=512, threads=2, max_seconds=20)

    def parts(self):
        train = self.X.period.to_numpy() <= 3
        valid = self.X.period.to_numpy() == 4
        test = self.X.period.to_numpy() == 5
        return (self.X[train].reset_index(drop=True), self.y[train],
                self.X[valid].reset_index(drop=True), self.y[valid],
                self.X[test].reset_index(drop=True))

    def expected_scale(self, X, y):
        encoder = TemporalHistoryEncoder(self.history)
        encoded = encoder.fit_transform(X, y)
        residual = y - encoder.prediction_baseline(encoded)
        return max(float(np.median(np.abs(residual - np.median(residual)))), 1.)

    def test_fair_scale_uses_training_residuals_only_and_defaults_stay_squared(self):
        X, y, V, yv, T = self.parts()
        expected = self.expected_scale(X, y)
        first = fit_predict(X, y, V, T, y_valid=yv, candidate=self.candidate, **self.kwargs)
        changed = fit_predict(X, y, V, T, y_valid=yv * 1000, candidate=self.candidate, **self.kwargs)
        for result in [first, changed]:
            self.assertAlmostEqual(result['metadata']['fair_c'], expected)
            self.assertAlmostEqual(result['model'].estimator.get_params()['fair_c'], expected)
            self.assertEqual(result['metadata']['fair_c_source'], 'training_residual_mad')
            self.assertEqual(result['model'].estimator.get_params()['objective'], 'fair')
        squared = copy.deepcopy(self.candidate)
        squared['params'].pop('residual_loss')
        regular = fit_predict(X, y, V, T, y_valid=yv, candidate=squared, **self.kwargs)
        self.assertEqual(regular['model'].estimator.get_params()['objective'], 'regression')
        self.assertIsNone(regular['metadata']['fair_c'])
        self.assertNotEqual(fingerprint(squared), fingerprint(self.candidate))

    def test_early_stopping_selects_raw_rmse_not_fair_loss(self):
        X, y, V, yv, T = self.parts()
        result = fit_predict(X, y, V, T, y_valid=yv, candidate=self.candidate, **self.kwargs)
        estimator = result['model'].estimator
        history = estimator.evals_result_['valid_0']
        self.assertEqual(set(history), {'unweighted_rmse'})
        self.assertEqual(result['best_iteration'], int(np.argmin(history['unweighted_rmse'])) + 1)
        self.assertLess(result['best_iteration'], self.candidate['params']['n_estimators'])
        raw_rmse = float(np.sqrt(np.mean((result['valid_pred'] - yv) ** 2)))
        self.assertAlmostEqual(estimator.best_score_['valid_0']['unweighted_rmse'], raw_rmse, places=5)
        self.assertEqual(result['metadata']['early_stopping_metric'], 'unweighted_rmse')

    def test_full_refit_recomputes_scale_and_survives_pickle(self):
        X, y, V, yv, T = self.parts()
        trial = fit_predict(X, y, V, T, y_valid=yv, candidate=self.candidate, **self.kwargs)
        full_X = pd.concat([X, V], ignore_index=True)
        full_y = np.r_[y, yv]
        candidate = copy.deepcopy(self.candidate)
        candidate['params']['best_iteration'] = trial['best_iteration']
        full = fit_predict(full_X, full_y, None, T, candidate=candidate, **self.kwargs)
        self.assertAlmostEqual(full['metadata']['fair_c'], self.expected_scale(full_X, full_y))
        self.assertEqual(full['best_iteration'], trial['best_iteration'])
        restored = pickle.loads(pickle.dumps(full['model']))
        np.testing.assert_allclose(predict_bundle(restored, T), full['test_pred'])
        encoded = restored.supervised_features.transform(T)
        expected = restored.estimator.predict(restored.features.transform(encoded))
        expected += restored.supervised_features.prediction_baseline(encoded)
        np.testing.assert_allclose(full['test_pred'], expected)

    def test_worker_rejects_unvalidated_fair_combinations(self):
        X, y, V, yv, T = self.parts()
        for change in ['no_history', 'log_target', 'mae']:
            c = copy.deepcopy(self.candidate); kwargs = self.kwargs.copy()
            if change == 'no_history': c['features'] = {}
            elif change == 'log_target': c['target_transform'] = 'log1p'
            else: kwargs['metric'] = 'mae'
            with self.subTest(change=change), self.assertRaises(ValueError):
                fit_predict(X, y, V, T, y_valid=yv, candidate=c, **kwargs)
        with self.assertRaises(ValueError):
            sanitize({'family': 'lightgbm', 'params': {'residual_loss': 'unknown'}})
        with self.assertRaises(ValueError):
            _clean_parameters('lightgbm', {'residual_loss': 'unknown'})

    def test_additional_generic_candidate_and_search_refit_contract(self):
        task = SimpleNamespace(task_type='regression', metric='rmse', X=self.X.drop(columns='signal'))
        split = {'kind': 'temporal_last_period', 'details': {'column': 'period'}}
        recipes, _ = temporal_history_hypotheses(task, split, initial_portfolio('regression', 'rmse'))
        fair = [c for c in recipes if c['params'].get('residual_loss') == 'fair']
        self.assertEqual(len(fair), 1)
        cleaned = sanitize(fair[0])
        params, ignored = _clean_parameters('lightgbm', cleaned['params'])
        self.assertEqual(params['residual_loss'], 'fair')
        self.assertFalse(ignored)
        ordinary = [c for c in recipes if c['family'] == 'lightgbm' and c['changed_component'] == 'historical_residual']
        self.assertEqual(len(ordinary), 1)
        self.assertNotIn('residual_loss', ordinary[0]['params'])
        parent = {'trial_id': 'parent', 'candidate': cleaned, 'utility': -1.}
        other = {'trial_id': 'other', 'candidate': sanitize({'family': 'lightgbm'}), 'utility': -2.}
        for allow in [False, True]:
            graph = ExperimentGraph('regression', 'rmse', 'graph', 3, allow_compound_history_features=allow)
            variants = graph._mutations(parent, [parent, other])
            for row in variants:
                history = row['features'].get('temporal_history', {})
                if row['params'].get('residual_loss') == 'fair':
                    self.assertTrue(history.get('residual_baseline'))
                    self.assertEqual(row['target_transform'], 'none')
            changed = [c for c in variants if c['changed_component'] == 'target']
            self.assertTrue(changed)
            self.assertNotIn('residual_loss', changed[0]['params'])
            self.assertEqual(parent['candidate']['params']['residual_loss'], 'fair')
        # Explicit proposals keep their settings; the worker rejects them.
        explicit = copy.deepcopy(cleaned); explicit['target_transform'] = 'log1p'
        self.assertEqual(sanitize(explicit)['params']['residual_loss'], 'fair')


if __name__ == '__main__': unittest.main()
