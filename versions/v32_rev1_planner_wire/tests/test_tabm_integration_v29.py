"""Model recipes, ensemble ancestry and atomic fixed-epoch publication."""
from pathlib import Path
import sys
import tempfile
import unittest
import importlib.util

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'tests')]
from frankenml_search import sanitize, initial_portfolio
from frankenml_candidates import semantic_fingerprint, normalize_ensemble_spec
import test_refit_quality_guard_v18 as fixture


def recipe(params=None):
    return {'family': 'tabm', 'params': params or {}, 'features': {},
            'target_transform': 'none', 'class_weight_power': 0.}


class TabMIntegrationTests(unittest.TestCase):
    def test_optional_recipe_keeps_neural_learning_rate_and_effective_identity(self):
        self.assertEqual(sanitize(recipe({'learning_rate': .002}))['params']['learning_rate'], .002)
        self.assertEqual(semantic_fingerprint(recipe(), task_type='regression'),
                         semantic_fingerprint(recipe({'learning_rate': .002, 'max_epochs': 1000}), task_type='regression'))
        self.assertEqual(semantic_fingerprint(recipe({'best_iteration': 7}), task_type='regression'),
                         semantic_fingerprint(recipe({'max_epochs': 7}), task_type='regression'))
        for task in ('classification', 'regression'):
            self.assertNotIn('tabm', [r['family'] for r in initial_portfolio(task, 'macro_f1' if task == 'classification' else 'rmse')])

    def test_tabm_is_a_supported_atomic_ensemble_member(self):
        spec = {'method': 'blend', 'weight_mode': 'fixed', 'weights': [.5, .5],
                'members': [{'trial_id': 'neural', 'recipe': recipe()},
                            {'trial_id': 'tree', 'recipe': {**recipe(), 'family': 'catboost'}}]}
        out = normalize_ensemble_spec(spec, task_type='regression')
        self.assertEqual({m['recipe']['family'] for m in out['members']}, {'tabm', 'catboost'})

    def test_only_complete_fixed_epochs_can_replace_selected_checkpoint(self):
        for completed, labels_used in ((19, False), (20, True), (20, False)):
            with self.subTest(completed=completed, labels_used=labels_used), tempfile.TemporaryDirectory() as d:
                e = fixture.RefitQualityGuardTests().engine(d, [np.arange(20.)], [1.],
                    task_type='regression', families=['tabm'])
                e._supervised_guard_enabled = True
                def worker(candidate, trial_id, allowance, full):
                    self.assertTrue(full)
                    self.assertEqual(candidate['params']['max_epochs'], 20)
                    return {'trial_id': trial_id, 'status': 'ok', 'best_iteration': completed,
                        'actual_training_rows': 100, 'actual_training_target_rows': 100, 'actual_validation_rows': 0,
                        'metadata': {'tabm': {'full_refit': True, 'validation_labels_used': labels_used,
                            'epochs_completed': completed, 'fixed_epochs_requested': 20,
                            'stop_reason': 'fixed_epochs_completed'}}}, None, np.arange(20.)
                e.run_trial = worker
                e.finalize()
                valid = completed == 20 and not labels_used
                self.assertEqual(e.refit_records[0]['refit_completion']['complete'], valid)
                self.assertEqual(bool(e.writes), valid)
                if not valid:
                    for name, digest in e.initial_hashes.items():
                        self.assertEqual(fixture.sha(e.directory / name), digest)

    @unittest.skipUnless(importlib.util.find_spec('torch') is not None, 'Optional torch unavailable')
    def test_real_tabm_stack_and_blend_complete_without_outer_labels(self):
        import pandas as pd
        from frankenml_models import fit_predict, predict_bundle
        from frankenml_stacking import pack_ensemble_views
        rng = np.random.default_rng(293)
        X = pd.DataFrame({'x': rng.normal(size=80), 'cat': ['a', 'b'] * 40})
        for task, method in [('regression', 'stack'), ('classification', 'blend')]:
            with self.subTest(task=task, method=method):
                y = 2 * X.x.to_numpy() if task == 'regression' else np.tile([0, 2], 40)
                params = {'alpha': 1.} if task == 'regression' else {'C': 1., 'solver': 'lbfgs', 'max_iter': 300}
                spec = {'method': method, 'members': [
                    {'trial_id': 'neural', 'recipe': recipe({'max_epochs': 2, 'k': 2, 'd_block': 8,
                        'n_blocks': 1, 'batch_size': 16, 'numeric_transform': 'standard'})},
                    {'trial_id': 'linear', 'recipe': {**recipe(params), 'family': 'linear'}}]}
                if method == 'stack':
                    spec.update(folds=2, meta={'kind': 'ridge', 'alpha': 1.})
                else:
                    spec['weights'] = [.5, .5]
                candidate = {'family': 'llm_ensemble', 'params': {}, 'features': {},
                             'ensemble': normalize_ensemble_spec(spec, task_type=task)}
                def pack(frame):
                    return pack_ensemble_views(frame, [frame.copy(), frame.copy()])
                valid = pack(X.iloc[48:64])
                result = fit_predict(pack(X.iloc[:48]), y[:48], valid, pack(X.iloc[64:]),
                    task_type=task, metric='rmse' if task == 'regression' else 'macro_f1', n_classes=3,
                    candidate=candidate, seed=293, threads=1, max_seconds=30,
                    y_valid=np.full(16, np.nan))  # Deliberately unusable outer targets.
                self.assertTrue(np.isfinite(result['test_pred']).all())
                np.testing.assert_allclose(predict_bundle(result['model'], valid), result['valid_pred'])
                self.assertEqual(result['metadata']['actual_base_fits'], 6 if method == 'stack' else 2)


if __name__ == '__main__':
    unittest.main()
