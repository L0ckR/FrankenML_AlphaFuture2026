"""Exact recipe inheritance and stage-aware column checks, with no model fits/API."""
import copy
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from frankenml_candidates import effective_diff, validate_feature_column_references
from frankenml_features import FeatureBuilder
from frankenml_fitted_transforms import FittedTransforms
from frankenml_llm import Planner, preflight_candidate_columns
from frankenml_models import fit_predict
from frankenml_supervised_features import TemporalHistoryEncoder
from frankenml_text import TextFrameBuilder


def frame():
    return pd.DataFrame({'measurement': np.arange(16, dtype=float) + 1,
                         'weighted_measurement': np.arange(16, dtype=float) ** 2 + 2,
                         'group_a': ['a', 'b'] * 8, 'group_b': ['c', 'c', 'd', 'd'] * 4})


def profile(X):
    return {'columns': list(X.columns), 'n_features': len(X.columns)}


def candidate(features):
    return {'family': 'extra_trees', 'params': {'n_estimators': 20}, 'features': features,
            'target_transform': 'none', 'class_weight_power': 0., 'parent_id': None}


class ColumnContractTests(unittest.TestCase):
    def test_exact_parent_override_changes_only_target_transform(self):
        recipe = candidate({'pairwise': [{'left': 'measurement', 'right': 'weighted_measurement', 'op': 'ratio'}],
                            'category_interactions': [['group_a', 'group_b']], 'missing_count': True})
        recipe['feature_code'] = 'def transform(X):\n    return X.copy()\n'
        parent = {'trial_id': 'measured_parent', 'status': 'ok', 'origin': 'builtin', 'score': 1., 'utility': -1., 'candidate': recipe}
        before = copy.deepcopy(parent)
        proposal = {'parent_id': parent['trial_id'], 'overrides': {'target_transform': 'log1p'}, 'hypothesis': 'Target transform only.'}
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {'FRANKEN_LLM_TOOLKIT': '1'}, clear=True):
            p = Planner({'task_type': 'regression', 'metric': 'rmse'}, Path(d), time.monotonic() + 60, enabled=False, loop='adaptive')
            with patch.object(p, '_chat', return_value={'candidates': [proposal]}):
                result = p.propose(profile(frame()), [parent], [parent], 30.)
            system = p._system('planner')
        self.assertEqual(parent, before)
        self.assertEqual(len(result), 1)
        child = result[0]
        for key in ('params', 'features', 'feature_code'):
            self.assertEqual(child[key], recipe[key])
        self.assertEqual(child['target_transform'], 'log1p')
        diff = effective_diff(child, recipe, task_type='regression', metric='rmse')
        self.assertEqual([r['path'] for r in diff['changes']], ['target_transform'])
        self.assertIn('Never combine child and standalone fields', system)
        self.assertIn('lists replace the entire old list', system)

    def test_misspelled_full_replacement_is_rejected_before_fit(self):
        bad = candidate({'pairwise': [{'left': 'measurement', 'right': 'weighted_meas', 'op': 'ratio'}]})
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {'FRANKEN_LLM_TOOLKIT': '1'}, clear=True):
            p = Planner({'task_type': 'regression', 'metric': 'rmse'}, Path(d), time.monotonic() + 60, enabled=False, loop='adaptive')
            with patch.object(p, '_chat', return_value={'candidates': [bad]}):
                self.assertEqual(p.propose(profile(frame()), [], [], 30.), [])
            self.assertEqual(p.candidate_rejections_by_reason['unknown_feature_column'], 1)
            self.assertIn('weighted_meas', p._recent_proposal_rejections[-1]['error'])

    def test_all_explicit_reference_kinds_reject_unknown_without_correction(self):
        configs = [
            {'selected_columns': ['misspelled']}, {'drop_columns': ['misspelled']},
            {'pairwise': [{'left': 'measurement', 'right': 'misspelled', 'op': 'ratio'}]},
            {'numeric_interactions': [['measurement', 'misspelled', 'product']]},
            {'category_interactions': [['group_a', 'misspelled']]},
            {'category_interactions': [{'columns': ['group_a', 'misspelled']}]},
            {'fitted_transforms': {'numeric': [{'column': 'misspelled', 'kind': 'quantile_uniform'}]}},
            {'fitted_transforms': {'groups': [{'by': ['misspelled'], 'columns': ['measurement']}]}}]
        with patch.dict(os.environ, {'FRANKEN_LLM_TOOLKIT': '1'}, clear=True):
            for config in configs:
                with self.subTest(config=config), self.assertRaisesRegex(ValueError, 'Unknown requested feature column'):
                    FeatureBuilder(config, family='extra_trees').fit(frame())

    def test_model_pipeline_rejects_unknown_for_primary_and_full_refit_before_estimator(self):
        X = frame()
        for full in (False, True):
            with self.subTest(full=full), patch.dict(os.environ, {'FRANKEN_LLM_TOOLKIT': '1'}, clear=True):
                with patch('sklearn.ensemble.ExtraTreesRegressor') as model:
                    with self.assertRaisesRegex(ValueError, 'weighted_meas'):
                        fit_predict(X, np.arange(len(X), dtype=float), None if full else X.copy(), X.copy(),
                            task_type='regression', metric='rmse', n_classes=0,
                            candidate=candidate({'pairwise': [['measurement', 'weighted_meas', 'ratio']]}),
                            seed=1, threads=1, max_seconds=10, y_valid=None if full else np.arange(len(X), dtype=float))
                    model.assert_not_called()

    def test_generated_columns_are_deferred_then_validated_on_actual_frame(self):
        X = frame()
        recipe = candidate({'selected_columns': ['generated_ratio', 'measurement'],
                            'pairwise': [['generated_ratio', 'measurement', 'ratio']]})
        recipe['feature_code'] = 'def transform(X):\n    X = X.copy()\n    X["generated_ratio"] = X["measurement"] / X["weighted_measurement"]\n    return X\n'
        self.assertEqual(preflight_candidate_columns(recipe, profile(X))['status'], 'deferred')
        transformed = X.assign(generated_ratio=X.measurement / X.weighted_measurement)
        with patch.dict(os.environ, {'FRANKEN_LLM_TOOLKIT': '1'}, clear=True):
            built = FeatureBuilder(recipe['features'], family='extra_trees').fit(transformed)
            self.assertEqual(built.pairwise_specs_, [('generated_ratio', 'measurement', 'ratio')])
            with self.assertRaisesRegex(ValueError, 'generated_ratio'):
                FeatureBuilder(recipe['features'], family='extra_trees').fit(X)

    def test_temporal_outputs_are_checked_after_temporal_materialization(self):
        X = frame().assign(time=np.arange(16))
        config = {'time_column': 'time', 'keys': [['group_a', 'group_b']]}
        temporal = TemporalHistoryEncoder(config).fit_transform(X, np.arange(16, dtype=float))
        output = next(c for c in temporal if c not in X.columns)
        recipe = candidate({'temporal_history': config, 'selected_columns': [output, 'measurement'],
                            'pairwise': [[output, 'measurement', 'sum']]})
        self.assertEqual(preflight_candidate_columns(recipe, profile(X))['status'], 'deferred')
        with patch.dict(os.environ, {'FRANKEN_LLM_TOOLKIT': '1'}, clear=True):
            with patch('sklearn.ensemble.ExtraTreesRegressor', side_effect=RuntimeError('STOP_BEFORE_MODEL_FIT')) as model:
                with self.assertRaisesRegex(RuntimeError, 'STOP_BEFORE_MODEL_FIT'):
                    fit_predict(X, np.arange(16, dtype=float), X.copy(), X.copy(), task_type='regression', metric='rmse',
                        n_classes=0, candidate=recipe, seed=1, threads=1, max_seconds=10, y_valid=np.arange(16, dtype=float))
                model.assert_called_once()

    def test_fitted_outputs_allowed_in_interactions_but_not_prefit_selection(self):
        X = frame()
        fitted = {'numeric': [{'kind': 'quantile_uniform', 'column': 'measurement'}]}
        transformer = FittedTransforms(fitted).fit(X)
        output = transformer.output_columns_[0]
        recipe = candidate({'fitted_transforms': fitted, 'pairwise': [[output, 'weighted_measurement', 'ratio']]})
        self.assertEqual(preflight_candidate_columns(recipe, profile(X))['interactions'], 'deferred_until_fitted_outputs_exist')
        with patch.dict(os.environ, {'FRANKEN_LLM_TOOLKIT': '1'}, clear=True):
            builder = FeatureBuilder(recipe['features'], family='extra_trees').fit(X)
            self.assertEqual(builder.pairwise_specs_, [(output, 'weighted_measurement', 'ratio')])
            with self.assertRaisesRegex(ValueError, 'Unknown requested'):
                FeatureBuilder({**recipe['features'], 'selected_columns': [output]}, family='extra_trees').fit(X)

    def test_text_selectors_and_declared_columns_are_checked(self):
        X = pd.DataFrame({'text': ['one sentence', 'other sentence'], 'n': [1, 2]})
        with patch.dict(os.environ, {'FRANKEN_LLM_TOOLKIT': '1'}, clear=True):
            for config in ({'selected_columns': ['wrong']}, {'drop_columns': ['wrong']}, {'text_columns': ['wrong']}):
                with self.subTest(config=config), self.assertRaisesRegex(ValueError, 'Unknown requested'):
                    TextFrameBuilder(config).fit(X)

    def test_valid_constants_automatic_pairs_and_legacy_flag_are_preserved(self):
        X = frame().assign(constant=1.)
        with patch.dict(os.environ, {'FRANKEN_LLM_TOOLKIT': '1'}, clear=True):
            FeatureBuilder({'pairwise': [['constant', 'measurement', 'ratio']]}, family='extra_trees').fit(X)
            FeatureBuilder({'pairwise': {'top_n': 3, 'ops': ['product']}, 'category_interactions': True}, family='extra_trees').fit(X)
            FeatureBuilder({}, family='extra_trees').fit(X)
        with patch.dict(os.environ, {'FRANKEN_LLM_TOOLKIT': '0'}, clear=True):
            builder = FeatureBuilder({'drop_columns': ['wrong'], 'pairwise': [['measurement', 'wrong', 'ratio']]}, family='extra_trees').fit(X)
            self.assertEqual(builder.pairwise_specs_, [])
            TextFrameBuilder({'drop_columns': ['wrong']}).fit(X)

    def test_incomplete_profile_defers_and_explicitly_excluded_sources_reject(self):
        recipe = candidate({'pairwise': [['measurement', 'weighted_measurement', 'ratio']], 'selected_columns': ['measurement']})
        self.assertEqual(preflight_candidate_columns(recipe, {'columns': ['measurement']})['status'], 'deferred')
        with self.assertRaisesRegex(ValueError, 'weighted_measurement'):
            preflight_candidate_columns(recipe, profile(frame()))
        with self.assertRaisesRegex(ValueError, 'must be a list'):
            validate_feature_column_references({'selected_columns': 'measurement'}, frame().columns, scopes=('selectors',))


if __name__ == '__main__':
    unittest.main()
