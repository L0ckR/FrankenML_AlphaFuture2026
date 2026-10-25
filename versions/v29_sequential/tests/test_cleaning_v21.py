"""Training-only row cleaning: tiny synthetic arrays, no validation/test input."""
import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import frankenml_cleaning as module
from frankenml_cleaning import clean_training_rows, normalize_cleaning_config


def frame(n=100, outliers=3):
    values = np.zeros(n)
    values[:outliers] = 100.
    result = pd.DataFrame({'signal': values}, index=np.arange(n)[::-1] + 700)
    result.attrs['source'] = {'training': True}
    return result


def clean(X, config=None, *, task_type='regression', y=None, **kwargs):
    if y is None:
        y = np.arange(len(X), dtype=float)
    return clean_training_rows(X, y, config, task_type=task_type, **kwargs)


class CleaningTests(unittest.TestCase):
    def test_disabled_is_exact_positions_ones_and_no_detector(self):
        X = frame()
        for config in (None, {}, {'method': 'none'}):
            with self.subTest(config=config), patch.object(module, 'IsolationForest') as detector:
                kept, weights, metadata = clean(X, config)
            np.testing.assert_array_equal(kept, np.arange(len(X)))
            np.testing.assert_array_equal(weights, np.ones(len(X)))
            self.assertEqual(metadata['status'], 'disabled')
            self.assertEqual(metadata['actual_detector_fits'], 0)
            detector.assert_not_called()

    def test_config_is_canonical_strict_and_json_native(self):
        minimal = normalize_cleaning_config({'method': 'iqr', 'columns': ['z', 'a']})
        explicit = normalize_cleaning_config({'method': 'iqr', 'action': 'downweight', 'columns': ['a', 'z'],
            'max_fraction': np.float64(.05), 'min_rows': np.int64(20), 'min_per_class': 2,
            'threshold': 3, 'downweight_factor': .25})
        self.assertEqual(minimal, explicit)
        json.dumps(minimal, allow_nan=False)
        self.assertEqual(normalize_cleaning_config(minimal), minimal)
        self.assertEqual(normalize_cleaning_config({'method': 'isolation_forest'})['max_fit_rows'], 10000)

    def test_disabled_does_not_add_active_only_schema_or_target_restrictions(self):
        X = pd.DataFrame({('long name ' * 70): [True, False] * 50})
        with patch.object(module, '_category', side_effect=AssertionError('Disabled must not encode labels')):
            kept, weights, metadata = clean(X, task_type='classification', y=np.ones(100, dtype=bool))
        np.testing.assert_array_equal(kept, np.arange(100))
        np.testing.assert_array_equal(weights, np.ones(100))
        self.assertFalse(metadata['target_used_only_for_class_retention_guard'])
        with self.assertRaises(ValueError):
            clean(X, {'method': 'iqr'}, task_type='classification', y=np.ones(100, dtype=bool))

    def test_invalid_parameters_never_silently_clipped_or_ignored(self):
        configs = [True, [], {'method': []}, {'method': 'unknown'}, {'threshold': 3},
            {'method': 'none', 'action': 'drop'}, {'method': 'iqr', 'action': []},
            {'method': 'mad', 'threshold': True}, {'method': 'mad', 'threshold': float('inf')},
            {'method': 'iqr', 'max_fraction': .100001}, {'method': 'iqr', 'max_fraction': 0},
            {'method': 'iqr', 'min_rows': 2.5}, {'method': 'iqr', 'min_per_class': False},
            {'method': 'iqr', 'columns': ['signal', 'signal']}, {'method': 'iqr', 'columns': []},
            {'method': 'iqr', 'n_estimators': 64}, {'method': 'isolation_forest', 'threshold': 3},
            {'method': 'isolation_forest', 'score_threshold': float('nan')},
            {'method': 'isolation_forest', 'n_estimators': True},
            {'method': 'iqr', 'action': 'drop', 'downweight_factor': .2},
            {'method': 'iqr', 'downweight_factor': 0}, {'method': 'iqr', 'unknown': 1}]
        for config in configs:
            with self.subTest(config=repr(config)), self.assertRaises(ValueError):
                normalize_cleaning_config(config)

    def test_robust_drop_returns_positions_not_dataframe_labels_and_preserves_inputs(self):
        for method in ('iqr', 'mad'):
            with self.subTest(method=method):
                X = frame()
                y = np.arange(len(X))
                before_X, before_y = copy.deepcopy(X), y.copy()
                kept, weights, metadata = clean(X, {'method': method, 'action': 'drop'}, y=y)
                np.testing.assert_array_equal(kept, np.arange(3, len(X)))
                np.testing.assert_array_equal(y[kept], np.arange(3, len(X)))
                np.testing.assert_array_equal(weights, np.ones(len(kept)))
                pd.testing.assert_frame_equal(X, before_X)
                self.assertEqual(X.attrs, before_X.attrs)
                np.testing.assert_array_equal(y, before_y)
                self.assertEqual(metadata['removed_rows'], 3)
                self.assertFalse(metadata['detector_uses_target'])

    def test_cap_and_ties_are_exact_with_no_target_dependent_replacement(self):
        X = frame(outliers=16)
        kept, weights, metadata = clean(X, {'method': 'iqr', 'action': 'drop', 'max_fraction': .10})
        np.testing.assert_array_equal(kept, np.arange(10, 100))
        self.assertEqual(metadata['flagged_rows'], 16)
        self.assertEqual(metadata['maximum_affected_rows'], 10)
        self.assertTrue(metadata['cap_applied'])
        self.assertEqual(metadata['removed_rows'], 10)

    def test_downweight_keeps_all_alignment_and_strictly_positive_weights(self):
        X = frame()
        kept, weights, metadata = clean(X, {'method': 'mad', 'downweight_factor': .125})
        np.testing.assert_array_equal(kept, np.arange(100))
        np.testing.assert_array_equal(weights[:3], [.125] * 3)
        np.testing.assert_array_equal(weights[3:], np.ones(97))
        self.assertTrue((weights > 0).all())
        self.assertEqual(metadata['removed_rows'], 0)
        self.assertEqual(metadata['affected_rows'], 3)

    def test_targets_cannot_change_regression_detector_or_tie_ranking(self):
        X = frame(outliers=14)
        results = [clean(X, {'method': 'iqr', 'action': 'drop'}, y=y)
                   for y in (np.zeros(100), np.arange(100) * 1e30)]
        np.testing.assert_array_equal(results[0][0], results[1][0])
        np.testing.assert_array_equal(results[0][1], results[1][1])
        self.assertEqual(results[0][2]['score_quantiles'], results[1][2]['score_quantiles'])
        self.assertEqual(results[0][2]['proposed_positions_sha256'], results[1][2]['proposed_positions_sha256'])

    def test_class_guard_vetoes_whole_drop_and_downweight_change(self):
        X = frame()
        y = np.array(['rare'] * 3 + ['common'] * 97)
        for action in ('drop', 'downweight'):
            with self.subTest(action=action):
                kept, weights, metadata = clean(X, {'method': 'iqr', 'action': action}, task_type='classification', y=y)
                np.testing.assert_array_equal(kept, np.arange(100))
                np.testing.assert_array_equal(weights, np.ones(100))
                self.assertEqual(metadata['reason'], 'class_retention_guard')
                self.assertEqual(metadata['class_guard']['minimum_untouched_class_rows'], 0)
                self.assertEqual(metadata['proposed_affected_rows'], 3)
                self.assertEqual(metadata['affected_rows'], 0)

    def test_class_guard_keeps_declared_minimum_not_just_one_example(self):
        X = frame(outliers=2)
        y = np.array([1] * 3 + [0] * 97)
        kept, weights, metadata = clean(X, {'method': 'mad', 'action': 'drop'}, task_type='classification', y=y)
        self.assertEqual(metadata['reason'], 'class_retention_guard')
        self.assertEqual(len(kept), 100)
        kept, _, metadata = clean(X, {'method': 'mad', 'action': 'drop', 'min_per_class': 1}, task_type='classification', y=y)
        self.assertEqual(len(kept), 98)
        self.assertEqual(set(y[kept]), {0, 1})

    def test_no_forced_quota_and_missing_numeric_values_are_train_median(self):
        X = pd.DataFrame({'constant': np.ones(100), 'missing': np.full(100, np.nan)})
        kept, weights, metadata = clean(X, {'method': 'iqr'})
        self.assertEqual(metadata['status'], 'noop')
        self.assertEqual(metadata['affected_rows'], 0)
        X = frame()
        X.iloc[3:13, 0] = np.nan
        kept, weights, metadata = clean(X, {'method': 'mad'})
        self.assertEqual(metadata['representation'][0]['missing_rows'], 10)
        np.testing.assert_array_equal(weights[3:13], np.ones(10))

    def test_category_frequency_is_x_only_bounded_and_missing_is_distinct(self):
        X = pd.DataFrame({'category': ['A'] * 98 + [None, '<missing>']})
        kept, weights, metadata = clean(X, {'method': 'iqr'})
        description = metadata['representation'][0]
        self.assertEqual(description['category_keys'], 3)
        self.assertEqual(description['missing_rows'], 1)
        self.assertEqual(description['encoding'], 'training_negative_log_frequency')
        self.assertEqual(metadata['affected_rows'], 2)
        np.testing.assert_array_equal(weights[-2:], [.25, .25])

    def test_high_cardinality_auto_skips_but_explicit_request_rejects(self):
        X = frame(n=150)
        X['text'] = ['unique string ' + str(i) for i in range(len(X))]
        _, _, metadata = clean(X, {'method': 'iqr'})
        self.assertNotIn('text', metadata['selected_columns'])
        self.assertIn('categorical_cardinality_cap', [r['reason'] for r in metadata['skipped_columns']])
        with self.assertRaises(ValueError):
            clean(X, {'method': 'iqr', 'columns': ['text']})

    def test_explicit_unknown_excluded_boolean_datetime_and_nonfinite_features_reject(self):
        X = frame()
        X['bool'] = True
        X['date'] = pd.date_range('2020-01-01', periods=100)
        for name in ('unknown', 'bool', 'date'):
            with self.subTest(column=name), self.assertRaises(ValueError):
                clean(X, {'method': 'iqr', 'columns': [name]})
        with self.assertRaises(ValueError):
            clean(X, {'method': 'iqr', 'columns': ['signal']}, eligible_columns=['bool'])
        for values in (pd.Series([np.inf] + [0.] * 99), pd.Series([np.inf] + ['A'] * 99, dtype=object)):
            with self.subTest(dtype=str(values.dtype)), self.assertRaises(ValueError):
                clean(pd.DataFrame({'x': values}), {'method': 'iqr'})

    def test_eligible_columns_prevent_excluded_features_from_selecting_rows(self):
        X = frame()
        X['kept_feature'] = 1.
        kept, weights, metadata = clean(X, {'method': 'iqr'}, eligible_columns=['kept_feature'])
        np.testing.assert_array_equal(kept, np.arange(100))
        np.testing.assert_array_equal(weights, np.ones(100))
        self.assertNotIn('signal', metadata['selected_columns'])
        for eligible in ([], ['kept_feature']):
            _, weights, metadata = clean(X, {'method': 'iqr'}, eligible_columns=eligible)
            self.assertEqual(metadata['reason'], 'no_informative_supported_predictors')
            np.testing.assert_array_equal(weights, np.ones(100))
        with self.assertRaises(ValueError):
            clean(X, {'method': 'iqr', 'columns': ['signal']}, eligible_columns=[])

    def test_finite_extreme_values_do_not_create_infinite_scores_or_metadata(self):
        X = pd.DataFrame({'wide': np.array([1e308, -1e308] + [0.] * 98)})
        kept, weights, metadata = clean(X, {'method': 'mad'})
        self.assertEqual(metadata['affected_rows'], 2)
        json.dumps(metadata, allow_nan=False)

    def test_minimum_rows_and_integer_fraction_caps_keep_original_rows(self):
        _, _, small = clean(frame(n=19), {'method': 'iqr'})
        self.assertEqual(small['status'], 'guard_fallback')
        kept, weights, guarded = clean(frame(), {'method': 'iqr', 'action': 'drop', 'min_rows': 99})
        self.assertEqual(guarded['reason'], 'minimum_retained_rows_guard')
        np.testing.assert_array_equal(kept, np.arange(100))
        with patch.object(module, 'MAX_SCORE_ROWS', 99), patch.object(module, 'IsolationForest') as detector:
            kept, weights, capped = clean(frame(), {'method': 'isolation_forest'})
        detector.assert_not_called()
        self.assertEqual(capped['reason'], 'training_row_resource_cap')

    def test_isolation_forest_tiny_real_fit_deterministic_and_single_threaded(self):
        X = pd.DataFrame({'numeric': np.r_[np.linspace(-1, 1, 99), 40.],
                          'category': ['A', 'B'] * 49 + ['A', 'rare']})
        config = {'method': 'isolation_forest', 'action': 'drop', 'max_fraction': .1,
                  'n_estimators': 16, 'max_samples': 32, 'max_fit_rows': 64}
        with patch.object(module, 'IsolationForest', wraps=module.IsolationForest) as constructor:
            first = clean(X, config, seed=71)
            second = clean(X, config, seed=71)
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])
        self.assertEqual(first[2]['detector_fit_positions_sha256'], second[2]['detector_fit_positions_sha256'])
        self.assertEqual(first[2]['actual_detector_fits'], 1)
        self.assertEqual(first[2]['actual_trees'], 16)
        self.assertEqual(first[2]['fit_rows'], 64)
        self.assertLessEqual(first[2]['removed_rows'], 10)
        for call in constructor.call_args_list:
            self.assertEqual(call.kwargs['n_jobs'], 1)

    def test_detector_fit_receives_x_only_and_guard_targets_do_not_change_matrix(self):
        fitted = []
        class Detector:
            def __init__(self, **kwargs): pass
            def set_params(self, **kwargs): return self
            def fit(self, X): fitted.append(X.copy()); return self
            def score_samples(self, X): return np.full(len(X), -.6)
        X = frame()
        config = {'method': 'isolation_forest', 'n_estimators': 16}
        with patch.object(module, 'IsolationForest', Detector):
            clean(X, config, y=np.zeros(100))
            clean(X, config, y=np.arange(100) * 99.)
        self.assertEqual(len(fitted), 2)
        np.testing.assert_array_equal(fitted[0], fitted[1])
        self.assertEqual(fitted[0].shape[1], 1)

    def test_deadline_before_detector_and_between_chunks_falls_back_without_partial_change(self):
        with patch.object(module.time, 'monotonic', return_value=20.), patch.object(module, 'IsolationForest') as detector:
            kept, weights, metadata = clean(frame(), {'method': 'isolation_forest'}, deadline=19.)
        detector.assert_not_called()
        self.assertEqual(metadata['reason'], 'cleaning_time_budget')
        clock = [0.]
        class Detector:
            def __init__(self, **kwargs): pass
            def set_params(self, **kwargs): return self
            def fit(self, X): clock[0] += 2.; return self
            def score_samples(self, X): raise AssertionError('Expired detector cannot score')
        with patch.object(module.time, 'monotonic', side_effect=lambda: clock[0]), patch.object(module, 'IsolationForest', Detector):
            kept, weights, metadata = clean(frame(), {'method': 'isolation_forest'}, deadline=1.)
        self.assertEqual(metadata['actual_detector_fits'], 1)
        self.assertEqual(metadata['actual_trees'], 16)
        self.assertEqual(metadata['reason'], 'cleaning_time_budget')
        np.testing.assert_array_equal(weights, np.ones(100))

    def test_schema_target_alignment_and_runtime_controls_fail_closed(self):
        X = frame()
        for kwargs in ({'y': np.zeros(99)}, {'y': np.full(100, np.nan)}, {'y': np.full(100, np.inf)},
                       {'y': np.ones(100, dtype=bool)}, {'task_type': 'ranking'}, {'seed': True},
                       {'deadline': float('nan')}, {'max_seconds': float('inf')}, {'max_seconds': 0}):
            with self.subTest(kwargs=repr(kwargs)), self.assertRaises(ValueError):
                clean(X, {'method': 'iqr'}, **kwargs)
        duplicate = pd.concat([X, X], axis=1)
        with self.assertRaises(ValueError):
            clean(duplicate, {'method': 'iqr'})


if __name__ == '__main__':
    unittest.main()
