"""Data-free admission tests; no API, model fit or external evaluation data."""
import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from frankenml_candidates import validate_candidate_semantics, effective_config
from frankenml_search import sanitize
from frankenml_llm import sanitize_candidate
from frankenml_context import resolve_recipe_override

ROOT = Path(__file__).resolve().parents[3]
CAPTURED = ROOT / 'experiments/v41_rev2_three_hour_20261024/comparison_three_hour/runs/s20261028/v41/original_regression/task/frankenml_runs/20261024T234413_40b1e4bdb3824233bce1b419861e0bc4/trials/t008_3b24624d/candidate.json'

def ordinary():
    return {'family': 'lightgbm', 'params': {'n_estimators': 10},
        'features': {'temporal_history': {'time_column': 'period',
            'keys': [['entity', 'size']], 'smoothing': 2., 'lag_columns': ['covariate']}},
        'target_transform': 'none', 'class_weight_power': 0.}


class TemporalAdmission(unittest.TestCase):
    def assert_rejected(self, candidate, message):
        untouched = copy.deepcopy(candidate)
        with patch('subprocess.Popen', side_effect=AssertionError('Worker must not start')):
            for function in (
                lambda: validate_candidate_semantics(candidate, task_type='regression', metric='rmse'),
                lambda: sanitize(candidate),
                lambda: effective_config(candidate, task_type='regression', metric='rmse'),
            ):
                with self.assertRaisesRegex(ValueError, message): function()
            self.assertIsNone(sanitize_candidate(candidate))
        self.assertEqual(candidate, untouched)

    def test_exact_captured_key_lag_rejected_before_worker(self):
        self.assert_rejected(json.loads(CAPTURED.read_text()), 'entity-key column: floor_area')

    def test_time_column_lag_rejected(self):
        c = ordinary(); c['features']['temporal_history']['lag_columns'] = ['period']
        self.assert_rejected(c, 'time or entity-key')

    def test_second_entity_key_excluded(self):
        c = ordinary(); h = c['features']['temporal_history']
        h['keys'].append(['site', 'covariate'])
        self.assert_rejected(c, 'entity-key column: covariate')

    def test_inherited_keys_resolved_before_guard(self):
        parent = ordinary(); parent['features']['temporal_history'].pop('lag_columns')
        child = resolve_recipe_override({'parent_id': 'parent',
            'overrides': {'features': {'temporal_history': {'lag_columns': ['size']}}},
            'hypothesis': 'test'}, [{'trial_id': 'parent', 'candidate': parent, 'status': 'ok', 'score': 1., 'utility': -1.}])
        self.assert_rejected(child, 'entity-key column: size')

    def test_nested_member_rejected(self):
        bad = ordinary(); bad['features']['temporal_history']['lag_columns'] = ['size']
        c = {'family': 'llm_ensemble', 'ensemble': {'method': 'blend', 'weight_mode': 'fixed',
            'members': [{'recipe': ordinary()}, {'recipe': bad}], 'weights': [.5, .5]}}
        with self.assertRaisesRegex(ValueError, 'entity-key column: size'):
            validate_candidate_semantics(c, task_type='regression', metric='rmse')
        with self.assertRaisesRegex(ValueError, 'entity-key column: size'):
            effective_config(c, task_type='regression', metric='rmse')

    def test_explicit_distinct_lag_preserved(self):
        c = ordinary(); before = copy.deepcopy(c)
        validate_candidate_semantics(c, task_type='regression', metric='rmse')
        e = effective_config(c, task_type='regression', metric='rmse')
        self.assertEqual(e['features']['temporal_history']['lag_columns'], ['covariate'])
        self.assertEqual(c, before)
        self.assertIsNotNone(sanitize_candidate(c))

    def test_auto_remains_allowed(self):
        for limit in (1, 4, 20, 0):  # Existing encoder clamps numeric limits.
            c = ordinary(); c['features']['temporal_history'].update(lag_columns='auto', lag_max_columns=limit)
            validate_candidate_semantics(c, task_type='regression', metric='rmse')
            self.assertEqual(effective_config(c, task_type='regression', metric='rmse')['features']['temporal_history']['lag_columns'], 'auto')

    def test_no_lag_and_disabled_history_unchanged(self):
        for history in (None, False, {}, {'time_column': 'period', 'keys': [['entity', 'size']]}):
            c = ordinary(); c['features']['temporal_history'] = history
            validate_candidate_semantics(c, task_type='regression', metric='rmse')

    def test_structural_errors_rejected_without_normalizing_intent(self):
        cases = [({'keys': []}, 'one to three'),
                 ({'keys': [['entity']]}, 'two to five'),
                 ({'keys': [['entity', 'period']]}, 'must not contain'),
                 ({'lag_columns': ['a', 'b', 'c', 'd', 'e']}, 'at most four'),
                 ({'lag_columns': 'unknown'}, 'list of numeric'),
                 ({'lag_columns': 'auto', 'lag_max_columns': True}, 'must be an integer'),
                 ({'smoothing': float('nan')}, 'finite and nonnegative'),
                 ({'smoothing': -1.}, 'finite and nonnegative')]
        for override, message in cases:
            with self.subTest(override=override):
                c = ordinary(); c['features']['temporal_history'].update(override)
                with self.assertRaisesRegex(ValueError, message):
                    validate_candidate_semantics(c, task_type='regression', metric='rmse')

    def test_duplicate_names_have_existing_encoder_semantics(self):
        c = ordinary(); h = c['features']['temporal_history']
        h['keys'] = [['entity', 'size', 'entity']]
        h['lag_columns'] = ['covariate'] * 5
        validate_candidate_semantics(c, task_type='regression', metric='rmse')
        self.assertEqual(effective_config(c, task_type='regression', metric='rmse')['features']['temporal_history']['lag_columns'], ['covariate'])


if __name__ == '__main__': unittest.main()
