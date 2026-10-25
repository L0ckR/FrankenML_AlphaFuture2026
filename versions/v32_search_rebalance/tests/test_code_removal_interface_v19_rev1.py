"""Synthetic code-removal contracts; no provider, model fits or benchmark IO."""
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from frankenml_candidates import effective_config, effective_diff, semantic_fingerprint
from frankenml_context import resolve_recipe_override
from frankenml_engine import Engine
from frankenml_llm import Planner, _materialize_parent_code, _normalize_feature_request, _output_contract, sanitize_candidate
from frankenml_llm_vocabulary import experiment_vocabulary
from frankenml_search import ExperimentGraph
from frankenml_worker import main as worker_main

CODE = 'def transform(X):\n    X = X.copy()\n    X["derived"] = X["x"] + 1.0\n    return X\n'
DELETE = {'$delete': True}
CODE_KEYS = ('feature_code', 'feature_code_sha256', 'feature_request')


def parent(seed=0, family='linear'):
    rng = random.Random(seed)
    params = {'alpha': 1.79 + rng.random()} if family == 'linear' else {'n_estimators': 80, 'max_depth': 4}
    return {'trial_id': 'observed_parent', 'status': 'ok', 'origin': 'llm', 'score': 1., 'utility': -1.,
        'split_hash': 'synthetic_locked_split', 'candidate': {'family': family, 'params': params,
            'features': {'missing_count': bool(seed % 2), 'selected_columns': ['x', 'z'],
                'pairwise': [{'left': 'x', 'right': 'z', 'op': 'ratio'}]},
            'target_transform': 'signed_log1p', 'class_weight_power': 0.,
            'feature_code': CODE, 'feature_code_sha256': hashlib.sha256(CODE.encode()).hexdigest(),
            'feature_request': 'Old request already implemented by stored source'}}


def proposal(key='feature_code_sha256', extra=None):
    return {'parent_id': 'observed_parent', 'overrides': {key: copy.deepcopy(DELETE), **(extra or {})},
        'hypothesis': 'Remove only generated code after its ablation failed',
        'evidence_claims': [{'fact_id': 'observed_parent:score', 'value': 1.}]}


def materialize(request, record):
    expanded = resolve_recipe_override(request, [record])
    return _materialize_parent_code(_normalize_feature_request(expanded), {record['trial_id']: record['candidate']})


class CodeRemovalInterfaceTests(unittest.TestCase):
    def assert_no_code(self, recipe):
        self.assertFalse(set(CODE_KEYS) & set(recipe))
        self.assertNotIn('feature_request', recipe.get('features', {}))

    def test_seeded_removal_properties_preserve_parent_and_other_effective_settings(self):
        # Property matrix covers raw source-only and source+hash storage, both
        # deletion spellings, family normalization and varying unrelated values.
        for seed in range(8):
            for family in ('linear', 'extra_trees', 'lightgbm'):
                for key in ('feature_code', 'feature_code_sha256'):
                    row = parent(seed, family)
                    if seed % 2:
                        row['candidate'].pop('feature_code_sha256')
                    row['candidate']['features']['feature_request'] = 'Legacy inherited request'
                    req = proposal(key)
                    before = copy.deepcopy((row, req))
                    child = materialize(req, row)
                    self.assertEqual((row, req), before)
                    self.assert_no_code(child)
                    expected = copy.deepcopy(row['candidate'])
                    for k in CODE_KEYS: expected.pop(k, None)
                    expected['features'].pop('feature_request')
                    for k, v in expected.items(): self.assertEqual(child[k], v)
                    self.assertNotEqual(semantic_fingerprint(row['candidate'], task_type='regression', metric='rmse'),
                                        semantic_fingerprint(child, task_type='regression', metric='rmse'))
                    delta = effective_diff(child, row['candidate'], task_type='regression', metric='rmse')
                    # The legacy request can still be recorded in effective
                    # config; its explicit stale-intent cleanup is intentional.
                    self.assertIn('feature_code_sha256', [c['path'] for c in delta['changes']])
                    self.assertLessEqual({c['path'] for c in delta['changes']},
                        {'feature_code_sha256', 'features.feature_request', 'feature_request'})
                    child['features']['selected_columns'].append('mutated_child')
                    self.assertEqual((row, req), before)

    def test_delete_both_and_hash_only_parent_are_supported(self):
        row = parent()
        result = materialize(proposal(extra={'feature_code': DELETE, 'feature_request': DELETE}), row)
        self.assert_no_code(result)
        row['candidate'].pop('feature_code')
        self.assert_no_code(materialize(proposal(), row))

    def test_deletion_without_code_is_rejected_as_noop(self):
        for fields in ({}, {'feature_code': ''}, {'feature_code_sha256': ''}, {'feature_request': 'unimplemented'}):
            row = parent()
            for k in CODE_KEYS: row['candidate'].pop(k, None)
            row['candidate'].update(fields)
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, 'no-op'):
                resolve_recipe_override(proposal(), [row])

    def test_conflicting_delete_replacement_and_new_requests_are_rejected(self):
        row = parent()
        variations = [
            {'feature_request': 'New intentional request'},
            {'feature_request': ''},
            {'features': {'feature_request': 'Nested intentional request'}},
            {'feature_code': CODE},
            {'feature_code': None},
        ]
        for extra in variations:
            req = proposal(extra=extra)
            before = copy.deepcopy((row, req))
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                resolve_recipe_override(req, [row])
            self.assertEqual((row, req), before)
        for replacement in (None, 'different-reference', row['candidate']['feature_code_sha256']):
            with self.subTest(reference=replacement), self.assertRaisesRegex(ValueError, 'Ambiguous'):
                resolve_recipe_override(proposal('feature_code', {'feature_code_sha256': replacement}), [row])

    def test_strict_delete_marker_and_explicit_null_request(self):
        row = parent()
        for bad in ({'$delete': 1}, {'$delete': False}, {'$delete': True, 'other': 1}, {'$delete': 'true'}):
            with self.subTest(marker=bad), self.assertRaises(ValueError):
                resolve_recipe_override({'parent_id': row['trial_id'], 'overrides': {'feature_code_sha256': bad}}, [row])
        self.assert_no_code(materialize(proposal(extra={'feature_request': None,
            'features': {'feature_request': None}}), row))

    def test_replacement_request_without_delete_keeps_intent_and_enters_coder_path(self):
        row = parent()
        request = 'New numeric formula, intentionally replaces prior generated code'
        result = materialize({'parent_id': row['trial_id'], 'overrides': {'feature_request': request}}, row)
        self.assertEqual(result['feature_request'], request)
        self.assertNotIn('feature_code', result)
        self.assertNotIn('feature_code_sha256', result)
        self.assertEqual(result['params'], row['candidate']['params'])

    def test_actual_planner_accepts_drop_without_coder_and_graph_sees_new_recipe(self):
        row = parent()
        req = proposal()
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            planner = Planner({'task_type': 'regression', 'metric': 'rmse', 'research_contract': 'verified_evidence_v1'},
                Path(directory), time.monotonic() + 60, enabled=False, loop='adaptive', features_enabled=False)
            with patch.object(planner, '_chat', return_value={'candidates': [req]}), \
                    patch.object(planner, 'code_features', side_effect=AssertionError('No coder needed')):
                got = planner.propose({'columns': ['x', 'z'], 'n_features': 2}, [row], [row], 30)
        self.assertEqual(len(got), 1)
        self.assert_no_code(got[0])
        graph = ExperimentGraph('regression', 'rmse', 'portfolio', 1, llm_loop='adaptive')
        graph.drafts = []
        graph.observe(row)
        self.assertEqual(graph.enqueue(got), 1)
        graph.mark_seen(got[0])
        self.assertEqual(graph.enqueue(got), 0)
        self.assertEqual(graph.last_enqueue_rejections[0]['reason'], 'seen_duplicate')

    def test_engine_frames_and_worker_transport_have_no_generated_code_without_fitting(self):
        row = parent()
        candidate = sanitize_candidate(materialize(proposal(), row))
        self.assert_no_code(candidate)
        frame = pd.DataFrame({'x': np.arange(8, dtype=float), 'z': np.arange(8, dtype=float) + 1})
        engine = Engine.__new__(Engine)
        engine.task = SimpleNamespace(X=frame, X_test=frame.iloc[:2].copy())
        engine.train_idx, engine.valid_idx, engine.confirmation_idx = np.arange(6), np.arange(6, 8), []
        engine.split_hash, engine.feature_cache = 'synthetic_split', {}
        with patch('frankenml_sandbox.transform_features_isolated', side_effect=AssertionError('Removed code executed')) as transform:
            for full in (False, True):
                frames = engine._frames(candidate, full=full)
                self.assertTrue(all(list(x.columns) == ['x', 'z'] for x in frames))
            transform.assert_not_called()
        class ReachedFitBoundary(Exception): pass
        def fit_boundary(*args, **kwargs):
            self.assert_no_code(kwargs['candidate'])
            self.assertTrue(all(list(args[i].columns) == ['x', 'z'] for i in (0, 2, 3)))
            raise ReachedFitBoundary()
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            work = Path(directory)
            (work / 'input.pkl').write_bytes(b'')  # Synthetic transport is mocked; no saved model is opened.
            req = {'work_dir': str(work), 'package_root': str(ROOT / 'src'), 'threads': 1,
                'toolkit_enabled': True, 'task_type': 'regression', 'metric': 'rmse', 'candidate': candidate,
                'seed': 1, 'max_seconds': 1., 'save_model': False}
            path = work / 'request.json';path.write_text(json.dumps(req))
            data = {'X_train': frame.iloc[:6], 'y_train': np.arange(6), 'X_valid': frame.iloc[6:], 'X_test': frame.iloc[:2]}
            with patch('frankenml_sandbox.install_worker_isolation', return_value={'mocked_for_contract_test': True}), \
                    patch('frankenml_worker.pickle.load', return_value=data), \
                    patch('frankenml_models.fit_predict', side_effect=fit_boundary) as fit:
                with self.assertRaises(ReachedFitBoundary): worker_main(path)
                self.assertEqual(fit.call_count, 1)
            self.assertFalse((work / 'predictions.npz').exists())
            self.assertFalse((work / 'model.pkl').exists())

    def test_documented_delete_example_executes_atomically(self):
        example = experiment_vocabulary()['candidate_contract']['remove_generated_code_example']
        example['parent_id'] = 'observed_parent'
        self.assert_no_code(materialize(example, parent()))
        for enabled in (False, True):
            contract = _output_contract('planner', enabled)
            self.assertIn('atomically removes source, hash', contract)
            self.assertIn('deletion of absent code', contract)


if __name__ == '__main__':
    unittest.main()
