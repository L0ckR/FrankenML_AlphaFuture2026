"""Pure schema/history/cached-array tests; no model fitting or external data."""
from pathlib import Path
import copy
import hashlib
import os
import random
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from frankenml_candidates import effective_config, effective_diff, normalize_ensemble_spec, semantic_fingerprint
from frankenml_ensemble_tools import (inspect_ensemble_predictions, resolve_ensemble_candidate,
    validate_ensemble_action, verify_ensemble_candidate)
from frankenml_llm_vocabulary import experiment_vocabulary
from frankenml_search import ExperimentGraph, sanitize
from frankenml_skills import research_skills, validate_research_action


def history():
    rows = []
    for identifier, family, params in [('a', 'extra_trees', {'n_estimators': 80}),
                                      ('b', 'linear', {'alpha': 2., 'C': 3.}),
                                      ('c', 'histgb', {'max_iter': 90})]:
        rows.append({'trial_id': identifier, 'candidate': sanitize({'family': family,
            'params': params, 'features': {}, 'hypothesis': 'base provenance', 'origin': 'builtin'}),
            'status': 'ok', 'worker_started': True, 'training_completed': True,
            'purpose': 'primary_search', 'score': .5, 'utility': -.5, 'split_hash': 'split-1',
            'best_iteration': 7, 'elapsed_seconds': 3.})
    return rows


def action(tool='propose_blend', **extra):
    result = {'tool': tool, 'member_ids': ['a', 'b'], 'reason': 'Test complementary errors', 'evidence_claims': []}
    if tool == 'propose_blend':
        result['weights'] = [1., 2.]
    if tool == 'propose_stack':
        result['meta'] = {'kind': 'ridge', 'alpha': 1.}
    result.update(extra)
    return result


def candidate(tool='propose_blend', task='regression', **extra):
    return resolve_ensemble_candidate(action(tool, **extra), history(), task)


class EnsembleSchemaTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, {'FRANKEN_LLM_TOOLKIT': '1'})
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def test_resolves_exact_history_and_locks_count_without_mutation(self):
        rows = history(); before = copy.deepcopy(rows)
        rows[0]['candidate'].update(feature_request='stale nonexecuting hint', evidence_audit={'stale': True})
        before = copy.deepcopy(rows)
        result = resolve_ensemble_candidate(action(), rows, 'regression', {'valid': True})
        self.assertEqual(rows, before)
        self.assertEqual(result['family'], 'llm_ensemble')
        self.assertEqual(result['origin'], 'llm')
        ids = [m['trial_id'] for m in result['ensemble']['members']]
        self.assertEqual([result['parent_id'], *result['reference_ids']], ids)
        self.assertEqual(result['hypothesis'], 'Test complementary errors')
        self.assertEqual(result['evidence_audit'], {'valid': True})
        member = next(m for m in result['ensemble']['members'] if m['trial_id'] == 'a')
        self.assertEqual(member['recipe']['params']['best_iteration'], 7)
        for metadata in ('feature_request', 'hypothesis', 'evidence_audit', 'origin', 'parent_id', 'reference_ids'):
            self.assertNotIn(metadata, member['recipe'])
        self.assertEqual(verify_ensemble_candidate(result, rows, 'regression'), result)

    def test_only_supported_families_lock_measured_iterations(self):
        result = candidate()
        linear = next(m['recipe'] for m in result['ensemble']['members'] if m['trial_id'] == 'b')
        self.assertNotIn('best_iteration', linear['params'])
        rows = history(); rows[0]['best_iteration'] = 0
        with self.assertRaisesRegex(ValueError, 'measured training iteration'):
            resolve_ensemble_candidate(action(), rows, 'regression')

    def test_failed_nonprimary_untrained_and_recursive_members_rejected(self):
        for field, value in [('status', 'error'), ('training_completed', False), ('worker_started', False),
                             ('purpose', 'hypothesis_screening'), ('purpose', 'secondary_validation'),
                             ('score', float('nan'))]:
            rows = history(); rows[0][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                validate_ensemble_action(action(), rows)
        for family in ('llm_ensemble', 'kmeans', 'lightgbm_ranker'):
            rows = history(); rows[0]['candidate']['family'] = family
            with self.subTest(family=family), self.assertRaises(ValueError):
                validate_ensemble_action(action(), rows)

    def test_member_bounds_unknown_and_ambiguous_history(self):
        for ids in ([], ['a'], ['a', 'a'], ['a', 'missing'], ['a', 2], ['a', 'b', 'c', 'd', 'e', 'f']):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                validate_ensemble_action(action(member_ids=ids), history())
        with self.assertRaisesRegex(ValueError, 'Ambiguous'):
            validate_ensemble_action(action(), history() + [history()[0]])

    def test_raw_recipe_injection_inactive_fields_and_disabled_toolkit_rejected(self):
        for extra in ({'recipe': {}}, {'members': []}, {'ensemble': {}}, {'folds': 3}, {'meta': {}}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                validate_ensemble_action(action(**extra), history())
        for tool in ('inspect_ensemble', 'propose_blend', 'propose_stack'):
            with patch.dict(os.environ, {'FRANKEN_LLM_TOOLKIT': '0'}), self.assertRaises(ValueError):
                validate_research_action(action(tool), history())
        with self.assertRaises(ValueError):
            validate_research_action(action(), history(), task_type='ranking')

    def test_owner_audit_annotation_is_discarded_then_passed_explicitly(self):
        raw = action(evidence_audit={'valid': 'forged'})
        validated = validate_research_action(raw, history())
        self.assertNotIn('evidence_audit', validated)
        resolved = resolve_ensemble_candidate(raw, history(), 'regression')
        self.assertNotIn('evidence_audit', resolved)
        resolved = resolve_ensemble_candidate(raw, history(), 'regression', {'valid': True})
        self.assertEqual(resolved['evidence_audit'], {'valid': True})

    def test_weights_strictly_positive_finite_and_aligned(self):
        for weights in (None, [], [1.], [0., 1.], [-1., 2.], [True, 1.], [float('nan'), 1.], [float('inf'), 1.]):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                validate_ensemble_action(action(weights=weights), history())
        self.assertEqual(validate_ensemble_action(action(weights=[1e308, 1e308]), history())['weights'], [.5, .5])

    def test_stack_meta_and_fold_types_and_task_match(self):
        result = candidate('propose_stack')
        self.assertEqual(result['ensemble']['folds'], 3)
        for folds in (True, 1, 5, 3., '3'):
            with self.subTest(folds=folds), self.assertRaises(ValueError):
                candidate('propose_stack', folds=folds)
        for meta in ({'kind': 'ridge'}, {'kind': 'ridge', 'alpha': 0}, {'kind': 'ridge', 'alpha': float('inf')},
                     {'kind': 'ridge', 'alpha': True}, {'kind': 'ridge', 'alpha': 1., 'C': 1.}, {'kind': 'other', 'alpha': 1.}):
            with self.subTest(meta=meta), self.assertRaises(ValueError):
                candidate('propose_stack', meta=meta)
        with self.assertRaises(ValueError):
            candidate('propose_stack', task='classification')
        result = candidate('propose_stack', task='classification', meta={'kind': 'logistic', 'C': 2.})
        self.assertEqual(result['ensemble']['meta'], {'kind': 'logistic', 'C': 2.})

    def test_fixed_weight_mode_canonicalizes_to_legacy_spec(self):
        plain = candidate()
        explicit = candidate(weight_mode='fixed')
        self.assertEqual(plain, explicit)
        self.assertNotIn('weight_mode', explicit['ensemble'])
        spec = copy.deepcopy(plain['ensemble']); spec['weight_mode'] = 'fixed'
        self.assertEqual(normalize_ensemble_spec(spec), plain['ensemble'])
        for folds in (None, 2, 3):
            with self.subTest(folds=folds), self.assertRaises(ValueError):
                candidate(weight_mode='fixed', folds=folds)

    def test_oof_blend_seed_folds_identity_cost_and_verification(self):
        proposal = candidate(weight_mode='oof')
        spec = proposal['ensemble']
        self.assertEqual(spec['weight_mode'], 'oof')
        self.assertEqual(spec['folds'], 3)
        self.assertNotIn('meta', spec)
        self.assertEqual(spec['weights'], candidate()['ensemble']['weights'])
        self.assertEqual(verify_ensemble_candidate(proposal, history(), 'regression'), proposal)
        self.assertEqual(sanitize(proposal), proposal)
        self.assertNotEqual(semantic_fingerprint(proposal), semantic_fingerprint(candidate()))
        self.assertNotEqual(semantic_fingerprint(proposal), semantic_fingerprint(candidate(weight_mode='oof', folds=2)))
        self.assertNotEqual(semantic_fingerprint(proposal), semantic_fingerprint(candidate(weight_mode='oof', weights=[2., 1.])))
        graph = ExperimentGraph('regression', 'rmse', 'graph', 9)
        graph.records.extend(history())
        self.assertEqual(graph.expected_cost(proposal), 24.)
        self.assertEqual(graph.expected_cost(candidate(weight_mode='oof', folds=4)), 30.)

    def test_oof_blend_canonical_reordering_retains_aligned_seeds(self):
        first = candidate(weight_mode='oof', folds=4)
        second = candidate(weight_mode='oof', folds=4, member_ids=['b', 'a'], weights=[4., 2.])
        self.assertEqual(first, second)
        self.assertEqual(normalize_ensemble_spec(first['ensemble']), first['ensemble'])
        changed_history = history()
        changed_history[0]['candidate']['features']['missing_count'] = True
        with self.assertRaisesRegex(ValueError, 'differ from exact'):
            verify_ensemble_candidate(first, changed_history, 'regression')

    def test_oof_blend_invalid_mode_fold_and_inactive_meta_rejected(self):
        for mode in ('auto', None, True, 2):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                candidate(weight_mode=mode)
        for folds in (None, True, 1, 5, 3., '3'):
            with self.subTest(folds=folds), self.assertRaises(ValueError):
                candidate(weight_mode='oof', folds=folds)
        with self.assertRaises(ValueError):
            candidate(weight_mode='oof', meta={'kind': 'ridge', 'alpha': 1.})
        with self.assertRaises(ValueError):
            validate_ensemble_action(action('inspect_ensemble', weight_mode='oof'), history())
        proposal = candidate('propose_stack'); proposal['ensemble']['weight_mode'] = 'oof'
        with self.assertRaises(ValueError):
            sanitize(proposal)

    def test_oof_blend_rejects_materialized_code_and_domain_weights(self):
        rows = history(); code = 'def transform(X):\n    return X.copy()\n'
        rows[0]['candidate']['feature_code'] = code
        rows[0].update(feature_applied=True, feature_code_sha256=hashlib.sha256(code.encode()).hexdigest())
        fixed = resolve_ensemble_candidate(action(), rows, 'regression')
        with self.assertRaisesRegex(ValueError, 'fold-local'):
            resolve_ensemble_candidate(action(weight_mode='oof'), rows, 'regression')
        packed = copy.deepcopy(fixed['ensemble']); packed.update(weight_mode='oof', folds=3)
        for member in packed['members']:
            member['recipe'].pop('feature_code', None)
        with self.assertRaisesRegex(ValueError, 'fold-local'):
            normalize_ensemble_spec(packed, allow_materialized_code=True)
        rows = history(); rows[0]['candidate']['features']['domain_weighting'] = 'conditional'
        with self.assertRaisesRegex(ValueError, 'fold-local'):
            resolve_ensemble_candidate(action(weight_mode='oof'), rows, 'classification')

    def test_oof_blend_docs_distinguish_seed_weights_and_adaptive_score(self):
        vocabulary = experiment_vocabulary()['research_tools']['propose_blend']
        self.assertIn("weight_mode='oof'", vocabulary)
        self.assertIn('seeds', vocabulary)
        self.assertIn('not independent confirmation', vocabulary)
        card = next(c for c in research_skills({'task_type': 'classification'}, {})
                    if c['id'] == 'explicit_ensemble_hypothesis')
        self.assertIn('weight_mode=oof', ' '.join(card['procedure'][:2]))
        self.assertIn('Seed weights are not the learned weights', ' '.join(card['procedure']))

    def test_code_hash_application_required_and_stack_restrictions(self):
        rows = history(); code = 'def transform(X):\n    return X.copy()\n'
        digest = hashlib.sha256(code.encode()).hexdigest()
        rows[0]['candidate']['feature_code'] = code
        rows[0].update(feature_applied=True, feature_code_sha256=digest)
        result = resolve_ensemble_candidate(action(), rows, 'regression')
        member = next(m['recipe'] for m in result['ensemble']['members'] if m['trial_id'] == 'a')
        self.assertEqual(member['feature_code_sha256'], digest)
        with self.assertRaises(ValueError):
            resolve_ensemble_candidate(action('propose_stack'), rows, 'regression')
        for field, value in [('feature_applied', False), ('feature_code_sha256', '0' * 64)]:
            invalid = copy.deepcopy(rows); invalid[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                resolve_ensemble_candidate(action(), invalid, 'regression')
        rows = history(); rows[0]['candidate']['features']['domain_weighting'] = 'conditional'
        resolve_ensemble_candidate(action(), rows, 'classification')
        with self.assertRaises(ValueError):
            resolve_ensemble_candidate(action('propose_stack', meta={'kind': 'logistic', 'C': 1.}), rows, 'classification')

    def test_materialized_code_requires_explicit_backend_flag_and_stable_order(self):
        rows = history(); code = 'def transform(X):\n    return X.copy()\n'
        rows[0]['candidate']['feature_code'] = code
        rows[0].update(feature_applied=True, feature_code_sha256=hashlib.sha256(code.encode()).hexdigest())
        spec = resolve_ensemble_candidate(action(), rows, 'regression')['ensemble']
        packed = copy.deepcopy(spec)
        for member in packed['members']:
            member['recipe'].pop('feature_code', None)
        with self.assertRaises(ValueError):
            normalize_ensemble_spec(packed, task_type='regression')
        rebuilt = normalize_ensemble_spec(packed, task_type='regression', allow_materialized_code=True)
        self.assertEqual(rebuilt, packed)
        rebuilt['method'] = 'stack'; rebuilt.pop('weights'); rebuilt.update(folds=3, meta={'kind': 'ridge', 'alpha': 1.})
        with self.assertRaises(ValueError):
            normalize_ensemble_spec(rebuilt, task_type='regression', allow_materialized_code=True)

    def test_embedded_forgery_and_wrong_ancestry_cannot_pass_reverification(self):
        for change in ('recipe', 'parent_id', 'reference_ids'):
            result = candidate()
            if change == 'recipe':
                result['ensemble']['members'][0]['recipe']['features']['missing_count'] = True
            else:
                result[change] = 'forged' if change == 'parent_id' else []
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify_ensemble_candidate(result, history(), 'regression')

    def test_strict_atomic_top_level_and_nested_schema(self):
        for key, value in [('params', {'alpha': 4.}), ('features', {'missing_count': True}), ('target_transform', 'log1p'),
                           ('class_weight_power', .5), ('feature_code', 'x'), ('cleaning', {}), ('unknown', 1), ('origin', 'builtin')]:
            result = candidate(); result[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                sanitize(result)
        for field, value in [('unknown', 1), ('meta', {}), ('folds', 2)]:
            result = candidate(); result['ensemble'][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                sanitize(result)
        result = candidate(); result['ensemble']['members'][0]['recipe']['params']['unknown'] = 7
        with self.assertRaises(ValueError):
            sanitize(result)

    def test_canonical_order_proportional_weights_trial_aliases_and_idempotence(self):
        a = candidate(); b = candidate(member_ids=['b', 'a'], weights=[4., 2.])
        self.assertEqual(a['ensemble'], b['ensemble'])
        self.assertEqual(semantic_fingerprint(a), semantic_fingerprint(b))
        for member in b['ensemble']['members']:
            member['trial_id'] += '_alias'
        self.assertEqual(semantic_fingerprint(a), semantic_fingerprint(b))
        for task in (None, 'regression', 'classification'):
            normalized = normalize_ensemble_spec(a['ensemble'], task_type=task)
            self.assertEqual(normalize_ensemble_spec(normalized, task_type=task), normalized)
            self.assertEqual([m['trial_id'] for m in normalized['members']], [m['trial_id'] for m in a['ensemble']['members']])
        randomizer = random.Random(42)
        for _ in range(50):
            a = candidate(weights=[10. ** randomizer.uniform(-50, 50), 10. ** randomizer.uniform(-50, 50)])
            self.assertEqual(normalize_ensemble_spec(a['ensemble']), a['ensemble'])

    def test_duplicate_effective_members_and_nested_count_fraction_identity(self):
        result = candidate()
        result['ensemble']['members'][1]['recipe'] = copy.deepcopy(result['ensemble']['members'][0]['recipe'])
        with self.assertRaisesRegex(ValueError, 'Duplicate effective'):
            sanitize(result)
        a = candidate(); b = copy.deepcopy(a)
        for value, proposal in [(1, a), (1., b)]:
            base = next(m['recipe'] for m in proposal['ensemble']['members'] if m['recipe']['family'] == 'extra_trees')
            base['params']['max_features'] = value
        self.assertNotEqual(semantic_fingerprint(a), semantic_fingerprint(b))
        self.assertTrue(effective_diff(a, b)['semantic_change'])
        self.assertNotEqual(semantic_fingerprint(candidate(weights=[1, 1])), semantic_fingerprint(candidate(weights=[1, 2])))

    def test_task_inactive_member_controls_do_not_change_execution_identity(self):
        a = candidate(task='classification')
        expected = semantic_fingerprint(a, task_type='classification')
        for alpha in (0.001, 1., 100., 100000.):
            b = copy.deepcopy(a)
            linear = next(m['recipe'] for m in b['ensemble']['members'] if m['recipe']['family'] == 'linear')
            linear['params']['alpha'] = alpha
            b = sanitize(b)
            self.assertEqual(semantic_fingerprint(b, task_type='classification'), expected)

    def test_graph_no_optimizer_mutation_and_nested_cost(self):
        graph = ExperimentGraph('regression', 'rmse', 'graph', 9)
        rows = history(); graph.records.extend(rows)
        blend = candidate(); stack = candidate('propose_stack')
        self.assertEqual(graph.expected_cost(blend), 6.)
        self.assertEqual(graph.expected_cost(stack), 24.)
        graph.parameter_tuner = Mock()
        record = {'trial_id': 'ens', 'candidate': blend, 'origin': 'llm', 'status': 'ok', 'utility': -.4}
        graph.observe(record)
        graph.parameter_tuner.observe.assert_not_called()
        self.assertEqual(graph._mutations(record, [record]), [])
        graph.discard(blend, reason='test')
        graph.parameter_tuner.discard.assert_not_called()
        self.assertTrue(all(c['family'] != 'llm_ensemble' for c in graph.drafts))

    def test_vocabulary_and_skills_advertise_typed_tools_only_when_enabled(self):
        vocabulary = experiment_vocabulary()
        for tool in ('inspect_ensemble', 'propose_blend', 'propose_stack'):
            self.assertIn(tool, vocabulary['research_tools'])
        self.assertEqual(vocabulary['model_parameters']['by_family']['llm_ensemble'], [])
        self.assertIn('ONLY', vocabulary['candidate_contract']['ensemble'])
        cards = research_skills({'task_type': 'regression'}, {})
        card = next(c for c in cards if c['id'] == 'explicit_ensemble_hypothesis')
        self.assertIn('out-of-fold', ' '.join(card['procedure']))
        self.assertIn('candidate_queued', ' '.join(card['procedure']))
        self.assertIn('train-only OOF', ' '.join(card['procedure'][:2]))
        with patch.dict(os.environ, {'FRANKEN_LLM_TOOLKIT': '0'}):
            self.assertNotIn('propose_stack', experiment_vocabulary()['research_tools'])
            self.assertFalse(any(c['id'] == 'explicit_ensemble_hypothesis' for c in research_skills({'task_type': 'regression'}, {})))


class CachedInspectionTests(unittest.TestCase):
    def test_fixed_regression_blend_and_residual_complementarity_without_test_read(self):
        rows = history()[:2]; truth = np.array([0., 1., 2., 3.])
        residual = np.array([-1., 1., -1., 1.])
        class NeverRead:
            def __array__(self, *args, **kwargs):
                raise AssertionError('test predictions were accessed')
        successes = [(rows[0], truth + residual, NeverRead()), (rows[1], truth - residual, NeverRead())]
        result = inspect_ensemble_predictions(action('inspect_ensemble'), successes, truth, 'regression', 'rmse')
        self.assertEqual(result['blend_score'], 0.)
        self.assertEqual(result['best_member_score'], 1.)
        self.assertEqual(result['utility_delta_vs_best'], 1.)
        self.assertAlmostEqual(result['pairwise_correlations'][0]['correlation'], -1.)
        self.assertFalse(result['new_training']); self.assertFalse(result['weight_optimization'])
        self.assertFalse(result['oof']); self.assertFalse(result['independent_confirmation'])

    def test_class_probabilities_and_fixed_asymmetric_weights(self):
        rows = history()[:2]; truth = np.array([0, 1, 0, 1])
        a = np.array([[.8, .2], [.4, .6], [.9, .1], [.3, .7]])
        b = np.array([[.6, .4], [.2, .8], [.7, .3], [.1, .9]])
        result = inspect_ensemble_predictions(action('inspect_ensemble', weights=[1, 3]),
            [(rows[0], a, None), (rows[1], b, None)], truth, 'classification', 'log_loss')
        from frankenml_metrics import score_predictions
        self.assertAlmostEqual(result['blend_score'], score_predictions(truth, a * .25 + b * .75, 'log_loss'))
        self.assertEqual(result['weights'], [.25, .75])
        self.assertEqual(result['correlation_kind'], 'flattened_class_probability')

    def test_split_shape_class_axis_and_nonfinite_fail_closed(self):
        truth = np.array([0, 1, 0, 1]); probability = np.array([[.8, .2], [.4, .6], [.9, .1], [.3, .7]])
        for condition in ('split', 'rows', 'class_axis', 'labels', 'nan'):
            rows = history()[:2]; a = probability.copy(); b = probability.copy()
            if condition == 'split': rows[1]['split_hash'] = 'other'
            if condition == 'rows': b = b[:-1]
            if condition == 'class_axis': b = np.ones((4, 3)) / 3
            if condition == 'labels': b = truth.copy()
            if condition == 'nan': b[0, 0] = np.nan
            with self.subTest(condition=condition), self.assertRaises(ValueError):
                inspect_ensemble_predictions(action('inspect_ensemble'), [(rows[0], a, None), (rows[1], b, None)], truth, 'classification', 'log_loss')

    def test_constant_correlation_is_explicitly_undefined(self):
        rows = history()[:2]; truth = np.arange(4.)
        result = inspect_ensemble_predictions(action('inspect_ensemble'),
            [(rows[0], truth + 1, None), (rows[1], truth + 2, None)], truth, 'regression', 'rmse')
        self.assertIsNone(result['pairwise_correlations'][0]['correlation'])
        self.assertFalse(result['pairwise_correlations'][0]['defined'])


if __name__ == '__main__':
    unittest.main()
