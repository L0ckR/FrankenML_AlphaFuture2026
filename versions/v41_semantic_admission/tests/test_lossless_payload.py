"""No API/fit regression contracts for exact-or-omitted semantic context."""
from __future__ import annotations
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

SRC = Path(os.environ.get('V41_SOURCE_DIR', Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(SRC))
from frankenml_context import bound_payload, compact_tool_result, measured_recipe, size, assert_semantic_context_identity, decision_record
from frankenml_llm import Planner, _bounded_json, compact_profile, ContextPackingError, compact_experiment
from frankenml_research import make_observed_facts


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def recipe(long=False):
    columns = [('column_' + str(i) + ('_' + '測' * 4100 if long and i == 0 else '')) for i in range(105 if long else 4)]
    return {'family': 'lightgbm', 'params': {'num_leaves': 63, 'max_depth': -1},
        'features': {'temporal_history': {'time_column': 'time', 'keys': [columns],
            'statistics': ['last', 'mean'], 'residual_baseline': 'last_mean'},
            'fitted_transform': {'steps': [{'state': {'columns': columns, 'optional': None}}]}},
        'target_transform': 'none', 'class_weight_power': 0., 'parent_id': 't000'}


def record(candidate=None):
    c = candidate or recipe()
    return {'trial_id': 't001', 'status': 'ok', 'score': 31.5, 'utility': -31.5,
            'origin': 'builtin', 'candidate': copy.deepcopy(c), 'effective_config': copy.deepcopy(c),
            'training_completed': True, 'elapsed_seconds': 1.25}


def pending(candidate=None):
    c = candidate or recipe()
    return [{'raw': copy.deepcopy(c), 'effective_config': copy.deepcopy(c),
             'fingerprint': digest(c), 'semantic_fingerprint': digest(c), 'index': i} for i in range(7)]


class LosslessPayloadTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, {'FRANKEN_LLM_TOOLKIT': '0',
            'FRANKEN_LLM_CONTEXT_CHARS': '100000', 'FRANKEN_LLM_CONTEXT_TOKENS': '65536'}, clear=True)
        self.environment.start()
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.environment.stop)
        self.addCleanup(self.directory.cleanup)

    def planner(self, loop='adaptive'):
        return Planner(task={'task_type': 'regression', 'metric': 'rmse',
            'research_contract': 'verified_evidence_v1'}, work_dir=Path(self.directory.name),
            deadline=time.monotonic()+60, enabled=False, loop=loop)

    def envelope(self, budget=None):
        return {'task': {'task_type': 'regression', 'metric': 'rmse'}, 'profile': {},
                'budget': budget or {}, 'evidence': [record()], 'parent_ids': ['t001'],
                'recent_ids': ['t001']}

    def test_actual_captured_depth_shape_is_preserved(self):
        rows = pending()
        ctx = {'remaining_builtin_recipes': rows, 'max_new_candidates': 4}
        # This is the exact producer/transport nesting in the captured defect.
        self.assertIsNone(_bounded_json(ctx)['remaining_builtin_recipes'][0]['raw']['features']['temporal_history']['keys'][0])
        result = self.planner()._compact_payload({}, [record()], [record()], 300, ctx)
        self.assertEqual(result['budget']['remaining_builtin_recipes'], rows)
        self.assertEqual(ctx['remaining_builtin_recipes'], rows)

    def test_nested_ensemble_raw_effective_and_transform_are_exact(self):
        child = recipe()
        nested = {'family': 'llm_ensemble', 'ensemble': {'method': 'blend', 'members': [
            {'trial_id': 't001', 'weight': .25, 'recipe': copy.deepcopy(child)},
            {'trial_id': 't002', 'weight': .75, 'recipe': {'family': 'llm_ensemble',
              'ensemble': {'method': 'blend', 'members': [{'recipe': copy.deepcopy(child), 'weight': 1.}]}}}]}}
        rows = pending(nested)
        result = self.planner()._compact_payload({}, [], [], 300, {'remaining_builtin_recipes': rows})
        self.assertEqual(result['budget']['remaining_builtin_recipes'], rows)
        for row in result['budget']['remaining_builtin_recipes']:
            self.assertEqual(digest(row['raw']), row['fingerprint'])

    def test_long_names_and_large_lists_are_not_leaf_truncated(self):
        original = recipe(long=True)
        result = bound_payload(self.envelope({'remaining_builtin_recipes': pending(original)}),
                               5000000, make_observed_facts)
        delivered = result['budget']['remaining_builtin_recipes'][0]['raw']
        self.assertEqual(delivered, original)
        self.assertEqual(len(delivered['features']['temporal_history']['keys'][0]), 105)
        self.assertGreater(len(delivered['features']['temporal_history']['keys'][0][0]), 4000)

    def test_valid_null_is_preserved_not_treated_as_corruption(self):
        c = recipe()
        c['params']['optional'] = None
        result = self.planner()._compact_payload({}, [], [], 300, {'remaining_builtin_recipes': pending(c)})
        self.assertIsNone(result['budget']['remaining_builtin_recipes'][0]['raw']['params']['optional'])
        self.assertEqual(result['budget']['remaining_builtin_recipes'][0]['raw'], c)

    def test_oversized_pending_catalog_is_wholly_omitted_with_full_hash(self):
        rows = pending(recipe(long=True))
        result = bound_payload(self.envelope({'remaining_builtin_recipes': rows, 'trials_remaining': 11}),
                               8000, make_observed_facts)
        self.assertNotIn('remaining_builtin_recipes', result['budget'])
        marker = result['budget']['context_omissions']['remaining_builtin_recipes']
        self.assertEqual(marker['source_sha256'], digest(rows))
        self.assertEqual(marker['item_count'], 7)
        self.assertFalse(marker['executable'])
        self.assertEqual(result['budget']['trials_remaining'], 11)
        self.assertLessEqual(size(result), 8000)
        again = bound_payload(copy.deepcopy(result), 8000, make_observed_facts)
        self.assertEqual(again['budget']['context_omissions'], result['budget']['context_omissions'])

    def test_nested_tool_fields_are_exact_or_whole_omitted(self):
        for key in ('action', 'ensemble_proposal', 'transfer_proposal', 'ensemble_inspection'):
            with self.subTest(key=key):
                block = {'tool': 'propose_blend', 'family': 'llm_ensemble', 'recipe': recipe(),
                         'members': [{'recipe': recipe(), 'weight': 1.}]}
                source = {'trial_id': 'r001', 'tool': 'propose_blend', 'status': 'ok', key: block}
                exact = compact_tool_result(source, maximum=20000)
                self.assertEqual(exact[key], block)
                block['members'][0]['recipe'] = recipe(long=True)
                omitted = compact_tool_result(source, maximum=3200)
                self.assertNotIn(key, omitted)
                self.assertEqual(omitted['context_omissions'][key]['source_sha256'], digest(block))
                again = compact_tool_result(omitted, maximum=3200)
                self.assertEqual(again['context_omissions'], omitted['context_omissions'])
                self.assertLessEqual(size(again), 3200)

    def test_legacy_parent_and_history_recipes_are_exact(self):
        r = record()
        spec = next(self.planner(loop='legacy')._propose_steps({}, [r], [r], 300))
        value = json.loads(spec.payload_json)
        self.assertEqual(value['parents'][0]['candidate'], measured_recipe(r))
        self.assertEqual(value['recent_experiments'][0]['candidate'], measured_recipe(r))
        self.assertEqual(value['observed_facts'], make_observed_facts(value))

    def test_legacy_overflow_is_an_explicit_whole_block_omission(self):
        r = record(recipe(long=True))
        payload = self.envelope()
        payload.update(parents=[r], recent_experiments=[r])
        result = bound_payload(payload, 8000, make_observed_facts)
        self.assertNotIn('parents', result)
        self.assertNotIn('recent_experiments', result)
        self.assertEqual(result['context_omissions']['parents']['source_sha256'], digest([r]))
        self.assertLessEqual(size(result), 8000)

    def test_measured_facts_do_not_become_catalog_quality(self):
        original = self.envelope({'remaining_builtin_recipes': pending()})
        reference = make_observed_facts(original)
        result = bound_payload(original, 100000, make_observed_facts)
        self.assertEqual(reference, result['observed_facts'])
        self.assertTrue(any(f.get('fact_id') == 't001:score' for f in result['observed_facts']))
        self.assertFalse(any('remaining_builtin' in str(f) for f in result['observed_facts']))

    def test_global_wire_budget_is_still_enforced(self):
        rows = pending(recipe(long=True))
        with patch.dict(os.environ, {'FRANKEN_LLM_CONTEXT_CHARS': '8000'}):
            result = self.planner()._compact_payload({}, [record()], [record()], 300,
                {'remaining_builtin_recipes': rows})
        self.assertLessEqual(len(json.dumps(result, ensure_ascii=False, separators=(',', ':'))), 8000)
        self.assertNotIn('remaining_builtin_recipes', result['budget'])
        self.assertEqual(result['budget']['context_omissions']['remaining_builtin_recipes']['source_sha256'], digest(rows))

    def test_discovered_history_long_identifiers_are_preserved(self):
        value = recipe(long=True)['features']['temporal_history']
        profile = compact_profile({'temporal_history_hypothesis': value})
        self.assertEqual(profile['temporal_history_hypothesis'], value)

    def test_discovered_history_omission_is_source_bound_and_idempotent(self):
        value = recipe(long=True)['features']['temporal_history']
        source = self.envelope()
        source['profile']['temporal_history_hypothesis'] = value
        packed = bound_payload(copy.deepcopy(source), 4000, make_observed_facts)
        self.assertNotIn('temporal_history_hypothesis', packed['profile'])
        self.assertEqual(packed['profile']['context_omissions']['temporal_history_hypothesis']['source_sha256'], digest(value))
        assert_semantic_context_identity(source, packed)
        second = bound_payload(copy.deepcopy(packed), 4000, make_observed_facts)
        assert_semantic_context_identity(packed, second)

    def test_runtime_guard_rejects_leaf_mutation_before_transport(self):
        original_packer = bound_payload
        def corrupt(*args, **kwargs):
            result = original_packer(*args, **kwargs)
            result['budget']['remaining_builtin_recipes'][0]['raw']['features']['temporal_history']['keys'][0][0] = None
            return result
        planner = self.planner()
        with patch('frankenml_context.bound_payload', side_effect=corrupt):
            with self.assertRaisesRegex(ContextPackingError, 'Semantic context'):
                planner._compact_payload({}, [], [], 300, {'remaining_builtin_recipes': pending()})
        self.assertEqual(planner.calls, 0)
        self.assertEqual(planner._last_call_stop_reason, 'context_integrity')

    def test_runtime_guard_rejects_missing_or_forged_omission_hash(self):
        original = self.envelope({'remaining_builtin_recipes': pending(recipe(long=True))})
        packed = bound_payload(copy.deepcopy(original), 8000, make_observed_facts)
        assert_semantic_context_identity(original, packed)
        packed['budget']['context_omissions']['remaining_builtin_recipes']['source_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'Missing semantic'):
            assert_semantic_context_identity(original, packed)

    def test_runtime_guard_rejects_changed_nested_measured_recipe(self):
        original = self.envelope()
        packed = copy.deepcopy(original)
        packed['evidence'][0]['candidate']['features']['temporal_history']['keys'][0][0] = None
        with self.assertRaisesRegex(ValueError, 'Measured recipe'):
            assert_semantic_context_identity(original, packed)

    def test_runtime_guard_rejects_forged_omission_reason_count_and_size(self):
        original = self.envelope({'remaining_builtin_recipes': pending(recipe(long=True))})
        for key, value in [('reason', 'queue_empty'), ('item_count', 0), ('source_characters', 1)]:
            with self.subTest(key=key):
                packed = bound_payload(copy.deepcopy(original), 8000, make_observed_facts)
                packed['budget']['context_omissions']['remaining_builtin_recipes'][key] = value
                with self.assertRaisesRegex(ValueError, 'Missing semantic'):
                    assert_semantic_context_identity(original, packed)

    def test_effective_parent_diff_exact_or_wholly_omitted_repeated(self):
        r = record()
        diff = {'semantic_change': True, 'changes': [{'path': 'features.temporal_history',
            'before': None, 'after': recipe(long=True)['features']}],
            'candidate_fingerprint': digest(r['candidate']), 'parent_fingerprint': 'a' * 64}
        r['effective_parent_diff'] = diff
        self.assertNotEqual(_bounded_json(diff), diff)
        self.assertEqual(compact_experiment(r)['effective_parent_diff'], diff)
        self.assertEqual(decision_record(r, narrow=True)['effective_parent_diff'], diff)
        original = self.envelope()
        original['evidence'] = [compact_experiment(r)]
        packed = bound_payload(copy.deepcopy(original), 4000, make_observed_facts)
        self.assertNotIn('effective_parent_diff', packed['evidence'][0])
        self.assertEqual(packed['evidence'][0]['context_omissions']['effective_parent_diff']['source_sha256'], digest(diff))
        assert_semantic_context_identity(original, packed)
        narrowed = decision_record(packed['evidence'][0], narrow=True)
        self.assertEqual(narrowed['context_omissions'], packed['evidence'][0]['context_omissions'])
        second = bound_payload(copy.deepcopy(packed), 3500, make_observed_facts)
        assert_semantic_context_identity(packed, second)


if __name__ == '__main__':
    unittest.main(verbosity=2)
