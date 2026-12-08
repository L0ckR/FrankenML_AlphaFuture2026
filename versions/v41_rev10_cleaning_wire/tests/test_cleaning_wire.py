"""No-network, no-fit checks of a reversible wire projection and provenance."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch
import zipfile

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / 'src'))
import frankenml_llm as llm
from frankenml_context import resolve_recipe_override, RECIPE_KEYS
from frankenml_cleaning import normalize_cleaning_config
from frankenml_candidates import effective_config

ARCHIVE = ROOT / 'submissions/frankenml_solution_v41_rev9_openrouter_reasoning_candidate_flat.zip'
ARCHIVE_SHA = '1ac820824b978dd40994eba2eae8435daf642466d9e82f30d360920c83e62f16'
WORK = ROOT / ('experiments/v41_rev4_three_hour_20261025/comparison_three_hour/runs/'
    's20261028/v41/original_regression/task/frankenml_runs/20261025T003034_e290966fdf8b4744b2cc6f2adf9d15b5')

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()

def standalone(**extra):
    return {'family': 'lightgbm', 'params': {'n_estimators': 50}, 'features': {'missing_count': True},
        'target_transform': 'none', 'class_weight_power': 0., 'parent_id': None,
        'hypothesis': 'Controlled cleaning test', **extra}

def history(cleaning=None):
    parent = standalone()
    if cleaning is not None:
        parent['cleaning'] = copy.deepcopy(cleaning)
    return [{'trial_id': 'parent', 'status': 'ok', 'candidate': parent}]

def admitted(raw, records=()):
    canonical, operations = llm.normalize_cleaning_wire_proposal(raw)
    resolved = resolve_recipe_override(canonical, list(records))
    accepted = llm.sanitize_candidate(resolved)
    if accepted is None:
        raise ValueError('Rejected by unchanged candidate/cleaning validation')
    return canonical, resolved, accepted, operations

def parent_module():
    assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == ARCHIVE_SHA
    module = types.ModuleType('_rev9_cleaning_wire_parent')
    module.__file__ = str(ARCHIVE) + '/frankenml_llm.py'
    sys.modules[module.__name__] = module
    with zipfile.ZipFile(ARCHIVE) as z:
        exec(compile(z.read('frankenml_llm.py'), module.__file__, 'exec'), module.__dict__)
    return module

class CleaningProjectionTests(unittest.TestCase):
    def test_standalone_promotes_only_exact_location_without_mutation(self):
        config = {'method': 'iqr', 'threshold': 3, 'columns': ['z', 'a']}
        raw = standalone(features={'missing_count': True, 'cleaning': config})
        before = copy.deepcopy(raw)
        canonical, resolved, accepted, operations = admitted(raw)
        self.assertEqual(raw, before)
        self.assertEqual(canonical, {**raw, 'features': {'missing_count': True}, 'cleaning': config})
        self.assertEqual(operations, [{'source_path': 'features.cleaning',
            'destination_path': 'cleaning', 'source_value': config}])
        self.assertEqual(accepted['cleaning'], normalize_cleaning_config(config))
        self.assertEqual(canonical['cleaning']['columns'], ['z', 'a'])
        canonical['cleaning']['columns'].append('mutated')
        self.assertEqual(raw, before)
        self.assertEqual(operations[0]['source_value']['columns'], ['z', 'a'])

    def test_child_projection_precedes_inheritance_and_retains_parent_features(self):
        raw = {'parent_id': 'parent', 'overrides': {'features': {'cleaning': {'method': 'mad'}}}}
        canonical, resolved, accepted, operations = admitted(raw, history())
        self.assertEqual(canonical['overrides'], {'features': {}, 'cleaning': {'method': 'mad'}})
        self.assertTrue(resolved['features']['missing_count'])
        self.assertEqual(operations[0]['source_path'], 'overrides.features.cleaning')
        self.assertEqual(accepted['cleaning']['method'], 'mad')

    def test_partial_patch_merges_before_defaults_and_preserves_inherited_fields(self):
        parent = {'method': 'iqr', 'action': 'downweight', 'threshold': 7., 'downweight_factor': .7,
            'max_fraction': .09, 'columns': ['x']}
        records = history(parent)
        raw = {'parent_id': 'parent', 'overrides': {'features': {'cleaning': {'max_fraction': .04}}}}
        _, resolved, accepted, _ = admitted(raw, records)
        self.assertEqual(resolved['cleaning'], {**parent, 'max_fraction': .04})
        self.assertEqual(accepted['cleaning'], normalize_cleaning_config({**parent, 'max_fraction': .04}))
        self.assertEqual(records[0]['candidate']['cleaning'], parent)

    def test_null_and_exact_delete_preserve_existing_clear_semantics(self):
        for value in (None, {'$delete': True}):
            with self.subTest(value=value):
                raw = {'parent_id': 'parent', 'overrides': {'features': {'cleaning': value}}}
                canonical, resolved, accepted, operations = admitted(raw, history({'method': 'mad'}))
                expected = {'parent_id': 'parent', 'overrides': {'cleaning': value, 'features': {}}}
                self.assertEqual(canonical, expected)
                self.assertEqual(resolved, resolve_recipe_override(expected, history({'method': 'mad'})))
                self.assertNotIn('cleaning', accepted)
                self.assertEqual(operations[0]['source_value'], value)

    def test_empty_patch_inherits_instead_of_disabling_parent(self):
        records = history({'method': 'iqr', 'threshold': 9.})
        raw = {'parent_id': 'parent', 'overrides': {'features': {'cleaning': {}}}}
        _, resolved, accepted, _ = admitted(raw, records)
        self.assertEqual(resolved['cleaning'], records[0]['candidate']['cleaning'])
        self.assertEqual(accepted['cleaning']['threshold'], 9.)

    def test_duplicate_explicit_locations_reject_even_equal_or_null(self):
        for value in (None, {}, {'method': 'none'}, {'method': 'iqr'}, {'$delete': True}):
            for child in (False, True):
                recipe = {'features': {'cleaning': copy.deepcopy(value)}, 'cleaning': copy.deepcopy(value)}
                raw = {'parent_id': 'parent', 'overrides': recipe} if child else standalone(**recipe)
                with self.subTest(value=value, child=child), self.assertRaises(ValueError):
                    llm.normalize_cleaning_wire_proposal(raw)

    def test_mixed_child_envelope_and_other_aliases_remain_rejected(self):
        bad = [
            {'parent_id': 'parent', 'cleaning': {'method': 'iqr'},
                'overrides': {'features': {'cleaning': {'method': 'mad'}}}},
            {'parent_id': 'parent', 'overrides': {'params': {'cleaning': {'method': 'iqr'}}}},
            {'parent_id': 'parent', 'overrides': {'features': {'row_cleaning': {'method': 'iqr'}}}},
            {'parent_id': 'parent', 'overrides': {'features': {'nested': {'cleaning': {'method': 'iqr'}}}}},
            {'parent_id': 'parent', 'overrides': {'features': []}},
            {'parent_id': 'parent', 'overrides': None},
        ]
        for raw in bad:
            with self.subTest(raw=raw), self.assertRaises((ValueError, TypeError)):
                admitted(raw, history())

    def test_invalid_cleaning_values_still_fail_unchanged_validator(self):
        bad = [True, 1, 'iqr', [], {'method': 'unknown'}, {'method': 'iqr', 'unknown': 3},
            {'method': 'iqr', 'max_fraction': .2}, {'method': 'iqr', 'threshold': '3'},
            {'method': 'iqr', 'action': 'truncate'}, {'method': 'iqr', 'columns': ['x', 'x']},
            {'method': 'iqr', 'max_fraction': float('nan')}, {'method': 'none', 'threshold': 3},
            {'$delete': False}, {'$delete': True, 'method': 'iqr'}]
        for value in bad:
            for child in (False, True):
                raw = {'parent_id': 'parent', 'overrides': {'features': {'cleaning': value}}} if child else standalone(features={'cleaning': value})
                with self.subTest(value=value, child=child), self.assertRaises((ValueError, TypeError)):
                    admitted(raw, history())

    def test_standalone_delete_is_not_a_recipe(self):
        with self.assertRaises(ValueError): admitted(standalone(features={'cleaning': {'$delete': True}}))

    def test_prior_correct_forms_are_byte_and_behavior_stable(self):
        prior = parent_module()
        for raw, records in [(standalone(), []), (standalone(cleaning={'method': 'iqr'}), []),
                (standalone(cleaning=None), []),
                ({'parent_id': 'parent', 'overrides': {'cleaning': {'method': 'mad'}}}, history()),
                ({'parent_id': 'parent', 'overrides': {'cleaning': None}}, history({'method': 'iqr'}))]:
            canonical, resolved, accepted, operations = admitted(raw, records)
            self.assertEqual(canonical, raw); self.assertEqual(operations, [])
            self.assertEqual(accepted, prior.sanitize_candidate(resolve_recipe_override(raw, records)))
            self.assertEqual(llm.proposal_normalization_receipt(raw, resolved, accepted, proposal_index=0),
                prior.proposal_normalization_receipt(raw, resolved, accepted, proposal_index=0))

    def test_receipt_binds_raw_canonical_resolved_and_normalized_without_relabeling(self):
        raw = {'parent_id': 'parent', 'overrides': {'features': {'cleaning': {'method': 'iqr'}}}}
        canonical, resolved, accepted, operations = admitted(raw, history())
        request = {'call': 4, 'request_sha256': 'a' * 64}
        proof = llm.proposal_normalization_receipt(raw, resolved, accepted, proposal_index=1, request=request)
        project = lambda x: {k: x[k] for k in sorted(RECIPE_KEYS) if k in x}
        self.assertEqual(proof['raw_proposal_sha256'], digest(raw))
        self.assertNotEqual(digest(raw), digest(canonical))
        self.assertEqual(proof['resolved_recipe_sha256'], digest(project(resolved)))
        self.assertEqual(proof['normalized_recipe_sha256'], digest(project(accepted)))
        self.assertEqual(proof['wire_canonicalization'], {'schema_version': 1,
            'rule': 'nested_cleaning_to_recipe_v1', 'canonical_proposal_sha256': digest(canonical), 'operations': operations})
        self.assertEqual((proof['call'], proof['proposal_index'], proof['request_sha256']), (4, 1, 'a' * 64))

    def test_only_llm_changes_from_exact_57_file_parent(self):
        with zipfile.ZipFile(ARCHIVE) as z:
            self.assertEqual(len(z.namelist()), 57)
            self.assertEqual(set(z.namelist()), {p.name for p in (HERE / 'src').glob('*.py')})
            self.assertEqual([n for n in sorted(z.namelist()) if z.read(n) != (HERE / 'src' / n).read_bytes()], ['frankenml_llm.py'])

class CapturedProductionReplayTests(unittest.TestCase):
    def test_actual_failed_response_full_planner_accepts_only_with_new_projection(self):
        events = [json.loads(line) for line in (WORK / 'llm_events.jsonl').read_text().splitlines()]
        request = next(x for x in events if x['event'] == 'request' and x.get('call') == 4)
        payload = next(x['payload'] for x in events if x['event'] == 'request_context' and x.get('call') == 4)
        response = next(x for x in events if x['event'] == 'response' and x.get('call') == 4)
        raw = response['response']; parsed = llm._extract_json(raw)
        # Provenance uses compact canonical JSON; the old rejection event used
        # a distinct spaced serialization. Preserve both rather than relabel it.
        self.assertEqual(digest(parsed['candidates'][1]), 'ee1403faf1b0c0e3f38fcceb5270512bebaa8200f6714927b8d77f07737b966a')
        outcomes = []
        for module in (parent_module(), llm):
            with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
                planner = module.Planner(payload['task'], Path(directory), time.monotonic() + 10800,
                    loop='adaptive', enabled=False)
                with patch.object(planner, '_compact_payload', return_value=copy.deepcopy(payload)):
                    gen = planner._propose_steps(payload['profile'], payload['evidence'], [], 120,
                        {'max_new_candidates': 2})
                    next(gen); planner._last_successful_request = copy.deepcopy(request)
                    with self.assertRaises(StopIteration) as stop: gen.send(copy.deepcopy(parsed))
                    outcomes.append(stop.exception.value)
                self.assertEqual(planner.calls, 0)
        self.assertEqual(len(outcomes[0]), 1)
        self.assertEqual(len(outcomes[1]), 2)
        self.assertEqual(outcomes[0][0], outcomes[1][0])
        accepted = outcomes[1][1]; raw_proposal = parsed['candidates'][1]
        canonical, resolved, expected, operations = admitted(raw_proposal, payload['evidence'])
        self.assertEqual(accepted['effective_config'], effective_config(expected, task_type='regression', metric='rmse'))
        self.assertTrue(accepted['evidence_audit']['passed'])
        self.assertEqual(accepted['proposal_provenance']['raw_proposal_sha256'], digest(raw_proposal))
        self.assertEqual(accepted['proposal_provenance']['proposal_index'], 1)
        self.assertEqual(accepted['proposal_provenance']['request_sha256'], request['request_sha256'])
        self.assertEqual(accepted['proposal_provenance']['wire_canonicalization']['canonical_proposal_sha256'], digest(canonical))
        self.assertEqual(response['response'], raw)
        self.assertEqual(accepted['cleaning'], normalize_cleaning_config(raw_proposal['overrides']['features']['cleaning']))

if __name__ == '__main__': unittest.main(verbosity=2)
