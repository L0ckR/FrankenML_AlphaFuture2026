"""Lossless child decision metadata projection; offline, no API or fit."""
import copy
import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, patch

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / 'src'))
import frankenml_llm as llm
import frankenml_fitted_transforms as transforms
from frankenml_context import RECIPE_KEYS, resolve_recipe_override

spec = importlib.util.spec_from_file_location('metadata_parent_llm', ROOT / 'versions/v41_rev15_inactive_slot_wire/src/frankenml_llm.py')
prior = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = prior
spec.loader.exec_module(prior)
ENV = {'OPENAI_API_KEY': 'OFFLINE_ONLY', 'OPENAI_MODEL': 'mimo-v2.6-flash',
       'OPENAI_BASE_URL': 'https://opencode.ai/inference/go/openai/v1',
       'FRANKEN_LLM_WIRE_POLICY': 'fast_json', 'FRANKEN_LLM_TOOLKIT': '1', 'FRANKEN_BUDGET_MODE': 'time'}
LOG = ROOT / 'experiments/v41_rev10_three_hour_20261025/comparison_three_hour/runs/s20261028/v41/original_regression/task/frankenml_runs/20261025T191945_ffbc21f512b94999a65ed5c1dfabee65/llm_events.jsonl'
LOG_SHA = 'd79446c33cfec72c60cdb987c63e788edef6c8871050b12206a4941697142766'
HISTORY_SHA = 'e95349d3abd264ce929ae78d6de321e2a1504c54215076bfacabdd1f9d040193'


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def captured():
    assert hashlib.sha256(LOG.read_bytes()).hexdigest() == LOG_SHA
    assert hashlib.sha256((LOG.parent / 'trials.json').read_bytes()).hexdigest() == HISTORY_SHA
    rows = [json.loads(line) for line in LOG.read_text().splitlines()]
    response = next(row for row in rows if row.get('event') == 'response' and row.get('call') == 5)
    payload = next(row['payload'] for row in rows if row.get('event') == 'request_context' and row.get('call') == 5)
    return response, llm._extract_json(response['response']), payload, json.loads((LOG.parent / 'trials.json').read_text())


def child(raw):
    values, _ = llm.validate_planner_envelope(raw)
    return values[0]


def envelope(value):
    return {'candidates': [value]}


def reply(raw, original_text=None):
    return {'choices': [{'message': {'content': original_text if original_text is not None else json.dumps(raw)}, 'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 20, 'completion_tokens': 100}}


class ChildMetadataTests(unittest.TestCase):
    def setUp(self):
        for guard in (patch.dict(os.environ, ENV, clear=True),
                      patch.object(socket.socket, 'connect', side_effect=AssertionError('No network')),
                      patch.object(transforms.FittedTransforms, 'fit', side_effect=AssertionError('No fit'))):
            guard.start()
            self.addCleanup(guard.stop)

    def production(self, raw, directory, *, module=llm, history=None, original_text=None):
        _, _, payload, measured = captured()
        if history is not None:
            measured = history
        p = module.Planner(payload['task'], Path(directory), time.monotonic() + 10800, enabled=True, loop='adaptive')
        p.calls = 4
        sdk = AsyncMock(return_value=reply(raw, original_text))
        with patch.object(p, '_compact_payload', return_value=copy.deepcopy(payload)), patch.object(p, '_sdk_chat', new=sdk):
            candidates = p.propose({}, measured, measured, 120, {'max_new_candidates': 1}, evidence_key='offline-exact-call5')
        self.assertEqual(sdk.await_count, 1)
        events = [json.loads(line) for line in (Path(directory) / 'llm_events.jsonl').read_text().splitlines()]
        return p, candidates, events

    def assert_latched(self, p):
        self.assertIsNotNone(p._terminal_admission_failure)
        with patch.object(p, '_sdk_chat', new=AsyncMock(side_effect=AssertionError('No retry'))):
            for role in ('planner', 'review', 'feature_coder', 'feature_code_repair', 'feature_hypothesis', 'repair'):
                self.assertIsNone(p._chat(role, {'task': p.task}, remaining_seconds=120))
        self.assertEqual(p.calls, 5)

    def test_exact_incident_old_production_fails_new_admission_passes(self):
        response, raw, _, history = captured()
        original = child(raw)
        with self.assertRaisesRegex(ValueError, 'Overrides contain unsupported keys'):
            resolve_recipe_override(original, history)
        with tempfile.TemporaryDirectory() as olddir:
            p, candidates, events = self.production(raw, olddir, module=prior, original_text=response['response'])
            self.assertEqual(candidates, [])
            self.assert_latched(p)
            reject = next(e for e in events if e['event'] == 'proposal_rejected')
            self.assertIn('Overrides contain unsupported keys', reject['error'])
        with tempfile.TemporaryDirectory() as newdir:
            p, candidates, events = self.production(raw, newdir, original_text=response['response'])
            self.assertEqual(len(candidates), 1)
            accepted = candidates[0]
            self.assertIsNone(p._terminal_admission_failure)
            self.assertTrue(accepted['evidence_audit']['passed'])
            self.assertEqual(accepted['parent_id'], original['parent_id'])
            self.assertEqual(accepted['family'], 'lightgbm')
            self.assertTrue(accepted['features']['temporal_history']['include_target_trend'])
            self.assertEqual(accepted['evidence_claims'], original['overrides']['evidence_claims'])
            self.assertEqual(accepted['hypothesis'], original['overrides']['hypothesis'])
            self.assertEqual(accepted['column_validation'], {'status': 'deferred', 'reason': 'requires_actual_temporal_representation'})
            recorded = next(e for e in events if e['event'] == 'response')
            self.assertEqual(recorded['status'], 'ok')
            self.assertEqual(recorded['response'], response['response'])
            self.assertEqual(recorded['planner_envelope'], prior.planner_envelope_receipt(raw))

    def test_projection_is_literal_idempotent_ordered_and_does_not_mutate(self):
        _, raw, _, _ = captured()
        original = child(raw)
        for fields in (('hypothesis',), ('evidence_claims',), ('hypothesis', 'evidence_claims')):
            for order in itertools.permutations(fields):
                value = copy.deepcopy(original)
                for field in ('hypothesis', 'evidence_claims'):
                    literal = value['overrides'].pop(field)
                    value[field] = literal
                for field in order:
                    value['overrides'][field] = value.pop(field)
                before = copy.deepcopy(value)
                projected, operations = llm.normalize_child_metadata_wire_proposal(value)
                self.assertEqual(value, before)
                self.assertEqual([op['destination_path'] for op in operations], [f for f in ('hypothesis', 'evidence_claims') if f in fields])
                for field in fields:
                    self.assertEqual(projected[field], value['overrides'][field])
                    self.assertNotIn(field, projected['overrides'])
                self.assertEqual(llm.normalize_child_metadata_wire_proposal(projected), (projected, []))
                self.assertEqual(projected['overrides']['features'], value['overrides']['features'])

    def test_receipt_binds_original_intermediate_and_executable_recipe(self):
        _, raw, _, history = captured()
        original = child(raw)
        intermediate, operations = llm.normalize_child_metadata_wire_proposal(original)
        resolved = resolve_recipe_override(intermediate, history)
        accepted = llm.sanitize_candidate(resolved)
        receipt = llm.proposal_normalization_receipt(original, resolved, accepted, proposal_index=0, request={'call': 5, 'request_sha256': 'fixed'})
        self.assertEqual(receipt['raw_proposal_sha256'], digest(original))
        self.assertEqual(receipt['child_metadata_canonicalization'], {
            'schema_version': 1, 'rule': 'child_metadata_to_siblings_v1',
            'raw_proposal_sha256': digest(original), 'canonical_proposal_sha256': digest(intermediate), 'operations': operations})
        self.assertEqual(receipt['resolved_recipe_sha256'], digest({key: resolved[key] for key in sorted(RECIPE_KEYS) if key in resolved}))
        self.assertNotIn('wire_canonicalization', receipt)
        canonical_receipt = prior.proposal_normalization_receipt(intermediate, resolved, accepted, proposal_index=0, request={'call': 5, 'request_sha256': 'fixed'})
        canonical_receipt['raw_proposal_sha256'] = digest(original)
        canonical_receipt['child_metadata_canonicalization'] = receipt['child_metadata_canonicalization']
        self.assertEqual(receipt, canonical_receipt)

    def test_composition_with_nested_cleaning_inheritance_and_defaults(self):
        _, raw, _, history = captured()
        original = child(raw)
        original['overrides']['features']['cleaning'] = {'method': 'iqr', 'columns': ['floor_area']}
        before = copy.deepcopy(original)
        intermediate, metadata_ops = llm.normalize_child_metadata_wire_proposal(original)
        canonical, cleaning_ops = llm.normalize_cleaning_wire_proposal(intermediate)
        resolved = resolve_recipe_override(canonical, history)
        accepted = llm.sanitize_candidate(resolved)
        receipt = llm.proposal_normalization_receipt(original, resolved, accepted, proposal_index=0)
        self.assertEqual(original, before)
        self.assertEqual(receipt['child_metadata_canonicalization']['canonical_proposal_sha256'], digest(intermediate))
        self.assertEqual(receipt['child_metadata_canonicalization']['operations'], metadata_ops)
        self.assertEqual(receipt['wire_canonicalization'], {
            'schema_version': 1, 'rule': 'nested_cleaning_to_recipe_v1',
            'canonical_proposal_sha256': digest(canonical), 'operations': cleaning_ops})
        self.assertNotIn('cleaning', canonical['overrides']['features'])
        self.assertEqual(canonical['overrides']['cleaning'], before['overrides']['features']['cleaning'])
        self.assertEqual(accepted['cleaning']['method'], 'iqr')
        self.assertIn('threshold', accepted['cleaning'])
        with tempfile.TemporaryDirectory() as directory:
            p, candidates, _ = self.production(envelope(original), directory)
            self.assertEqual(len(candidates), 1)
            self.assertIsNone(p._terminal_admission_failure)
            self.assertEqual(candidates[0]['proposal_provenance']['child_metadata_canonicalization'], receipt['child_metadata_canonicalization'])
            self.assertEqual(candidates[0]['proposal_provenance']['wire_canonicalization'], receipt['wire_canonicalization'])

    def test_old_forms_keep_receipts_byte_identical_including_cleaning(self):
        _, raw, _, history = captured()
        canonical, _ = llm.normalize_child_metadata_wire_proposal(child(raw))
        standalone = {'family': 'lightgbm', 'params': {'n_estimators': 10}, 'features': {},
                      'target_transform': 'none', 'class_weight_power': 0.0, 'parent_id': None,
                      'hypothesis': 'An unchanged standalone format.', 'evidence_claims': []}
        for shape in (canonical, standalone):
            for cleaning in (False, True):
                original = copy.deepcopy(shape)
                if cleaning:
                    target = original.get('overrides', original)
                    target.setdefault('features', {})['cleaning'] = {'method': 'iqr', 'columns': ['floor_area']}
                projected, operations = llm.normalize_child_metadata_wire_proposal(original)
                self.assertEqual(projected, original)
                self.assertEqual(operations, [])
                cleaned, _ = llm.normalize_cleaning_wire_proposal(original)
                resolved = resolve_recipe_override(cleaned, history)
                accepted = llm.sanitize_candidate(resolved)
                a = llm.proposal_normalization_receipt(original, resolved, accepted, proposal_index=1)
                b = prior.proposal_normalization_receipt(original, resolved, accepted, proposal_index=1)
                self.assertEqual(json.dumps(a, separators=(',', ':')), json.dumps(b, separators=(',', ':')))
                self.assertNotIn('child_metadata_canonicalization', a)

    def test_duplicate_sibling_locations_reject_even_identical_or_null(self):
        _, raw, _, _ = captured()
        for field in ('hypothesis', 'evidence_claims'):
            for top in ('identical', None, 'conflict'):
                value = child(copy.deepcopy(raw))
                value[field] = copy.deepcopy(value['overrides'][field]) if top == 'identical' else top
                with self.subTest(field=field, top=top), self.assertRaisesRegex(ValueError, 'two explicit locations'):
                    llm.normalize_child_metadata_wire_proposal(value)
                with tempfile.TemporaryDirectory() as directory:
                    p, candidates, _ = self.production(envelope(value), directory)
                    self.assertEqual(candidates, [])
                    self.assert_latched(p)

    def test_invalid_nested_types_and_claims_cannot_be_rescued(self):
        _, raw, _, _ = captured()
        mutations = [('hypothesis', None), ('hypothesis', []), ('hypothesis', {}), ('hypothesis', 1),
                     ('evidence_claims', None), ('evidence_claims', {}), ('evidence_claims', 'claims'),
                     ('evidence_claims', [None]), ('evidence_claims', [{'fact_id': 'invented', 'value': 1}]),
                     ('evidence_claims', [])]
        for field, literal in mutations:
            value = child(copy.deepcopy(raw)); value['overrides'][field] = literal
            with self.subTest(field=field, literal=literal), tempfile.TemporaryDirectory() as directory:
                p, candidates, _ = self.production(envelope(value), directory)
                self.assertEqual(candidates, [])
                self.assert_latched(p)

    def test_wrong_numeric_citation_remains_fatal_after_projection(self):
        _, raw, _, _ = captured()
        value = child(raw)
        value['overrides']['evidence_claims'][0]['value'] += 1
        with tempfile.TemporaryDirectory() as directory:
            p, candidates, events = self.production(envelope(value), directory)
            self.assertEqual(candidates, [])
            self.assertEqual(p._terminal_admission_failure['reason'], 'ungrounded_evidence')
            self.assert_latched(p)
            self.assertFalse(any(e['event'] == 'proposal_normalized' for e in events))

    def test_control_unknowns_wrong_parent_and_mixed_recipe_still_fail(self):
        _, raw, _, history = captured()
        for case in ('unknown_override', 'family_override', 'top_family_change', 'top_params', 'unknown_feature',
                     'unknown_top', 'no_parent', 'unknown_parent', 'failed_parent', 'nested_deeper', 'reference_in_override'):
            value = child(copy.deepcopy(raw)); measured = copy.deepcopy(history)
            if case == 'unknown_override': value['overrides']['mystery'] = 1
            if case == 'family_override': value['overrides']['family'] = 'catboost'
            if case == 'top_family_change': value['family'] = 'catboost'
            if case == 'top_params': value['params'] = {}
            if case == 'unknown_feature': value['overrides']['features']['invented_transform'] = True
            if case == 'unknown_top': value['unknown_top'] = 1
            if case == 'no_parent': value['parent_id'] = None
            if case == 'unknown_parent': value['parent_id'] = 'not_measured'
            if case == 'failed_parent':
                for row in measured:
                    if row['trial_id'] == value['parent_id']: row['status'] = 'error'
            if case == 'nested_deeper':
                for field in ('hypothesis', 'evidence_claims'):
                    value['overrides']['features'][field] = value['overrides'].pop(field)
            if case == 'reference_in_override': value['overrides']['reference_ids'] = [value['parent_id']]
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                p, candidates, _ = self.production(envelope(value), directory, history=measured)
                self.assertEqual(candidates, [])
                self.assert_latched(p)

    def test_cleaning_conflicts_remain_rejected_after_metadata_projection(self):
        _, raw, _, _ = captured()
        value = child(raw)
        cleaning = {'method': 'iqr'}
        value['overrides']['cleaning'] = cleaning
        value['overrides']['features']['cleaning'] = copy.deepcopy(cleaning)
        with tempfile.TemporaryDirectory() as directory:
            p, candidates, events = self.production(envelope(value), directory)
            self.assertEqual(candidates, [])
            self.assert_latched(p)
            rejection = next(event for event in events if event['event'] == 'proposal_rejected')
            self.assertIn('two explicit locations', rejection['error'])
            self.assertEqual(p._terminal_admission_failure['error_sha256'], hashlib.sha256(rejection['error'].encode()).hexdigest())

    def test_prompt_typed_map_only_adds_placement_guidance(self):
        _, _, payload, _ = captured()
        old = prior._planner_response_constraints(payload, loop='adaptive')
        new = llm._planner_response_constraints(payload, loop='adaptive')
        added = new.pop('child_decision_fields')
        # Rev17 adds no-action guidance; rev18 shortens only redundant navigation
        # text to retain the original prompt budget. Typed controls stay exact.
        self.assertEqual(new.pop('no_action_response'), {'candidates': []})
        self.assertIn('current evidence', new.pop('no_action_semantics'))
        for key in ('preferred_container', 'inactive_root_policy'):
            new[key] = old[key]
        descriptions={'candidate_item_type':'object only',
            'already_scheduled_scope':'Queued exclusions incl defaults; authoritative budget.',
            'already_measured_role':'Trained exclusions; omission is unknown.',
            'pending_builtin_role':'Already queued.'}
        for key,value in descriptions.items():
            self.assertEqual(new[key],value)
            new[key]=old[key]
        # Rev19 changes only this guidance and the independently checked
        # candidates source pin; typed transform controls remain identical.
        self.assertEqual(new['feature_controls']['role'], 'X-column controls; task.target is label-only, never a fitted group input.')
        new['feature_controls']['role'] = old['feature_controls']['role']
        self.assertEqual(new['feature_controls']['validator_source_sha256']['frankenml_candidates.py'],
            hashlib.sha256((HERE/'src/frankenml_candidates.py').read_bytes()).hexdigest())
        new['feature_controls']['validator_source_sha256']['frankenml_candidates.py'] = old['feature_controls']['validator_source_sha256']['frankenml_candidates.py']
        self.assertEqual(old, new)
        self.assertEqual(added['hypothesis']['location'], 'candidate.hypothesis')
        self.assertEqual(added['evidence_claims']['location'], 'candidate.evidence_claims')
        self.assertEqual(added['overrides']['type'], 'recipe-control object only')
        self.assertLess(len(json.dumps(added)), 550)


if __name__ == '__main__':
    unittest.main(verbosity=2)
