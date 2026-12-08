"""Exact null/null incident; offline transport replay, never API or training."""
import ast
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
import zipfile
from unittest.mock import AsyncMock, patch

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / 'src'))
import frankenml_llm as llm
import frankenml_fitted_transforms as transforms
spec = importlib.util.spec_from_file_location('empty_parent_llm', ROOT / 'versions/v41_rev16_child_metadata_wire/src/frankenml_llm.py')
prior = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = prior
spec.loader.exec_module(prior)
ENV = {'OPENAI_API_KEY': 'OFFLINE_ONLY', 'OPENAI_MODEL': 'mimo-v2.6-flash',
       'OPENAI_BASE_URL': 'https://opencode.ai/inference/go/openai/v1',
       'FRANKEN_LLM_WIRE_POLICY': 'fast_json', 'FRANKEN_LLM_TOOLKIT': '1', 'FRANKEN_BUDGET_MODE': 'time'}
LOG = ROOT / 'experiments/v41_rev11_three_hour_20261025/comparison_three_hour/runs/s20261028/v41/original_regression/task/frankenml_runs/20261025T204653_3baaeb39b4a8462f969728219b26b333/llm_events.jsonl'
LOG_SHA = 'd252093d44d88d02e7e435aeffda107561121ff0be1ffc60d6c7da8c0f0975b7'


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def captured():
    assert hashlib.sha256(LOG.read_bytes()).hexdigest() == LOG_SHA
    rows = [json.loads(line) for line in LOG.read_text().splitlines()]
    response = next(row for row in rows if row.get('event') == 'response' and row.get('call') == 10)
    payload = next(row['payload'] for row in rows if row.get('event') == 'request_context' and row.get('call') == 10)
    return rows, response, llm._extract_json(response['response_excerpt']), payload


def reply(raw, finish='stop'):
    return {'choices': [{'message': {'content': raw if isinstance(raw, str) else json.dumps(raw)}, 'finish_reason': finish}],
            'usage': {'prompt_tokens': 20, 'completion_tokens': 100}}


class EmptyDecisionTests(unittest.TestCase):
    def setUp(self):
        for guard in (patch.dict(os.environ, ENV, clear=True),
                      patch.object(socket.socket, 'connect', side_effect=AssertionError('No network')),
                      patch.object(transforms.FittedTransforms, 'fit', side_effect=AssertionError('No fit'))):
            guard.start()
            self.addCleanup(guard.stop)

    def production(self, raw, directory, *, module=llm, finish='stop'):
        _, _, _, payload = captured()
        p = module.Planner(payload['task'], Path(directory), time.monotonic() + 10800, enabled=True, loop='adaptive')
        p.calls = 9
        sdk = AsyncMock(return_value=reply(raw, finish))
        with patch.object(p, '_compact_payload', return_value=copy.deepcopy(payload)), patch.object(p, '_sdk_chat', new=sdk):
            candidates = p.propose({}, [], [], 120, {'max_new_candidates': 1}, evidence_key='18:3')
        self.assertEqual(sdk.await_count, 1)
        events = [json.loads(line) for line in (Path(directory) / 'llm_events.jsonl').read_text().splitlines()]
        return p, candidates, events

    def test_exact_old_failure_preserved_and_new_empty_decision(self):
        rows, response, raw, _ = captured()
        self.assertEqual(raw, {'candidates': None, 'research_actions': None})
        self.assertEqual(response['status'], 'error')
        self.assertIn('exactly one active complete decision', response['error'])
        self.assertEqual([r['call'] for r in rows if r.get('event') == 'request'], list(range(1, 11)))
        with self.assertRaises(ValueError): prior.validate_planner_envelope(raw)
        self.assertEqual(llm.validate_planner_envelope(raw), ([], []))
        with tempfile.TemporaryDirectory() as old_dir, tempfile.TemporaryDirectory() as new_dir:
            old, _, _ = self.production(raw, old_dir, module=prior)
            new, candidates, events = self.production(raw, new_dir)
            self.assertIsNotNone(old._terminal_request_failure)
            self.assertIsNone(new._terminal_request_failure)
            self.assertIsNone(new._terminal_admission_failure)
            self.assertEqual(candidates, [])
            self.assertEqual(new.pending_research_actions, [])
            self.assertEqual(new.planning_attempt_status()['status'], 'empty')
            self.assertFalse(new.planning_attempt_status()['retry_allowed'])
            self.assertFalse(any(row['event'] in {'proposal_normalized', 'research_action_proposed'} for row in events))
            logged = next(row for row in events if row['event'] == 'response')
            self.assertEqual(logged['status'], 'ok')
            self.assertEqual(json.loads(logged['response']), raw)
            self.assertEqual(logged['planner_envelope'], llm.planner_envelope_receipt(raw))

    def test_two_null_receipt_exact_order_hashes_and_no_mutation(self):
        for keys in itertools.permutations(('candidates', 'research_actions')):
            raw = {key: None for key in keys}
            before = copy.deepcopy(raw)
            receipt = llm.planner_envelope_receipt(raw)
            self.assertEqual(receipt, {'schema_version': 3, 'rule': 'two_inactive_roots_to_empty_decision_v1',
                'raw_envelope_sha256': digest(raw),
                'canonical_envelope_sha256': digest({key: [] for key in keys}),
                'operations': [{'path': key, 'rule': 'explicit_null_no_action_to_empty_array_v1',
                    'source_value_sha256': digest(None), 'target_value_sha256': digest([])} for key in keys]})
            self.assertEqual(raw, before)
            self.assertNotEqual(receipt['raw_envelope_sha256'], receipt['canonical_envelope_sha256'])

    def test_cartesian_envelopes_only_one_exact_new_shape_is_admitted(self):
        values = (None, [], {}, False, True, 0, '', {'x': None}, [{'x': None}], [None], [{}], [{}, {}])
        new_shapes = []
        for first, second in itertools.product(values, values):
            raw = {'candidates': copy.deepcopy(first), 'research_actions': copy.deepcopy(second)}
            try:
                expected = prior.validate_planner_envelope(raw)
            except ValueError:
                if first is None and second is None:
                    self.assertEqual(llm.validate_planner_envelope(raw), ([], []))
                    new_shapes.append(raw)
                else:
                    with self.subTest(raw=raw), self.assertRaises(ValueError): llm.validate_planner_envelope(raw)
            else:
                self.assertEqual(llm.validate_planner_envelope(raw), expected)
                self.assertEqual(json.dumps(llm.planner_envelope_receipt(raw), separators=(',', ':')),
                                 json.dumps(prior.planner_envelope_receipt(raw), separators=(',', ':')))
        self.assertEqual(new_shapes, [{'candidates': None, 'research_actions': None}])

    def test_single_missing_unknown_and_partial_null_never_become_empty(self):
        cases = [{}, {'candidates': None}, {'research_actions': None},
                 {'candidates': None, 'research_actions': None, 'reason': 'stop'},
                 {'candidates': None, 'research_actions': []}, {'candidates': [], 'research_actions': None},
                 {'candidates': None, 'research_actions': {}}, {'candidates': {}, 'research_actions': None}]
        for raw in cases:
            with self.subTest(raw=raw), self.assertRaises(ValueError): llm.planner_envelope_receipt(raw)

    def test_invalid_wire_and_truncation_remain_fatal_no_retry(self):
        cases = [('{"candidates":null,"research_actions":', 'stop'),
                 ('{"candidates":null,"research_actions":null} extra', 'stop'),
                 ('{"candidates":null,"research_actions":null,"candidates":[]}', 'stop'),
                 ('{"candidates":null,"research_actions":null}', 'length'),
                 ('{"candidates":null}', 'stop')]
        for text, finish in cases:
            with self.subTest(text=text, finish=finish), tempfile.TemporaryDirectory() as directory:
                p, candidates, events = self.production(text, directory, finish=finish)
                self.assertEqual(candidates, [])
                self.assertIsNotNone(p._terminal_request_failure)
                self.assertFalse(any(row['event'] == 'proposal_normalized' for row in events))
                with patch.object(p, '_sdk_chat', new=AsyncMock(side_effect=AssertionError('No retry'))):
                    self.assertIsNone(p._chat('planner', {'task': p.task}, remaining_seconds=120))
                self.assertEqual(p.calls, 10)

    def test_empty_consumes_only_current_evidence_and_never_invents_evidence(self):
        _, _, raw, payload = captured()
        with tempfile.TemporaryDirectory() as directory:
            p, _, _ = self.production(raw, directory)
            self.assertFalse(p.planning_attempt_status()['new_evidence_created'])
            with patch.object(p, '_run_role_sync', side_effect=AssertionError('No same-evidence role')):
                self.assertEqual(p.propose({}, [], [], 120, evidence_key='18:3'), [])
            self.assertEqual(p.planning_attempt_status()['stop_reason'], 'unchanged_evidence_already_decided')
            # Stub only the new role boundary. A new key permits a new decision;
            # this test performs no HTTP/model/training or invented observation.
            def observed_new_role(*args, **kwargs):
                p._last_successful_request = {'call': p.calls, 'request_sha256': 'offline-stub'}
                return []
            with patch.object(p, '_run_role_sync', side_effect=observed_new_role) as role:
                self.assertEqual(p.propose({}, [], [], 120, evidence_key='19:3'), [])
                self.assertEqual(role.call_count, 1)
            self.assertEqual(p.planning_attempt_status()['attempts_for_evidence'], 1)
            self.assertFalse(p.planning_attempt_status()['new_evidence_created'])

    def test_historical_empty_did_not_stop_engine_and_new_measurement_preceded_next_call(self):
        rows, _, _, _ = captured()
        empty = next(row for row in rows if row.get('event') == 'planning_attempt' and row.get('call_end') == 8)
        later = next(row for row in rows if row.get('event') == 'planning_attempt' and row.get('call_end') == 9)
        response8 = next(row for row in rows if row.get('event') == 'response' and row.get('call') == 8)
        self.assertEqual(json.loads(response8['response']), {'candidates': []})
        self.assertEqual(empty['status'], 'empty')
        self.assertFalse(empty['retry_allowed'])
        self.assertEqual(empty['evidence_key'], '14:2')
        self.assertEqual(later['evidence_key'], '17:2')
        self.assertEqual(later['status'], 'accepted')
        payload9 = next(row['payload'] for row in rows if row.get('event') == 'request_context' and row.get('call') == 9)
        fact = next(fact for fact in payload9['observed_facts'] if fact['fact_id'] == 't016_8d4dfac9:score')
        trials = json.loads((LOG.parent / 'trials.json').read_text())
        measured = next(row for row in trials if row['trial_id'] == 't016_8d4dfac9')
        trained_child = next(row for row in trials if row['trial_id'] == 't017_52d096ca')
        self.assertEqual(fact['value'], measured['score'])
        self.assertTrue(measured['training_completed'])
        self.assertTrue(trained_child['training_completed'])
        self.assertEqual(trained_child['candidate']['parent_id'], measured['trial_id'])
        self.assertTrue(trained_child['candidate']['features']['missing_indicators'])

    def test_compacted_prompt_retains_preferred_no_action_and_constraints(self):
        _, _, _, payload = captured()
        original = copy.deepcopy(payload)
        with tempfile.TemporaryDirectory() as directory:
            p = llm.Planner(payload['task'], Path(directory), time.monotonic() + 10800, enabled=False, loop='adaptive')
            packed = p._bound_context_payload(payload, 'planner')
            self.assertEqual(packed['response_constraints']['no_action_response'], {'candidates': []})
            self.assertIn('zero or one', packed['request'])
            self.assertIn('{"candidates":[]}', packed['request'])
            self.assertIn('new measured evidence', packed['response_constraints']['no_action_semantics'].lower())
            self.assertIn('does not cancel queued work', p._system('planner'))
            self.assertEqual(payload, original)

    def test_nonplanner_schemas_and_old_empty_receipts_identical(self):
        for raw in ({'candidates': []}, {'research_actions': []}, {'candidates': [], 'research_actions': []}):
            self.assertEqual(llm.planner_envelope_receipt(raw), prior.planner_envelope_receipt(raw))
        for role in ('review', 'feature_coder', 'feature_code_repair', 'feature_hypothesis', 'repair'):
            raw = {'candidates': None, 'research_actions': None}
            self.assertEqual(llm._response_schema(role, raw), prior._response_schema(role, raw))

    def test_engine_constructor_and_other55_modules_unchanged(self):
        parent = ROOT / 'submissions/frankenml_solution_v41_rev16_child_metadata_wire_candidate_flat.zip'
        self.assertEqual(hashlib.sha256(parent.read_bytes()).hexdigest(), 'ee64e493c9cc00bfccb29ca74badca07e2d0ecbbf604361b796bde42dfab5b0d')
        with zipfile.ZipFile(parent) as archive:
            self.assertEqual(set(archive.namelist()), {path.name for path in (HERE / 'src').glob('*.py')})
            self.assertEqual([name for name in sorted(archive.namelist()) if archive.read(name) != (HERE / 'src' / name).read_bytes()], ['frankenml_candidates.py', 'frankenml_llm.py', 'frankenml_supervised_features.py'])
            old_text = archive.read('frankenml_llm.py').decode()
            old_text = old_text.replace('or candidates:[] to stop.', 'or candidates:[] for no new action on current evidence.')
            old = ast.parse(old_text)
            new = ast.parse((HERE / 'src/frankenml_llm.py').read_text())
            def method(tree, name):
                cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'Planner')
                return ast.dump(next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name))
            for name in ('__init__', 'propose', '_propose_steps', 'planning_attempt_status'):
                self.assertEqual(method(old, name), method(new, name))


if __name__ == '__main__': unittest.main(verbosity=2)
