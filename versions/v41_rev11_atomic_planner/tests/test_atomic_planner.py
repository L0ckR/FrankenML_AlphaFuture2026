"""Independent no-network/no-fit atomic planner and terminal failure contracts."""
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
from unittest.mock import AsyncMock, patch
import zipfile

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / 'src'))
import frankenml_llm as llm
from frankenml_context import RECIPE_KEYS
from frankenml_candidates import effective_config
from frankenml_llm_vocabulary import planner_response_examples

PARENT = ROOT / 'submissions/frankenml_solution_v41_rev10_cleaning_wire_candidate_flat.zip'
PARENT_SHA = '334ce36c1274bd3e0db149dbb1a565085b59ea9aa97ae67c25b5289f05aa0b6d'
WORK = ROOT / ('experiments/v41_rev5_three_hour_20261025/comparison_three_hour/runs/'
    's20261028/v41/original_regression/task/frankenml_runs/'
    '20261025T130235_b866444524fe461a80fcecc9ca8d9a2f')
TASK = {'task_type': 'regression', 'metric': 'rmse'}
ENV = {'OPENAI_API_KEY': 'offline-secret-sentinel', 'OPENAI_MODEL': 'mimo-v2.6-flash',
    'OPENAI_BASE_URL': 'https://opencode.ai/zen/go/v1', 'FRANKEN_LLM_WIRE_POLICY': 'fast_json'}
ROLES = ('planner', 'review', 'feature_coder', 'feature_code_repair', 'feature_hypothesis', 'repair')


def records():
    return [json.loads(line) for line in (WORK / 'llm_events.jsonl').read_text().splitlines()]


def previous_module():
    assert hashlib.sha256(PARENT.read_bytes()).hexdigest() == PARENT_SHA
    module = types.ModuleType('_atomic_parent_llm')
    module.__file__ = str(PARENT) + '/frankenml_llm.py'
    sys.modules[module.__name__] = module
    with zipfile.ZipFile(PARENT) as z:
        exec(compile(z.read('frankenml_llm.py'), module.__file__, 'exec'), module.__dict__)
    return module


def candidate(**extra):
    return {'family': 'lightgbm', 'params': {'n_estimators': 50}, 'features': {},
        'target_transform': 'none', 'class_weight_power': 0., 'parent_id': None,
        'hypothesis': 'A fixed, independently testable recipe.', **extra}


def event_rows(directory):
    return [json.loads(line) for line in (Path(directory) / 'llm_events.jsonl').read_text().splitlines()]


def planner(directory, module=llm, loop='adaptive', enabled=True):
    return module.Planner(TASK, Path(directory), time.monotonic() + 10800,
                          loop=loop, enabled=enabled)


class AtomicEnvelopeTests(unittest.TestCase):
    def test_cap_mapping_adaptive_and_legacy_including_zero_and_malformed(self):
        for loop in ('adaptive', 'legacy'):
            for requested, expected in ((0, 0), (-1, 0), (1, 1), (2, 1), (99, 1),
                    (False, 1), ('2', 1), (None, 1)):
                with self.subTest(loop=loop, requested=requested):
                    value = llm._planner_response_constraints({'budget': {'max_new_candidates': requested}}, loop=loop)
                    self.assertEqual(value['max_candidates'], expected)
                    self.assertEqual(value['max_research_actions'], 1)

    def test_legacy_and_adaptive_delivered_cap_agree_with_zero_admission(self):
        for loop in ('adaptive', 'legacy'):
            for requested in (0, 2):
                with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
                    p = planner(directory, loop=loop, enabled=False)
                    gen = p._propose_steps({'n_rows': 20, 'n_features': 2}, [], [], 120,
                        {'max_new_candidates': requested, 'remaining_builtin_recipes': []})
                    spec = next(gen); payload = json.loads(spec.payload_json)
                    self.assertEqual(payload['response_constraints']['max_candidates'], min(1, requested))
                    self.assertNotIn('at most 3', spec.system)
                    self.assertNotIn('at most 3', payload['request'])
                    with self.assertRaises(StopIteration) as done:
                        gen.send({'candidates': [candidate()]})
                    self.assertEqual(len(done.exception.value), min(1, requested))
                    self.assertEqual(p.calls, 0)

    def test_every_existing_complete_example_is_atomic(self):
        for task in ('regression', 'classification'):
            for toolkit in (False, True):
                for label, envelope in planner_response_examples(task, toolkit_enabled=toolkit).items():
                    with self.subTest(task=task, toolkit=toolkit, label=label):
                        values, actions = llm.validate_planner_envelope(envelope)
                        self.assertLessEqual(len(values), 1)
                        self.assertLessEqual(len(actions), 1)

    def test_nonobject_and_overcap_batches_rejected_entirely(self):
        bad = [{'candidates': [candidate(), candidate()]},
            {'candidates': [candidate(), 'hypothesis\':']},
            {'candidates': [None]}, {'candidates': [[candidate()]]},
            {'candidates': [True]}, {'research_actions': ['inspect_trial']},
            {'candidates': [candidate()], 'research_actions': [{'tool': 'inspect_trial'}]}]
        for value in bad:
            with self.subTest(value=value), self.assertRaises(ValueError):
                llm.validate_planner_envelope(value)
            self.assertFalse(llm._response_schema('planner', value))

    def test_overcap_full_production_generator_has_no_normalize_coder_or_tool_effect(self):
        payload = {'task': TASK, 'profile': {}, 'observed_facts': [],
            'response_constraints': {'max_candidates': 1}}
        first = candidate(feature_request='Create a row-wise feature from x.')
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            p = planner(directory, enabled=False)
            with patch.object(p, '_compact_payload', return_value=payload), \
                    patch.object(p, '_code_features_steps', side_effect=AssertionError('Coder must not run')), \
                    patch.object(llm, 'normalize_cleaning_wire_proposal', side_effect=AssertionError('No prefix may normalize')):
                gen = p._propose_steps({}, [], [], 120, {'max_new_candidates': 2})
                next(gen)
                with self.assertRaises(StopIteration) as done: gen.send({'candidates': [first, candidate()]})
            self.assertEqual(done.exception.value, [])
            self.assertEqual(p.pending_research_actions, [])
            events = event_rows(directory)
            self.assertEqual([e['reason'] for e in events if e['event'] == 'proposal_rejected'], ['planner_response_schema'])
            self.assertFalse(any(e['event'] in {'proposal_normalized', 'research_action_proposed', 'request'} for e in events))

    def test_captured_call4_stays_exactly_invalid_without_salvage(self):
        response = next(e for e in records() if e['event'] == 'response' and e.get('call') == 4)
        text = response['response_excerpt']
        self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), '40963a90f378f275451be31007267835cd16cffb68992a219ec8c1f0536b8fcf')
        parsed = llm._extract_json(text)
        with self.assertRaisesRegex(ValueError, 'Every candidate or research action must be a JSON object'):
            llm.validate_planner_envelope(parsed)
        self.assertEqual(len(parsed['candidates']), 3)
        self.assertNotIn('evidence_claims', parsed['candidates'][1])

    def test_healthy_single_candidate_preserves_effective_recipe_and_receipt(self):
        prior = previous_module()
        for raw in (candidate(), candidate(features={'cleaning': {'method': 'iqr'}})):
            outputs = []
            for module in (prior, llm):
                with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
                    p = planner(directory, module=module, enabled=False)
                    payload = {'task': TASK, 'profile': {}, 'observed_facts': [], 'response_constraints': {'max_candidates': 1}}
                    with patch.object(p, '_compact_payload', return_value=payload):
                        gen = p._propose_steps({}, [], [], 120, {'max_new_candidates': 1})
                        next(gen)
                        with self.assertRaises(StopIteration) as done: gen.send({'candidates': [copy.deepcopy(raw)]})
                        outputs.append(done.exception.value)
            self.assertEqual(len(outputs[0]), 1)
            self.assertEqual(outputs[0], outputs[1])

    def test_captured_numeric_feedback_catalogues_survive_new_payload_cap(self):
        captured = next(e['payload'] for e in records() if e['event'] == 'request_context' and e.get('call') == 4)
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            p = planner(directory, enabled=False)
            rebounded = p._bound_context_payload(copy.deepcopy(captured), 'planner')
            self.assertEqual(rebounded['response_constraints']['max_candidates'], 1)
            for key in ('evidence', 'observed_facts', 'measured_recipe_catalogue', 'experiment_ledger'):
                self.assertEqual(rebounded.get(key), captured.get(key), key)
            self.assertEqual(rebounded['budget'].get('remaining_builtin_recipes'), captured['budget'].get('remaining_builtin_recipes'))
            self.assertEqual(rebounded['budget'].get('context_omissions'), captured['budget'].get('context_omissions'))
            prior = previous_module()
            old = planner(directory, module=prior, enabled=False)._bound_context_payload(copy.deepcopy(captured), 'planner')
            # The saved wire already omits the optional pending catalogue with
            # a hash/count marker. Repacking must follow that same old contract;
            # absence is not evidence of an empty queue.
            for key in ('already_scheduled', 'already_scheduled_catalogue_state', 'already_scheduled_source_sha256'):
                self.assertEqual(rebounded['response_constraints'][key], old['response_constraints'][key])


class TerminalFailureTests(unittest.TestCase):
    def exercise_sdk(self, content, finish='stop', error=None):
        import httpx
        import openai
        sdk = openai.AsyncOpenAI
        bodies, constructors = [], []
        def handler(request):
            bodies.append(json.loads(request.content))
            if error is not None: raise error
            return httpx.Response(200, json={'id': 'offline', 'model': ENV['OPENAI_MODEL'],
                'choices': [{'message': {'role': 'assistant', 'content': content,
                    'reasoning_content': 'PRIVATE_REASONING_SENTINEL'}, 'finish_reason': finish}],
                'usage': {'prompt_tokens': 20, 'completion_tokens': 12}})
        def client(**kwargs):
            constructors.append(kwargs.copy())
            return sdk(**kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, ENV, clear=True), \
                patch.object(openai, 'AsyncOpenAI', side_effect=client):
            p = planner(directory)
            self.assertIsNone(p._chat('planner', {'task': TASK}, remaining_seconds=120))
            self.assertEqual(len(bodies), 1)
            initial = copy.deepcopy(p._terminal_request_failure)
            self.assertIsNotNone(initial)
            self.assertFalse(initial['automatic_retry'])
            for role in ROLES:
                self.assertEqual(p._call_block_reason(role), 'terminal_request_failure')
                self.assertIsNone(p._chat(role, {'task': TASK}, remaining_seconds=120))
            self.assertEqual(p._terminal_request_failure, initial)
            self.assertEqual(len(bodies), 1)
            self.assertEqual(p.calls, 1)
            events = event_rows(directory)
            requests = [e for e in events if e['event'] == 'request']
            responses = [e for e in events if e['event'] == 'response']
            outcomes = [e for e in events if e['event'] == 'request_outcome']
            self.assertEqual(len(requests), 1); self.assertEqual(requests[0]['retry'], 0)
            self.assertEqual(len(responses), 1); self.assertEqual(responses[0]['status'], 'error')
            self.assertEqual(len(outcomes), 1); self.assertEqual(outcomes[0]['status'], 'error')
            self.assertEqual(responses[0]['terminal_request_failure'], initial)
            self.assertEqual(p.summary()['terminal_request_failure'], initial)
            self.assertGreaterEqual(p.wall_seconds, 0)
            self.assertEqual(p.successful_calls, 0)
            self.assertNotIn(ENV['OPENAI_API_KEY'], json.dumps(events))
            self.assertNotIn('PRIVATE_REASONING_SENTINEL', json.dumps(events))
            self.assertTrue(all(c['max_retries'] == 0 for c in constructors))
            return responses[0], outcomes[0]

    def test_captured_malformed_envelope_one_physical_request_no_recovery_call(self):
        text = next(e['response_excerpt'] for e in records() if e['event'] == 'response' and e.get('call') == 4)
        response, outcome = self.exercise_sdk(text)
        self.assertEqual(response['error'], 'Every candidate or research action must be a JSON object')
        self.assertEqual(response['recovery_kind'], 'schema')
        self.assertTrue(outcome['response_received'])

    def test_two_complete_candidates_cannot_dispatch_a_prefix(self):
        response, _ = self.exercise_sdk(json.dumps({'candidates': [candidate(), candidate()]}))
        self.assertIn('at most one complete candidate', response['error'])

    def test_invalid_json_latches_before_second_request(self):
        response, _ = self.exercise_sdk('{')
        self.assertIn('Invalid complete JSON', response['error'])

    def test_length_with_valid_json_still_latches_original_error(self):
        response, _ = self.exercise_sdk('{"candidates":[]}', finish='length')
        self.assertIn('truncated proposals are not executable', response['error'])

    def test_sdk_timeout_has_one_physical_attempt_and_no_later_role_calls(self):
        import httpx
        response, outcome = self.exercise_sdk('', error=httpx.ReadTimeout('Offline controlled timeout'))
        self.assertIn('Timeout', response['exception_type'])
        self.assertFalse(outcome['response_received'])

    def test_builtin_timeout_exception_latches_without_overwriting_failure(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, ENV, clear=True):
            p = planner(directory)
            with patch.object(p, '_sdk_chat', new=AsyncMock(side_effect=TimeoutError('Controlled total deadline'))) as transport:
                self.assertIsNone(p._chat('planner', {'task': TASK}, remaining_seconds=120))
                self.assertIsNone(p._chat('review', {'task': TASK}, remaining_seconds=120))
            self.assertEqual(transport.await_count, 1)
            events = event_rows(directory)
            response = next(e for e in events if e['event'] == 'response')
            self.assertEqual(response['exception_type'], 'TimeoutError')
            self.assertEqual(response['error'], 'Controlled total deadline')
            self.assertEqual(len([e for e in events if e['event'] == 'request_outcome']), 1)

    def test_success_does_not_latch_and_later_feedback_call_still_allowed(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, ENV, clear=True):
            p = planner(directory)
            reply = {'choices': [{'message': {'content': '{"candidates":[]}'}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 20, 'completion_tokens': 12}}
            with patch.object(p, '_sdk_chat', new=AsyncMock(return_value=reply)) as transport:
                self.assertEqual(p._chat('planner', {'task': TASK}, remaining_seconds=120), {'candidates': []})
                self.assertEqual(p._chat('planner', {'task': TASK}, remaining_seconds=120), {'candidates': []})
            self.assertEqual(transport.await_count, 2)
            self.assertIsNone(p._terminal_request_failure)
            self.assertEqual(p.successful_calls, 2)
            self.assertEqual(p.completion_tokens, 24)
            self.assertEqual(p.prompt_tokens, 40)

    def test_only_llm_differs_from_exact_parent_execution_modules_unchanged(self):
        with zipfile.ZipFile(PARENT) as archive:
            self.assertEqual(set(archive.namelist()), {p.name for p in (HERE / 'src').glob('*.py')})
            self.assertEqual([name for name in sorted(archive.namelist())
                if archive.read(name) != (HERE / 'src' / name).read_bytes()], ['frankenml_llm.py'])


if __name__ == '__main__': unittest.main(verbosity=2)
