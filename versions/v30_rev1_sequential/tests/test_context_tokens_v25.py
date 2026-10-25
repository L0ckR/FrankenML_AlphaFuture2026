"""Qwen-reference context admission; synthetic records and mocked HTTP only."""
from concurrent.futures import Future
import copy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import frankenml_llm as llm
from frankenml_context_budget import ContextBudget


CODE = 'def transform(X):\n    out = X.copy()\n    out["square"] = X["x"] ** 2\n    return out\n'


def record(number=0, columns=0):
    candidate = {'family': 'lightgbm', 'params': {'num_leaves': 31},
                 'features': {}, 'hypothesis': 'Synthetic measured parent'}
    if columns:
        candidate['features']['selected_columns'] = [f'measurement_{i:05d}' for i in range(columns)]
    return {'trial_id': f't{number:03d}', 'candidate': candidate, 'status': 'ok',
            'origin': 'llm', 'score': .5 + number / 1000, 'utility': .5 + number / 1000,
            'diagnostics': {'metric': 'macro_f1', 'score': .5 + number / 1000}}


def response(value):
    return {'model': 'synthetic-model', 'choices': [{'message': {'content':
        value if isinstance(value, str) else json.dumps(value)}, 'finish_reason': 'stop'}],
        'usage': {'prompt_tokens': 17, 'completion_tokens': 23}}


class ContextTokenTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {
            'OPENAI_API_KEY': 'synthetic-key', 'OPENAI_MODEL': 'Qwen/Qwen3.8-27B',
            'OPENAI_BASE_URL': 'https://invalid.example/v1',
            'FRANKEN_LLM_MAX_CALLS': '12', 'FRANKEN_LLM_MAX_TOKENS': '64000'}, clear=True)
        self.env.start()
        self.counter = 0

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def planner(self, **kwargs):
        self.counter += 1
        return llm.Planner({'task_type': 'classification', 'metric': 'macro_f1',
                           'research_contract': 'verified_evidence_v1'},
            Path(self.tmp.name) / str(self.counter), time.monotonic() + 600,
            loop=kwargs.pop('loop', 'adaptive'), **kwargs)

    @staticmethod
    def payload(body):
        return json.loads(body['messages'][1]['content'])

    def assert_wire_fits(self, body):
        self.assertEqual([row['role'] for row in body['messages']], ['system', 'user'])
        budget = ContextBudget.from_env()
        audit = budget.assess(body['messages'][0]['content'], body['messages'][1]['content'])
        self.assertTrue(audit['fits'], audit)
        self.assertLessEqual(audit['total_budgeted_tokens'], audit['window_tokens'])
        self.assertEqual(audit['total_budgeted_tokens'],
                         audit['input_tokens'] + audit['reserved_response_tokens'])
        self.assertFalse({'max_tokens', 'max_output_tokens', 'max_completion_tokens'} & body.keys())
        return audit

    def run_role(self, planner, method, args, answer, *, asynchronous=False, role_kwargs=None):
        bodies = []
        role_kwargs = role_kwargs or {}

        def reply(body):
            bodies.append(copy.deepcopy(body))
            self.assert_wire_fits(body)
            return response(answer(body) if callable(answer) else answer)

        if not asynchronous:
            with patch.object(planner, '_sdk_chat', AsyncMock(side_effect=lambda body, timeout: reply(body))):
                value = getattr(planner, method)(*args, **role_kwargs)
            return value, bodies

        class Flight:
            def __init__(self, request):
                self.future = Future()
                self.future.set_result(llm._TransportOutcome(
                    response_json=json.dumps(reply(json.loads(request.body_json))), elapsed_seconds=.01))

            def cancel(self):
                pass

        with patch.object(llm, '_TransportFlight', Flight):
            self.assertTrue(planner.begin_async(method, *args, **role_kwargs))
            result = None
            for _ in range(8):
                if planner._async_state and planner._async_state['pause_until'] is not None:
                    planner._async_state['pause_until'] = 0
                result = planner.poll_async()
                if result is not None:
                    break
            self.assertIsNotNone(result, 'Finite mocked request sequence must complete')
            self.assertIsNone(result['error'])
            self.assertFalse(result['cancelled'])
        return result['result'], bodies

    def test_unicode_window_boundary_counts_system_json_and_reserves(self):
        system = 'Проверяй измеренные факты. 检查事实。🙂'
        content = json.dumps({'column': 'температура🌡️', 'value': 'e\u0301', 'code': CODE}, ensure_ascii=False)
        initial = ContextBudget().assess(system, content)
        exact = replace(ContextBudget(), window_tokens=initial['total_budgeted_tokens'])
        self.assertTrue(exact.assess(system, content)['fits'])
        self.assertFalse(replace(exact, window_tokens=exact.window_tokens - 1).assess(system, content)['fits'])
        self.assertGreater(initial['system_tokens'], 0)
        self.assertGreater(initial['content_tokens'], 0)
        self.assertEqual(initial['input_tokens'], initial['system_tokens'] + initial['content_tokens'] + 1024)
        self.assertEqual(initial['reserved_response_tokens'], 8192)
        packed = exact.assess(system, content, packing=True)
        self.assertFalse(packed['fits'])
        self.assertEqual(packed['total_budgeted_tokens'], initial['total_budgeted_tokens'] + 1024)
        self.assertFalse(initial['server_template_exact'])
        self.assertFalse(initial['server_output_limit_set'])

    def test_65536_default_is_tokens_and_explicit_char_cap_is_separate(self):
        budget = ContextBudget.from_env()
        self.assertEqual(budget.window_tokens, 65536)
        self.assertIsNone(budget.explicit_char_cap)
        self.assertGreater(budget.payload_char_limit('Short system.'), 18000)
        with patch.dict(os.environ, {'FRANKEN_LLM_CONTEXT_CHARS': '8000'}):
            capped = ContextBudget.from_env()
            self.assertEqual(capped.window_tokens, 65536)
            self.assertEqual(capped.explicit_char_cap, 8000)
            self.assertEqual(capped.payload_char_limit('Short system.'), 8000)

    def test_actual_64k_boundary_with_unicode_is_not_a_character_ratio(self):
        budget = ContextBudget.from_env()
        # Each separated ' x' and the final Chinese character are one token
        # in the pinned reference. This exercises the real full-size window.
        content = ' x' * 56319 + '中'
        measured = budget.assess('', content)
        self.assertEqual(measured['content_tokens'], 56320)
        self.assertEqual(measured['total_budgeted_tokens'], 65536)
        self.assertTrue(measured['fits'])
        self.assertGreater(len(content), 100000)
        overflow = budget.assess('', content + ' x')
        self.assertEqual(overflow['total_budgeted_tokens'], 65537)
        self.assertFalse(overflow['fits'])

    def test_retry_hint_is_recounted_before_a_second_http_call(self):
        system = ' x' * 2048
        payload = {'probe': 'Синтетический запрос'}
        content = json.dumps(payload, ensure_ascii=False, default=str)
        total = ContextBudget().assess(system, content)['total_budgeted_tokens']
        self.assertGreater(total, 10240)  # Do not clamp the default reply reserve.
        with patch.dict(os.environ, {'FRANKEN_LLM_CONTEXT_TOKENS': str(total)}):
            planner = self.planner()
            sdk = AsyncMock(return_value=response('not valid JSON'))
            with patch.object(planner, '_sdk_chat', sdk), patch.object(llm.time, 'sleep'):
                result = planner._chat('planner', payload, system=system)
            self.assertIsNone(result)
            sdk.assert_awaited_once()
            self.assertEqual(planner.calls, 1)
            self.assertEqual(planner.budget_tokens, 23)
            self.assertEqual(planner.unknown_usage_calls, 0)
            self.assertEqual(planner._last_call_stop_reason, 'context_window')
            self.assertEqual(planner._last_call_failures[-1]['category'], 'context_budget')
            self.assertFalse(planner._last_call_failures[-1]['context_budget']['fits'])

    def test_overflowing_system_is_rejected_before_sync_call_or_charge(self):
        planner = self.planner()
        system = ' x' * 70000
        self.assertFalse(ContextBudget.from_env().assess(system, '{}')['fits'])
        sdk = AsyncMock(return_value=response({'candidates': []}))
        with patch.object(planner, '_sdk_chat', sdk):
            result = planner._chat('planner', {}, system=system)
        self.assertIsNone(result)
        sdk.assert_not_called()
        self.assertEqual((planner.calls, planner.budget_tokens, planner.unknown_usage_calls), (0, 0, 0))
        self.assertTrue(planner._last_call_failures)
        self.assertIn('context', str(planner._last_call_failures).lower())

    def test_overflowing_system_is_rejected_before_async_transport(self):
        planner = self.planner()
        with patch.object(planner, '_system', return_value=' x' * 70000), \
                patch.object(llm, '_TransportFlight', side_effect=AssertionError('Unexpected HTTP')) as transport:
            self.assertTrue(planner.begin_async('propose', {}, [], [], 30.))
            result = planner.poll_async()
        self.assertIsNotNone(result)
        transport.assert_not_called()
        self.assertEqual((planner.calls, planner.budget_tokens, planner.unknown_usage_calls), (0, 0, 0))

    def test_more_than_18000_characters_keeps_exact_parent_default_but_explicit_cap_omits(self):
        parent = record(columns=1400)
        for explicit in (False, True):
            with self.subTest(explicit_char_cap=explicit), patch.dict(os.environ,
                    {'FRANKEN_LLM_CONTEXT_CHARS': '8000'} if explicit else {}):
                planner = self.planner()
                _, bodies = self.run_role(planner, 'propose', ({}, [parent], [parent], 30.), {'candidates': []})
                self.assertEqual(len(bodies), 1)
                content = bodies[0]['messages'][1]['content']
                row = self.payload(bodies[0])['evidence'][0]
                if explicit:
                    self.assertLessEqual(len(content), 8000)
                    self.assertFalse(row['recipe_complete'])
                    self.assertIsNone(row['candidate'])
                    self.assertEqual(row['recipe_missing']['trial_id'], parent['trial_id'])
                else:
                    self.assertGreater(len(content), 18000)
                    self.assertTrue(row['recipe_complete'])
                    self.assertEqual(row['candidate']['features'], parent['candidate']['features'])

    def test_claim_validation_uses_final_delivered_facts_sync_and_async(self):
        history = [record(i, columns=700) for i in range(12)]
        for asynchronous in (False, True):
            for cite_delivered in (False, True):
                with self.subTest(asynchronous=asynchronous, cite_delivered=cite_delivered), \
                        patch.dict(os.environ, {'FRANKEN_LLM_CONTEXT_CHARS': '8000'}):
                    planner = self.planner()

                    def answer(body):
                        payload = self.payload(body)
                        facts = {row['fact_id']: row['value'] for row in payload['observed_facts']}
                        self.assertNotIn('t000:score', facts)
                        self.assertEqual(facts['t011:score'], history[-1]['score'])
                        identity = 't011:score' if cite_delivered else 't000:score'
                        return {'candidates': [{'parent_id': 't011', 'overrides': {'params': {'num_leaves': 63}},
                            'hypothesis': 'Test one capacity change', 'evidence_claims': [
                                {'fact_id': identity, 'value': history[-1 if cite_delivered else 0]['score']}]}]}

                    result, bodies = self.run_role(planner, 'propose',
                        ({}, history, history[-2:], 30.), answer, asynchronous=asynchronous)
                    self.assertEqual(len(bodies), 1)
                    if cite_delivered:
                        self.assertEqual(len(result), 1)
                        self.assertTrue(result[0]['evidence_audit']['passed'])
                        self.assertEqual(result[0]['features'], history[-1]['candidate']['features'])
                        expected_hash = hashlib.sha256(json.dumps(bodies[0], ensure_ascii=False).encode()).hexdigest()
                        self.assertEqual(result[0]['evidence_audit']['request_sha256'], expected_hash)
                    else:
                        self.assertEqual(result, [])
                        self.assertEqual(planner.candidate_rejections_by_reason['ungrounded_evidence'], 1)

    def test_coder_ast_repair_and_candidate_repair_preserve_exact_inputs_both_transports(self):
        parent = record()
        candidate = {**parent['candidate'], 'feature_request': 'Square x', 'feature_code': CODE}
        for asynchronous in (False, True):
            with self.subTest(asynchronous=asynchronous):
                planner = self.planner()
                seen = []

                def coder_answer(body):
                    payload = self.payload(body)
                    seen.append(payload)
                    self.assertEqual(payload['feature_request'], 'Square x')
                    if len(seen) == 1:
                        return {'feature_code': 'def transform(X):\n    return X.mean()'}
                    self.assertEqual(payload['rejected_code'], 'def transform(X):\n    return X.mean()')
                    self.assertIn('validation_error', payload)
                    return {'feature_code': CODE}

                coded, bodies = self.run_role(planner, 'code_features',
                    ({**parent['candidate'], 'feature_request': 'Square x'}, {'columns': ['x']}, 30.),
                    coder_answer, asynchronous=asynchronous)
                self.assertEqual(len(bodies), 2)
                self.assertEqual(coded['feature_code'], CODE)
                planner = self.planner()

                failed = {'trial_id': 'failed_exact', 'status': 'error', 'candidate': candidate,
                          'error': 'Synthetic execution error', 'failure': {'category': 'execution'}}
                def repair_answer(body):
                    payload = self.payload(body)
                    self.assertEqual(payload['candidate'], candidate)
                    self.assertEqual(payload['latest_execution_failure']['trial_id'], 'failed_exact')
                    fact = next(r for r in payload['observed_facts'] if r['fact_id'] == 'failed_exact:status')
                    self.assertEqual(fact['value'], 'error')
                    return {**candidate, 'evidence_claims': [{'fact_id': fact['fact_id'], 'value': fact['value']}]}

                repaired, bodies = self.run_role(planner, 'repair',
                    (candidate, 'Synthetic execution error', {'columns': ['x']}, 30.),
                    repair_answer, asynchronous=asynchronous, role_kwargs={'failure_record': failed})
                self.assertEqual(len(bodies), 1)
                self.assertEqual(repaired['feature_code'], CODE)
                self.assertTrue(repaired['evidence_audit']['passed'])
                self.assertEqual(repaired['evidence_audit']['request_sha256'],
                    hashlib.sha256(json.dumps(bodies[0], ensure_ascii=False).encode()).hexdigest())

    def test_feature_hypothesis_cites_final_role_catalogue_both_transports(self):
        parent = record(columns=1000)
        for asynchronous in (False, True):
            with self.subTest(asynchronous=asynchronous):
                planner = self.planner()

                def answer(body):
                    payload = self.payload(body)
                    fact = next(row for row in payload['observed_facts'] if row['fact_id'] == 't000:score')
                    self.assertEqual(payload['measured_parent']['candidate']['features'],
                                     parent['candidate']['features'])
                    return {'feature_request': 'Square the numeric x value',
                            'hypothesis': 'Synthetic feature experiment, no measured gain claimed',
                            'evidence_claims': [{'fact_id': fact['fact_id'], 'value': fact['value']}]}

                result, bodies = self.run_role(planner, 'propose_code',
                    ({'columns': ['x']}, parent, 30.), answer, asynchronous=asynchronous)
                self.assertEqual(len(bodies), 1)
                self.assertEqual(result['features'], parent['candidate']['features'])
                self.assertEqual(result['parent_id'], 't000')
                self.assertTrue(result['evidence_audit']['passed'])

    def test_final_review_cites_delivered_required_ids_and_stays_within_window(self):
        parent = record()
        planner = self.planner()

        def answer(body):
            payload = self.payload(body)
            requirements = payload['review_requirements']
            ids = requirements['reviewed_trial_ids'] + requirements['reviewed_research_ids']
            claims = []
            for identity in ids:
                fact = next(row for row in payload['observed_facts'] if row['fact_id'].startswith(identity + ':'))
                claims.append({'fact_id': fact['fact_id'], 'value': fact['value']})
            self.assertTrue(claims)
            return {'summary': 'Synthetic evidence reviewed; no quality claim.',
                    'reviewed_trial_ids': requirements['reviewed_trial_ids'],
                    'reviewed_research_ids': requirements['reviewed_research_ids'], 'evidence_claims': claims}

        result, bodies = self.run_role(planner, 'review', ({}, [parent], [parent], 30.), answer)
        self.assertEqual(len(bodies), 1)
        self.assertEqual(result['status'], 'accepted')
        self.assertTrue(result['required_recent_evidence_covered'])
        self.assertTrue(planner.final_review_attempted)
        self.assertFalse(result['selection_changed'])


if __name__ == '__main__':
    unittest.main()
