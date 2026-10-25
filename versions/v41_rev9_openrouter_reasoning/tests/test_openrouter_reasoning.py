"""Offline native transport checks. HTTPX MockTransport prevents network I/O."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import zipfile

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / 'src'))
import frankenml_providers as providers
import frankenml_llm as llm

BASE = 'https://openrouter.ai/api/v1'
MODEL = 'qwen/qwen3.8-27b'
PARENT = ROOT / 'submissions/frankenml_solution_v41_rev8_temporal_admission_candidate_flat.zip'


def body(policy='auto', base=BASE, model=MODEL, cap='max_tokens', tokens=8192):
    return providers.request_parts('chat_completions', model, 'unused-secret', 'test-session',
        'Return JSON', '{}', tokens, output_limit_parameter=cap, base_url=base, wire_policy=policy)[0]


class ProviderContractTests(unittest.TestCase):
    def test_exact_capability_and_provisional_auto(self):
        for base in (BASE, BASE + '/', 'https://openrouter.ai:443/api/v1'):
            self.assertTrue(providers.openrouter_qwen_wire_capability(base, MODEL))
            self.assertEqual(providers.resolve_wire_policy(base, MODEL), 'qwen_medium')
            self.assertEqual(providers.completion_limit_parameter(base, MODEL), 'max_tokens')

    def test_unknown_routes_stay_baseline_and_explicit_effort_fails_closed(self):
        invalid = ['http://openrouter.ai/api/v1', 'https://other.example/api/v1',
            'https://openrouter.ai.evil.example/api/v1', 'https://openrouter.ai:444/api/v1',
            'https://openrouter.ai:bad/api/v1', 'https://user@openrouter.ai/api/v1',
            'https://@openrouter.ai/api/v1', 'https://u:p@openrouter.ai/api/v1',
            BASE + '?x=1', BASE + '?', BASE + '#fragment', BASE + '#',
            BASE + '/chat/completions', BASE + '//', 'https://openrouter.ai/api/v10',
            'https://openrouter.ai/api/%76%31', BASE + '\n', ' ' + BASE]
        for base in invalid:
            with self.subTest(base=base):
                self.assertFalse(providers.openrouter_qwen_wire_capability(base, MODEL))
                self.assertEqual(providers.resolve_wire_policy(base, MODEL), 'baseline')
                self.assertIsNone(providers.completion_limit_parameter(base, MODEL))
                for policy in providers.QWEN_REASONING_POLICIES:
                    with self.assertRaises(ValueError): providers.resolve_wire_policy(base, MODEL, policy)
        for model in ('qwen/qwen3.8-27b:free', 'Qwen/qwen3.8-27b', 'qwen/qwen3.8-35b', 'mimo-v2.6-flash'):
            self.assertFalse(providers.openrouter_qwen_wire_capability(BASE, model))
            self.assertEqual(providers.resolve_wire_policy(BASE, model), 'baseline')

    def test_explicit_efforts_remain_enabled_and_json_is_not_json_schema(self):
        for policy, effort in providers.QWEN_REASONING_POLICIES.items():
            native = body(policy)
            self.assertEqual(native['reasoning'], {'effort': effort, 'enabled': True, 'exclude': True})
            self.assertEqual(native['provider'], {'require_parameters': True})
            self.assertEqual(native['response_format'], {'type': 'json_object'})
            self.assertEqual(native['max_tokens'], 8192)
            self.assertNotIn('thinking', native)
            self.assertNotIn('reasoning_effort', native)
            self.assertNotIn('max_completion_tokens', native)
            self.assertNotIn('max_tokens', native['reasoning'])
            self.assertNotIn('only', native['provider'])
            self.assertNotIn('order', native['provider'])

    def test_invalid_effort_policy_and_cross_provider_policy_rejected(self):
        for policy in ('qwen_none', 'qwen_high', 'qwen_disabled', 'QWEN_LOW', '', 'fast_json', 'json_mode'):
            with self.assertRaises(ValueError): body(policy)
        for policy in providers.QWEN_REASONING_POLICIES:
            with self.assertRaises(ValueError): body(policy, 'https://opencode.ai/zen/go/v1', 'mimo-v2.6-flash')

    def test_shared_cap_is_required_bounded_integer(self):
        for cap, tokens in ((None, 8192), ('max_completion_tokens', 8192), ('max_tokens', 8193),
                ('max_tokens', True), ('max_tokens', 127), ('max_tokens', 8192.0), ('max_tokens', '8192')):
            with self.subTest(cap=cap, tokens=tokens):
                with self.assertRaises(ValueError): body(cap=cap, tokens=tokens)
        self.assertEqual(body(tokens=1024)['max_tokens'], 1024)

    def test_sdk_flattening_preserves_exact_native_hash_and_does_not_mutate(self):
        native = body(); original = copy.deepcopy(native)
        arguments = providers.sdk_request_arguments(native)
        self.assertEqual(set(arguments['extra_body']), {'reasoning', 'provider'})
        for key in ('reasoning', 'provider'): self.assertNotIn(key, arguments)
        flattened = {**{k: v for k, v in arguments.items() if k != 'extra_body'}, **arguments['extra_body']}
        self.assertEqual(flattened, native)
        self.assertEqual(providers.canonical_wire_sha256(flattened), providers.canonical_wire_sha256(native))
        self.assertEqual(native, original)

    def test_sdk_extension_shapes_are_strict(self):
        mutations = [
            lambda v: v.update(extra_body={}),
            lambda v: v.update(thinking={'type': 'disabled'}),
            lambda v: v['reasoning'].update(max_tokens=1024),
            lambda v: v['reasoning'].update(enabled=False),
            lambda v: v['reasoning'].update(enabled=1),
            lambda v: v['reasoning'].update(exclude=False),
            lambda v: v['reasoning'].update(effort='none'),
            lambda v: v['reasoning'].update(effort=[]),
            lambda v: v['reasoning'].pop('enabled'),
            lambda v: v.pop('reasoning'),
            lambda v: v.pop('provider'),
            lambda v: v['provider'].update(require_parameters=False),
            lambda v: v['provider'].update(require_parameters=1),
            lambda v: v['provider'].update(allow_fallbacks=True),
            lambda v: v.update(model='another-model'),
            lambda v: v.update(response_format={'type': 'json_schema'}),
            lambda v: v.update(max_completion_tokens=8192),
            lambda v: v.update(max_tokens=9000),
        ]
        for i, mutate in enumerate(mutations):
            native = body(); mutate(native)
            with self.subTest(mutation=i):
                with self.assertRaises(ValueError): providers.sdk_request_arguments(native)

    def test_baseline_and_thinking_modes_are_preserved(self):
        self.assertEqual(providers.THINKING_MODES, {'default'})
        native = body('baseline')
        self.assertNotIn('reasoning', native)
        self.assertNotIn('provider', native)
        self.assertNotIn('response_format', native)
        self.assertEqual(native['max_tokens'], 8192)
        self.assertEqual(providers.wire_policy_metadata('baseline')['reasoning_enabled'], None)
        with self.assertRaises(ValueError): providers.wire_policy_metadata('auto')

    def test_mimo_native_semantics_are_byte_equivalent_to_parent(self):
        with zipfile.ZipFile(PARENT) as archive:
            original = archive.read('frankenml_providers.py')
        namespace = {}; exec(compile(original, 'parent-provider', 'exec'), namespace)
        for base in ('https://opencode.ai/inference/go/openai/v1', 'https://opencode.ai/zen/go/v1',
                'https://api.xiaomimimo.com/v1', 'https://unknown.example/v1'):
            for policy in ('auto', 'baseline') if 'unknown' in base else ('auto', 'baseline', 'json_mode', 'fast_json'):
                args = ('chat_completions', 'mimo-v2.6-flash', '', 'session', 'system', '{}', 8192)
                kwargs = dict(output_limit_parameter=namespace['completion_limit_parameter'](base, args[1]),
                    base_url=base, wire_policy=policy)
                self.assertEqual(providers.request_parts(*args, **kwargs), namespace['request_parts'](*args, **kwargs))
                self.assertEqual(providers.resolve_wire_policy(base, args[1], policy), namespace['resolve_wire_policy'](base, args[1], policy))

    def test_hidden_reasoning_never_becomes_visible_response(self):
        result = providers.response_parts({'choices': [{'message': {'content': '{"candidates":[]}',
            'reasoning_details': [{'text': 'PRIVATE_REASONING'}]}, 'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 20, 'completion_tokens': 12,
                'completion_tokens_details': {'reasoning_tokens': 8}}}, 'chat_completions')
        self.assertEqual(result['text'], '{"candidates":[]}')
        self.assertEqual(result['reasoning_tokens'], 8)
        self.assertEqual(result['output_tokens'], 12)
        self.assertEqual(result['nontext_blocks_omitted'], 1)

    def test_only_two_transport_sources_differ(self):
        with zipfile.ZipFile(PARENT) as archive:
            self.assertEqual(len(archive.namelist()), 57)
            self.assertEqual(set(archive.namelist()), {p.name for p in (HERE / 'src').glob('*.py')})
            differences = sorted(n for n in archive.namelist() if archive.read(n) != (HERE / 'src' / n).read_bytes())
        self.assertEqual(differences, ['frankenml_llm.py', 'frankenml_providers.py'])


class PlannerSDKSerializationTests(unittest.TestCase):
    def execute(self, policy, model=MODEL, base=BASE, responses=None, successful=True):
        import httpx
        import openai
        sdk = openai.AsyncOpenAI
        bodies, initializers, urls = [], [], []
        responses = responses or [('{"candidates":[]}', 'stop')]
        def handler(request):
            bodies.append(json.loads(request.content)); urls.append(str(request.url))
            visible, finish = responses[min(len(bodies)-1, len(responses)-1)]
            return httpx.Response(200, json={'id': 'offline-response', 'model': model,
                'choices': [{'message': {'role': 'assistant', 'content': visible,
                    'reasoning_details': [{'text': 'PRIVATE_REASONING_MUST_NOT_BE_LOGGED'}]}, 'finish_reason': finish}],
                'usage': {'prompt_tokens': 20, 'completion_tokens': 12,
                    'completion_tokens_details': {'reasoning_tokens': 8}}})
        def client(**kwargs):
            initializers.append(kwargs.copy())
            return sdk(**kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        env = {'OPENAI_API_KEY': 'offline-secret-do-not-log', 'OPENAI_MODEL': model,
            'OPENAI_BASE_URL': base, 'FRANKEN_LLM_WIRE_POLICY': policy}
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, env, clear=True), patch.object(openai, 'AsyncOpenAI', side_effect=client):
            planner = llm.Planner({'task_type': 'regression', 'metric': 'rmse',
                'research_contract': 'verified_evidence_v1'}, Path(directory), time.monotonic() + 10800, loop='adaptive')
            result = planner.propose({'n_rows': 20, 'n_features': 2}, [], [], 120,
                {'remaining_builtin_recipes': []}, evidence_key='synthetic-offline-observation')
            self.assertEqual(result, [])
            self.assertEqual(planner.planning_attempt_status()['status'], 'empty' if successful else 'failed')
            self.assertEqual(planner.calls, len(responses))
            self.assertEqual(planner.successful_calls, int(successful))
            logs = (Path(directory) / 'llm_events.jsonl').read_text()
            self.assertNotIn('offline-secret-do-not-log', logs)
            self.assertNotIn('PRIVATE_REASONING_MUST_NOT_BE_LOGGED', logs)
            events = [json.loads(line) for line in logs.splitlines()]
            summary = planner.summary()
        self.assertEqual(len(bodies), len(responses))
        self.assertEqual(urls, [base.rstrip('/') + '/chat/completions'] * len(responses))
        for initializer in initializers:
            self.assertEqual(initializer['base_url'], base)
            self.assertEqual(initializer['api_key'], env['OPENAI_API_KEY'])
            self.assertEqual(initializer['max_retries'], 0)
            self.assertGreater(initializer['timeout'], 0)
            self.assertLessEqual(initializer['timeout'], 120)
        for native, request in zip(bodies, [e for e in events if e['event'] == 'request'], strict=True):
            self.assertEqual(request['wire_body_sha256'], providers.canonical_wire_sha256(native))
            self.assertEqual(request['requested_output_tokens'], 8192)
            self.assertEqual(native['model'], model)
        response = next(e for e in events if e['event'] == 'response')
        self.assertEqual(response['reasoning_tokens'], 8)
        return bodies, events, summary

    def test_all_three_efforts_and_auto_reach_actual_sdk_json_unchanged(self):
        for policy, effort in [('auto', 'medium'), *providers.QWEN_REASONING_POLICIES.items()]:
            with self.subTest(policy=policy):
                bodies, events, summary = self.execute(policy)
                native = bodies[0]
                self.assertEqual(native['reasoning'], {'effort': effort, 'enabled': True, 'exclude': True})
                self.assertEqual(native['provider'], {'require_parameters': True})
                self.assertNotIn('extra_body', native)
                self.assertNotIn('thinking', native)
                self.assertNotIn('max_completion_tokens', native)
                self.assertEqual(native['max_tokens'], 8192)
                for record in [summary, *[e for e in events if e['event'] in {'configuration', 'request'}]]:
                    self.assertFalse(record['thinking_override_applied'])
                    self.assertTrue(record['reasoning_override_applied'])
                    self.assertTrue(record['reasoning_enabled'])
                    self.assertTrue(record['reasoning_excluded_from_response'])
                    self.assertTrue(record['provider_require_parameters'])
                    self.assertEqual(record['reasoning_effort'], effort)
                    self.assertEqual(record['completion_token_budget_scope'], 'reasoning_and_answer')
                    self.assertEqual(record['completion_limit_parameter'], 'max_tokens')
                self.assertEqual(summary['response_format'], {'type': 'json_object'})

    def test_mimo_auto_still_sends_only_its_thinking_extension(self):
        bodies, events, summary = self.execute('auto', 'mimo-v2.6-flash', 'https://opencode.ai/zen/go/v1')
        native = bodies[0]
        self.assertEqual(native['thinking'], {'type': 'disabled'})
        self.assertNotIn('reasoning', native)
        self.assertNotIn('provider', native)
        self.assertEqual(native['max_completion_tokens'], 8192)
        self.assertTrue(summary['thinking_override_applied'])
        self.assertFalse(summary['reasoning_override_applied'])
        self.assertIsNone(summary['reasoning_effort'])

    def test_schema_correction_keeps_reasoning_effort_and_shared_cap(self):
        bodies, events, summary = self.execute('qwen_low', responses=[('{"child":{}}', 'stop'), ('{"candidates":[]}', 'stop')])
        self.assertEqual([e['status'] for e in events if e['event'] == 'response'], ['error', 'ok'])
        self.assertEqual(summary['schema_errors'], 1)
        self.assertEqual(summary['successful_calls'], 1)
        self.assertIn('OpenRouter Qwen', summary['output_budget_policy'])
        for native in bodies:
            self.assertEqual(native['reasoning'], {'effort': 'low', 'enabled': True, 'exclude': True})
            self.assertEqual(native['max_tokens'], 8192)
            self.assertEqual(native['response_format'], {'type': 'json_object'})
        self.assertNotEqual(bodies[0]['messages'], bodies[1]['messages'])

    def test_length_limited_even_complete_json_is_never_an_executable_proposal(self):
        bodies, events, summary = self.execute('qwen_medium',
            responses=[('{"candidates":[]}', 'length')] * 3, successful=False)
        self.assertEqual(summary['truncated_responses'], 3)
        self.assertEqual(summary['successful_calls'], 0)
        self.assertEqual(summary['json_parsed_calls'], 0)
        self.assertEqual([e['status'] for e in events if e['event'] == 'response'], ['error'] * 3)
        self.assertTrue(all(e['stop_reason'] == 'length' for e in events if e['event'] == 'response'))
        self.assertTrue(all(native['reasoning']['enabled'] is True and native['reasoning']['effort'] == 'medium'
            and native['max_tokens'] == 8192 for native in bodies))

    def test_invalid_explicit_configuration_never_constructs_sdk(self):
        import openai
        for extra in ({'OPENAI_BASE_URL': BASE + '?token=secret'}, {'FRANKEN_LLM_WIRE_POLICY': 'qwen_none'},
                {'FRANKEN_LLM_THINKING': 'low'}, {'OPENAI_MODEL': 'another-model'}):
            with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
                    'OPENAI_API_KEY': 'offline', 'OPENAI_MODEL': MODEL, 'OPENAI_BASE_URL': BASE,
                    'FRANKEN_LLM_WIRE_POLICY': 'qwen_low', **extra}, clear=True), patch.object(openai, 'AsyncOpenAI') as sdk:
                with self.assertRaises(ValueError): llm.Planner({'task_type': 'regression', 'metric': 'rmse'}, Path(directory), time.monotonic()+1000)
                sdk.assert_not_called()


if __name__ == '__main__': unittest.main(verbosity=2)
