"""Time-driven Planner guards with mocked transport; no network or model fits."""
from concurrent.futures import Future
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import frankenml_llm as m


def response(tokens=6000, usage=True):
    value = {'model': 'synthetic-model', 'choices': [
        {'message': {'content': '{"candidates":[]}'}, 'finish_reason': 'stop'}]}
    if usage:
        value['usage'] = {'prompt_tokens': 10, 'completion_tokens': tokens}
    return value


class TimeBudgetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {
            'OPENAI_API_KEY': 'synthetic-key', 'OPENAI_MODEL': 'synthetic-model',
            'OPENAI_BASE_URL': 'https://invalid.example/v1'}, clear=True)
        self.env.start()
        self.counter = 0

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def planner(self, **kwargs):
        self.counter += 1
        return m.Planner({'task_type': 'classification', 'metric': 'macro_f1'},
            Path(self.tmp.name) / str(self.counter), time.monotonic() + 600,
            loop='adaptive', **kwargs)

    def test_time_defaults_allow_measured_use_beyond_both_old_caps(self):
        planner = self.planner()
        self.assertEqual((planner.max_calls, planner.max_tokens), (1000, 16_000_000))
        self.assertEqual((planner.api_limit_source, planner.output_limit_source), ('emergency', 'emergency'))
        sdk = AsyncMock(return_value=response())
        with patch.object(planner, '_sdk_chat', sdk):
            for _ in range(13):
                self.assertEqual(planner._chat('planner', {}), {'candidates': []})
        self.assertEqual(planner.calls, 13)
        self.assertEqual(planner.budget_tokens, 78_000)
        self.assertTrue(planner.available)
        self.assertTrue(planner._can_call('review'))
        for call in sdk.call_args_list:
            self.assertFalse({'max_tokens', 'max_output_tokens', 'max_completion_tokens'} & call.args[0].keys())

    def test_count_defaults_retain_review_and_legacy_caps(self):
        planner = self.planner(budget_mode='count')
        self.assertEqual((planner.max_calls, planner.max_tokens), (12, 64_000))
        self.assertEqual((planner.api_limit_source, planner.output_limit_source), ('legacy', 'legacy'))
        with patch.object(planner, '_sdk_chat', AsyncMock(return_value=response(100))):
            for _ in range(11):
                self.assertIsNotNone(planner._chat('planner', {}))
            self.assertIsNone(planner._chat('planner', {}))
        self.assertEqual(planner.calls, 11)
        self.assertEqual(planner.summary()['stopping_reason'], 'review_call_reserved')
        self.assertTrue(planner._can_call('review'))

    def test_mode_environment_and_argument_precedence(self):
        with patch.dict(os.environ, {'FRANKEN_BUDGET_MODE': 'count'}):
            self.assertEqual(self.planner().budget_mode, 'count')
            self.assertEqual(self.planner(budget_mode='time').budget_mode, 'time')
        with patch.dict(os.environ, {'FRANKEN_BUDGET_MODE': 'invalid'}):
            planner = self.planner()
            self.assertEqual(planner.budget_mode, 'time')
            self.assertIn('budget_mode', planner.summary()['invalid_budget_settings'])

    def test_each_explicit_zero_cap_disables_transport_without_becoming_a_default(self):
        for variable, reason in [('FRANKEN_LLM_MAX_CALLS', 'call_cap'),
                                 ('FRANKEN_LLM_MAX_TOKENS', 'output_token_cap')]:
            with self.subTest(variable=variable), patch.dict(os.environ, {variable: '0'}):
                planner = self.planner()
                sdk = AsyncMock(return_value=response())
                with patch.object(planner, '_sdk_chat', sdk):
                    self.assertIsNone(planner._chat('planner', {}))
                sdk.assert_not_called()
                self.assertEqual(planner.summary()['stopping_reason'], reason)
                self.assertFalse(planner._can_call('review'))
                self.assertIn('explicit', planner.cap_sources.values())

    def test_explicit_nonzero_caps_are_authoritative_in_both_modes(self):
        for mode in ('time', 'count'):
            with self.subTest(mode=mode), patch.dict(os.environ, {
                    'FRANKEN_LLM_MAX_CALLS': '3', 'FRANKEN_LLM_MAX_TOKENS': '7000'}):
                planner = self.planner(budget_mode=mode)
                self.assertEqual((planner.max_calls, planner.max_tokens), (3, 7000))
                self.assertEqual(set(planner.cap_sources.values()), {'explicit'})
                with patch.object(planner, '_sdk_chat', AsyncMock(return_value=response(1000))):
                    self.assertIsNotNone(planner._chat('planner', {}))
                    self.assertIsNone(planner._chat('planner', {}))
                self.assertEqual(planner.calls, 1)
                self.assertEqual(planner.summary()['stopping_reason'], 'review_tokens_reserved')
                self.assertTrue(planner._can_call('review'))

    def test_valid_large_explicit_caps_are_not_clamped_to_old_parser_ceiling(self):
        with patch.dict(os.environ, {'FRANKEN_LLM_MAX_CALLS': '2000',
                                     'FRANKEN_LLM_MAX_TOKENS': '32000000'}):
            planner = self.planner(budget_mode='count')
        self.assertEqual((planner.max_calls, planner.max_tokens), (2000, 32_000_000))
        self.assertEqual(set(planner.cap_sources.values()), {'explicit'})

    def test_invalid_caps_fall_back_to_the_selected_mode_without_logging_input(self):
        for mode, defaults, source in [('time', (1000, 16_000_000), 'emergency'),
                                      ('count', (12, 64_000), 'legacy')]:
            for raw in ('invalid-private-value', '-1', '1.2', '', '1000000001'):
                with self.subTest(mode=mode, raw=raw), patch.dict(os.environ, {
                        'FRANKEN_LLM_MAX_CALLS': raw, 'FRANKEN_LLM_MAX_TOKENS': raw}):
                    planner = self.planner(budget_mode=mode)
                self.assertEqual((planner.max_calls, planner.max_tokens), defaults)
                self.assertEqual(set(planner.cap_sources.values()), {source})
                self.assertEqual(len(planner.summary()['invalid_budget_settings']), 2)
                self.assertNotIn('invalid-private-value', (planner.work_dir / 'llm_events.jsonl').read_text())

    def test_deadline_blocks_both_normal_and_reserved_review(self):
        for deadline in (time.monotonic() + 1, float('nan')):
            with self.subTest(deadline=deadline):
                planner = self.planner()
                planner.deadline = deadline
                sdk = AsyncMock(return_value=response())
                with patch.object(planner, '_sdk_chat', sdk):
                    self.assertIsNone(planner._chat('planner', {}))
                    self.assertIsNone(planner._chat('review', {}))
                sdk.assert_not_called()
                self.assertEqual(planner.summary()['stopping_reason'], 'deadline')
                self.assertEqual(planner.summary()['last_call_stop_reason'], 'deadline')

    def test_role_allowance_cannot_bypass_deadline_with_emergency_guards(self):
        planner = self.planner()
        sdk = AsyncMock(return_value=response())
        with patch.object(planner, '_sdk_chat', sdk):
            self.assertIsNone(planner._chat('planner', {}, remaining_seconds=0))
        sdk.assert_not_called()
        self.assertEqual(planner.summary()['last_call_stop_reason'], 'role_deadline')
        self.assertTrue(planner.available)

    def test_feedback_and_review_reservations_survive_large_time_defaults(self):
        planner = self.planner()
        planner.calls = 998
        planner._extra_reserved_calls = 1
        self.assertFalse(planner.available)
        self.assertEqual(planner.summary()['stopping_reason'], 'feedback_calls_reserved')
        self.assertTrue(planner._can_call('review'))
        planner._extra_reserved_calls = 0
        self.assertTrue(planner.available)
        planner.calls = 999
        self.assertEqual(planner.summary()['stopping_reason'], 'review_call_reserved')
        planner.calls = 1000
        self.assertFalse(planner._can_call('review'))
        self.assertEqual(planner.summary()['stopping_reason'], 'call_cap')

    def test_unknown_usage_is_precharged_and_reconciled_on_async_owner(self):
        planner = self.planner()
        planner.calls = 13
        planner.budget_tokens = 70_000
        flights = []

        class Flight:
            def __init__(self, request):
                self.request = request
                self.future = Future()
                flights.append(self)

            def cancel(self):
                pass

        with patch.object(m, '_TransportFlight', Flight):
            self.assertTrue(planner.begin_async('propose', {}, [], [], 30.))
            self.assertEqual(planner.calls, 14)
            self.assertEqual(planner.budget_tokens, 73_200)
            self.assertEqual(planner.unknown_usage_calls, 1)
            flights[0].future.set_result(m._TransportOutcome(
                response_json=json.dumps(response(usage=False)), elapsed_seconds=.1))
            self.assertEqual(planner.poll_async()['result'], [])
        self.assertEqual(planner.budget_tokens, 73_200)
        self.assertEqual(planner.unknown_usage_calls, 1)
        self.assertTrue(planner.available)

    def test_consecutive_failure_cutoff_is_not_removed_by_time_mode(self):
        planner = self.planner()
        sdk = AsyncMock(side_effect=TimeoutError('synthetic timeout'))
        with patch.object(planner, '_sdk_chat', sdk), patch.object(m.time, 'sleep'):
            self.assertIsNone(planner._chat('planner', {}))
            self.assertIsNone(planner._chat('planner', {}))
        self.assertEqual(sdk.call_count, 4)
        self.assertFalse(planner._can_call('review'))
        self.assertEqual(planner.summary()['stopping_reason'], 'consecutive_failure_limit')

    def test_missing_provider_is_distinct_from_a_cap_and_diagnostics_stay_off_wire_budget(self):
        with patch.dict(os.environ, {'OPENAI_API_KEY': ''}):
            planner = self.planner()
        self.assertEqual(planner.summary()['stopping_reason'], 'provider_not_configured')
        self.assertEqual(planner.calls, 0)
        for key in ('budget_mode', 'cap_sources', 'stopping_reason', 'invalid_budget_settings'):
            self.assertNotIn(key, planner.budget_status())
        config = json.loads((planner.work_dir / 'llm_events.jsonl').read_text().splitlines()[0])
        self.assertEqual(config['budget_mode'], 'time')
        self.assertEqual(config['cap_sources'], planner.cap_sources)


if __name__ == '__main__':
    unittest.main()
