"""Owner-driven asynchronous roles, mocked transport only; no model/API calls."""
import asyncio
from concurrent.futures import Future
from dataclasses import FrozenInstanceError
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import frankenml_llm as m


CODE = 'def transform(X):\n    out = X.copy()\n    out["x_squared"] = X["x"] ** 2\n    return out\n'
CANDIDATE = {'family': 'lightgbm', 'params': {'num_leaves': 31}, 'features': {},
             'target_transform': 'none', 'class_weight_power': 0., 'hypothesis': 'Observed parent improvement'}
PARENT = {'trial_id': 't000', 'status': 'ok', 'origin': 'builtin', 'candidate': CANDIDATE,
          'score': 1.2, 'utility': -1.2, 'diagnostics': {'rmse': 1.2}}


def response(value, tokens=100):
    return {'id': 'synthetic-response', 'model': 'synthetic-model', 'choices': [
        {'message': {'role': 'assistant', 'content': value if isinstance(value, str) else json.dumps(value)},
         'finish_reason': 'stop'}], 'usage': {'prompt_tokens': 20, 'completion_tokens': tokens}}


def outcome(value, tokens=100, elapsed=.25):
    return m._TransportOutcome(response_json=json.dumps(response(value, tokens)), elapsed_seconds=elapsed)


class ControlledFlight:
    def __init__(self, request):
        self.request = request
        self.future = Future()
        self.cancel_called = False

    def cancel(self):
        self.cancel_called = True


class AsyncPlannerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {'OPENAI_API_KEY': 'synthetic-private-key',
            'OPENAI_MODEL': 'synthetic-model', 'OPENAI_BASE_URL': 'https://invalid.example/v1',
            'FRANKEN_LLM_MAX_CALLS': '12', 'FRANKEN_LLM_MAX_TOKENS': '64000',
            'FRANKEN_LLM_PROVIDER_HEADERS': 'none', 'FRANKEN_LLM_TOOLKIT': '1'})
        self.env.start()
        self.planners = []
        self.flights = []

    def tearDown(self):
        for planner in self.planners:
            planner.close_async()
            state = planner._async_state
            if state and state['flight'] and isinstance(state['flight'], ControlledFlight):
                flight = state['flight']
                if not flight.future.done():
                    flight.future.set_result(m._TransportOutcome(cancelled=True))
                planner.poll_async()
        self.env.stop()
        self.tmp.cleanup()

    def planner(self, loop='legacy'):
        planner = m.Planner({'task_type': 'regression', 'metric': 'rmse'},
                            Path(self.tmp.name) / str(len(self.planners)), time.monotonic() + 600, loop=loop)
        self.planners.append(planner)
        return planner

    def dispatch(self, request):
        flight = ControlledFlight(request)
        self.flights.append(flight)
        return flight

    def finish(self, planner, value, tokens=100, elapsed=.25):
        self.flights[-1].future.set_result(outcome(value, tokens, elapsed))
        return planner.poll_async()

    def test_dispatch_charged_and_snapshot_isolated_until_owner_poll(self):
        planner = self.planner()
        profile = {'columns': ['x'], 'numeric_columns': ['x']}
        with patch.object(m, '_TransportFlight', side_effect=self.dispatch):
            self.assertTrue(planner.begin_async('propose', profile, [], [], 30.))
            profile['columns'].append('late_mutation')
            self.assertTrue(planner.async_pending)
            self.assertEqual(planner.calls, 1)
            self.assertEqual(planner.budget_tokens, 3200)
            self.assertEqual(planner.unknown_usage_calls, 1)
            self.assertEqual(planner.proposals_accepted, 0)
            self.assertFalse(planner.begin_async('propose', {}, [], [], 30.))
            self.assertIsNone(planner.poll_async())
            self.assertNotIn('late_mutation', self.flights[0].request.body_json)
            with self.assertRaises(FrozenInstanceError):
                self.flights[0].request.deadline = 0
            self.flights[0].future.set_result(outcome({'candidates': [CANDIDATE]}, 123, .75))
            self.assertEqual(planner.proposals_accepted, 0, 'Transport completion may not mutate Planner')
            result = planner.poll_async()
        self.assertFalse(result['cancelled'])
        self.assertEqual(result['method'], 'propose')
        self.assertEqual(len(result['result']), 1)
        self.assertEqual(len(result['snapshot_id']), 64)
        self.assertEqual(result['request_ids'][0]['request_sha256'], self.flights[0].request.request_sha256)
        self.assertEqual(planner.budget_tokens, 123)
        self.assertEqual(planner.unknown_usage_calls, 0)
        self.assertEqual(planner.wall_seconds, .75)
        self.assertFalse(planner.async_pending)
        self.assertIsNone(planner.poll_async())

    def test_all_async_entrypoints_require_creator_thread(self):
        planner = self.planner()
        errors = []
        calls = [lambda: planner.begin_async('propose', {}, [], [], 30),
                 lambda: planner.async_pending, planner.poll_async,
                 lambda: planner.cancel_async('worker'), planner.close_async]

        def worker():
            for call in calls:
                try:
                    call()
                except Exception as exc:
                    errors.append(exc)
        thread = threading.Thread(target=worker)
        thread.start()
        thread.join(2)
        self.assertEqual(len(errors), len(calls))
        self.assertTrue(all(isinstance(exc, RuntimeError) and 'creator thread' in str(exc) for exc in errors))
        self.assertEqual(planner.calls, 0)

    def test_sync_role_and_chat_cannot_mutate_pending_async_role(self):
        planner = self.planner()
        with patch.object(m, '_TransportFlight', side_effect=self.dispatch):
            planner.begin_async('propose', {}, [], [], 30.)
            with self.assertRaises(RuntimeError):
                planner.propose({}, [], [], 30.)
            with self.assertRaises(RuntimeError):
                planner._chat('planner', {})
            self.assertEqual(planner.calls, 1)

    def test_four_roles_match_existing_sync_mock_seam(self):
        cases = [
            ('propose', ({'columns': ['x']}, [], [], 30.), {'candidates': [CANDIDATE]}),
            ('propose_code', ({'columns': ['x']}, PARENT, 30.),
             {'feature_request': 'Square x', 'hypothesis': 'Observed numeric error curvature'}),
            ('code_features', ({**CANDIDATE, 'feature_request': 'Square x'}, {'columns': ['x']}, 30.), {'feature_code': CODE}),
            ('repair', ({**CANDIDATE, 'parent_id': 't000'}, 'shape mismatch', {'columns': ['x']}, 30.), {'candidate': CANDIDATE}),
        ]
        for method, args, value in cases:
            with self.subTest(method=method):
                sync, asynchronous = self.planner(), self.planner()
                with patch.object(sync, '_chat', return_value=value) as chat:
                    expected = getattr(sync, method)(*args)
                    chat.assert_called_once()
                with patch.object(m, '_TransportFlight', side_effect=self.dispatch):
                    self.assertTrue(asynchronous.begin_async(method, *args))
                    result = self.finish(asynchronous, value)
                self.assertIsNone(result['error'])
                if method == 'repair':
                    # The transport path adds a fresh request receipt; the
                    # legacy _chat mock has no real request to attest.
                    audit = result['result'].pop('evidence_audit')
                    self.assertEqual(audit['status'], 'not_required')
                    self.assertEqual(audit['request_sha256'], self.flights[-1].request.request_sha256)
                self.assertEqual(result['result'], expected)

    def test_sync_sdk_asyncmock_remains_supported(self):
        planner = self.planner()
        with patch.object(planner, '_sdk_chat', new=AsyncMock(return_value=response({'candidates': []}))) as sdk:
            self.assertEqual(planner.propose({}, [], [], 30.), [])
            sdk.assert_awaited_once()
        self.assertEqual(planner.budget_tokens, 100)

    def test_code_ast_repair_remains_owner_driven_and_sequential(self):
        planner = self.planner()
        owner = threading.get_ident()
        observed = []
        original = m.validate_feature_code

        def validation(code):
            observed.append(threading.get_ident())
            return original(code)
        with patch.object(m, '_TransportFlight', side_effect=self.dispatch), patch.object(m, 'validate_feature_code', side_effect=validation):
            planner.begin_async('code_features', {**CANDIDATE, 'feature_request': 'Square x'}, {'columns': ['x']}, 30.)
            self.assertIsNone(self.finish(planner, {'feature_code': 'def transform(X):\n    return X.mean()'}))
            self.assertEqual(len(self.flights), 2)
            second = json.loads(self.flights[-1].request.body_json)
            self.assertIn('validation_error', second['messages'][-1]['content'])
            result = self.finish(planner, {'feature_code': CODE})
        self.assertEqual(result['result']['feature_code'], CODE)
        self.assertEqual(planner.feature_codes_rejected, 1)
        self.assertEqual(planner.feature_codes_accepted, 1)
        self.assertEqual(observed, [owner, owner])

    def test_schema_correction_is_immediate_and_preserves_review_reserve(self):
        planner = self.planner(loop='adaptive')
        planner.max_calls = 3
        with patch.object(m, '_TransportFlight', side_effect=self.dispatch), patch.object(m.time, 'sleep', side_effect=AssertionError('owner slept')):
            planner.begin_async('propose', {}, [], [], 30.)
            self.assertIsNone(self.finish(planner, 'not valid JSON'))
            self.assertEqual(len(self.flights), 2)
            result = self.finish(planner, 'still invalid')
        self.assertEqual(result['result'], [])
        self.assertEqual(planner.calls, 2)
        self.assertTrue(planner._can_call('review'))
        self.assertFalse(planner.available)

    def test_additional_token_reserve_blocks_admission_but_not_final_review(self):
        planner = self.planner(loop='adaptive')
        planner.max_tokens = 10000
        planner._extra_reserved_tokens = 4000
        self.assertFalse(planner.available)
        self.assertTrue(planner._can_call('review'))
        self.assertEqual(planner.budget_status()['additional_reserved_output_tokens'], 4000)
        self.assertFalse(planner.budget_status()['can_start_codegen'])
        planner._extra_reserved_tokens = 0
        self.assertTrue(planner.available)

    def test_unknown_dispatch_charge_cannot_consume_coordinator_token_hold(self):
        planner = self.planner()
        planner.max_tokens = 6000
        planner._extra_reserved_tokens = 5000
        with patch.object(m, '_TransportFlight', side_effect=self.dispatch):
            planner.begin_async('propose', {}, [], [], 30.)
            self.assertEqual(planner.budget_tokens, 1000)
            self.flights[-1].future.set_result(m._TransportOutcome(error_type='Denied', status_code=401))
            planner.poll_async()
        self.assertEqual(planner.budget_tokens, 1000)
        self.assertEqual(planner._extra_reserved_tokens, 5000)

    def test_only_trusted_cycle_flag_credits_one_already_reserved_feedback_call(self):
        action = {'research_actions': [{'tool': 'validate_recipe_pair', 'trial_id': 't001',
            'baseline_trial_id': 't000', 'reason': 'Test measured parent gain on additional train-side folds'}],
            'candidates': []}
        history = [PARENT, {**PARENT, 'trial_id': 't001', 'score': .8, 'utility': -.8}]
        for reserved in (False, True):
            with self.subTest(reserved=reserved):
                planner = self.planner(loop='adaptive')
                planner.max_calls = 3
                planner._extra_reserved_calls = 1
                planner._cycle_feedback_reserved = reserved
                with patch.object(m, '_TransportFlight', side_effect=self.dispatch):
                    planner.begin_async('propose', {}, history, history, 30.)
                    result = self.finish(planner, action)
                self.assertEqual(result['result'], [])
                self.assertEqual(len(planner.pending_research_actions), int(reserved))
                self.assertFalse(planner.available, 'Feedback credit must not admit an HTTP retry')
                self.assertTrue(planner._can_call('review'))

    def test_only_trusted_coder_flag_credits_reserved_coder_without_unholding_retries(self):
        for reserved in (False, True):
            with self.subTest(reserved=reserved):
                planner = self.planner(loop='adaptive')
                planner.max_calls = 4
                planner._extra_reserved_calls = 2  # Coder plus subsequent feedback.
                planner._cycle_coder_reserved = reserved
                proposal = {'parent_id': 't000', 'overrides': {'feature_request': 'Square numeric x'},
                            'hypothesis': 'Observed parent improvement'}
                with patch.object(m, '_TransportFlight', side_effect=self.dispatch):
                    planner.begin_async('propose', {'columns': ['x']}, [PARENT], [PARENT], 30.)
                    result = self.finish(planner, {'candidates': [proposal]})
                self.assertEqual(len(result['result']), int(reserved))
                self.assertFalse(planner.available)
                self.assertTrue(planner._can_call('review'))

    def test_cancel_inflight_accounts_late_measured_usage_but_admits_nothing(self):
        planner = self.planner()
        with patch.object(m, '_TransportFlight', side_effect=self.dispatch):
            planner.begin_async('propose', {}, [], [], 30.)
            planner.cancel_async('new evidence supersedes snapshot')
            self.assertTrue(self.flights[-1].cancel_called)
            self.assertIsNone(planner.poll_async())
            result = self.finish(planner, {'candidates': [CANDIDATE]}, tokens=777, elapsed=1.25)
        self.assertTrue(result['cancelled'])
        self.assertIsNone(result['result'])
        self.assertEqual(planner.budget_tokens, 777)
        self.assertEqual(planner.completion_tokens, 777)
        self.assertEqual(planner.unknown_usage_calls, 0)
        self.assertEqual(planner.successful_calls, 0)
        self.assertEqual(planner.proposals_accepted, 0)
        self.assertEqual(planner.wall_seconds, 1.25)
        events = [json.loads(line) for line in (planner.work_dir / 'llm_events.jsonl').read_text().splitlines()]
        self.assertEqual([r['status'] for r in events if r['event'] == 'response'], ['cancelled'])

    def test_role_deadline_discards_completed_response_and_keeps_usage(self):
        planner = self.planner()
        with patch.object(m, '_TransportFlight', side_effect=self.dispatch):
            planner.begin_async('propose', {}, [], [], 30.)
            self.flights[-1].future.set_result(outcome({'candidates': [CANDIDATE]}, tokens=444))
            planner._async_state['deadline'] = time.monotonic() - 1
            result = planner.poll_async()
        self.assertEqual(result['cancel_reason'], 'role_deadline')
        self.assertEqual(planner.budget_tokens, 444)
        self.assertEqual(planner.proposals_accepted, 0)

    def test_close_is_nonblocking_rejects_new_roles_and_drains_unknown_usage(self):
        planner = self.planner()
        with patch.object(m, '_TransportFlight', side_effect=self.dispatch):
            planner.begin_async('propose', {}, [], [], 30.)
            self.assertIsNone(planner.close_async())
            self.assertFalse(planner.begin_async('propose', {}, [], [], 30.))
            self.flights[-1].future.set_result(m._TransportOutcome(cancelled=True, elapsed_seconds=.125))
            result = planner.poll_async()
        self.assertTrue(result['cancelled'])
        self.assertEqual(planner.budget_tokens, 3200)
        self.assertEqual(planner.unknown_usage_calls, 1)
        self.assertEqual(planner.wall_seconds, .125)

    def test_provider_failure_is_redacted_and_does_not_fallback(self):
        planner = self.planner()
        with patch.object(m, '_TransportFlight', side_effect=self.dispatch):
            planner.begin_async('propose', {}, [], [], 30.)
            self.flights[-1].future.set_result(m._TransportOutcome(error_type='AuthenticationError',
                error_message='Rejected synthetic-private-key', status_code=401, elapsed_seconds=.5))
            result = planner.poll_async()
        self.assertEqual(result['result'], [])
        self.assertEqual(len(self.flights), 1)
        self.assertTrue(planner._provider_rejected_configuration)
        self.assertEqual(planner.budget_tokens, 3200)
        self.assertNotIn('synthetic-private-key', (planner.work_dir / 'llm_events.jsonl').read_text())

    def test_sync_http_gone_or_deprecated_model_is_terminal_without_retries(self):
        class ProviderError(Exception):
            def __init__(self, status_code, message):
                super().__init__(message)
                self.status_code = status_code
        for status, message, reason in (
            (410, '{"error":{"type":"ModelDeprecated","message":"Model has been deprecated."}}', 'model_deprecated'),
            (410, 'Resource is permanently gone', 'provider_http_410_gone'),
            (None, '{"error":{"type":"ModelDeprecated"}}', 'model_deprecated'),
        ):
            with self.subTest(status=status, reason=reason):
                planner = self.planner(loop='adaptive')
                with patch.object(planner, '_sdk_chat', new=AsyncMock(side_effect=ProviderError(status, message))) as sdk, \
                        patch.object(m.time, 'sleep', side_effect=AssertionError('permanent failure retried')):
                    self.assertIsNone(planner._chat('planner', {}, remaining_seconds=30.))
                    sdk.assert_awaited_once()
                self.assertEqual(planner.calls, 1)
                self.assertEqual(planner.budget_tokens, 3200)
                self.assertFalse(planner.available)
                self.assertFalse(planner._can_call('review'))
                self.assertEqual(planner.summary()['provider_unavailable_reason'], reason)
                failure = planner._last_call_failures[-1]
                self.assertTrue(failure['permanent_provider_failure'])
                self.assertEqual(failure['http_status'], status)

    def test_real_transport_preserves_410_for_owner_terminal_classification(self):
        class ProviderGone(Exception):
            status_code = 410
        planner = self.planner()

        async def transport(request):
            raise ProviderGone('{"type":"error","error":{"type":"ModelDeprecated",'
                               '"message":"Model has been deprecated."}}')

        with patch.object(m, '_http_request', side_effect=transport):
            planner.begin_async('propose', {}, [], [], 30.)
            flight = planner._async_state['flight']
            flight.thread.join(2)
            self.assertEqual(flight.future.result().status_code, 410)
            result = planner.poll_async()
        self.assertEqual(result['result'], [])
        self.assertFalse(result['cancelled'])
        self.assertEqual(planner.calls, 1)
        self.assertTrue(planner._provider_rejected_configuration)
        self.assertEqual(planner.summary()['provider_unavailable_reason'], 'model_deprecated')
        self.assertEqual(planner._last_call_failures[-1]['http_status'], 410)
        self.assertFalse(planner.available)

    def test_async_model_deprecated_marker_overrides_otherwise_retryable_status(self):
        planner = self.planner()
        with patch.object(m, '_TransportFlight', side_effect=self.dispatch):
            planner.begin_async('propose', {}, [], [], 30.)
            self.flights[-1].future.set_result(m._TransportOutcome(error_type='ProviderError', status_code=503,
                error_message='{"error":{"type":"ModelDeprecated"}}'))
            result = planner.poll_async()
        self.assertEqual(result['result'], [])
        self.assertEqual(len(self.flights), 1)
        self.assertEqual(planner.summary()['provider_unavailable_reason'], 'model_deprecated')

    def test_unknown_method_rejected_without_consuming_budget(self):
        planner = self.planner()
        with self.assertRaises(ValueError):
            planner.begin_async('review', {}, [], [], 30.)
        self.assertEqual(planner.calls, 0)
        self.assertFalse(planner.async_pending)

    def test_real_background_thread_only_exchanges_immutable_transport(self):
        planner = self.planner()
        owner = threading.get_ident()
        transport_threads = []
        log_threads = []
        seen = threading.Event()
        original_log = planner._log

        async def transport(request):
            transport_threads.append(threading.get_ident())
            self.assertIsInstance(request, m._HTTPRequest)
            seen.set()
            return response({'candidates': [CANDIDATE]}, 222)

        def log(*args):
            log_threads.append(threading.get_ident())
            return original_log(*args)

        with patch.object(m, '_http_request', side_effect=transport), patch.object(planner, '_log', side_effect=log):
            planner.begin_async('propose', {}, [], [], 30.)
            flight = planner._async_state['flight']
            self.assertTrue(seen.wait(2))
            flight.thread.join(2)
            self.assertTrue(flight.future.done())
            self.assertEqual(planner.proposals_accepted, 0)
            self.assertEqual(planner.budget_tokens, 3200)
            result = planner.poll_async()
        self.assertEqual(len(result['result']), 1)
        self.assertTrue(all(value != owner for value in transport_threads))
        self.assertTrue(all(value == owner for value in log_threads))
        self.assertEqual(planner.budget_tokens, 222)

    def test_real_transport_coroutine_cancels_without_waiting_for_http_timeout(self):
        planner = self.planner()
        entered = threading.Event()
        exited = threading.Event()

        async def transport(request):
            entered.set()
            try:
                await asyncio.sleep(60)
            finally:
                exited.set()

        with patch.object(m, '_http_request', side_effect=transport):
            planner.begin_async('propose', {}, [], [], 30.)
            flight = planner._async_state['flight']
            self.assertTrue(entered.wait(2))
            planner.cancel_async('stop transport')
            self.assertTrue(exited.wait(2))
            flight.thread.join(2)
            result = planner.poll_async()
        self.assertTrue(result['cancelled'])
        self.assertFalse(flight.thread.is_alive())
        self.assertEqual(planner.unknown_usage_calls, 1)

    def test_transport_total_deadline_includes_a_stalling_exchange(self):
        entered = threading.Event()
        exited = threading.Event()

        async def transport(request):
            entered.set()
            try:
                await asyncio.sleep(60)
            finally:
                exited.set()
        request = m._HTTPRequest('{}', 'synthetic', 'https://invalid.example/v1', '{}',
                                 time.monotonic() + .15, 'a' * 64)
        with patch.object(m, '_http_request', side_effect=transport):
            flight = m._TransportFlight(request)
            self.assertTrue(entered.wait(2))
            flight.thread.join(2)
        self.assertFalse(flight.thread.is_alive())
        self.assertTrue(exited.is_set())
        result = flight.future.result()
        self.assertEqual(result.error_type, 'TimeoutError')
        self.assertLess(result.elapsed_seconds, 2.)


if __name__ == '__main__':
    unittest.main()
