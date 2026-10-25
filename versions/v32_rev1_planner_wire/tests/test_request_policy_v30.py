"""Offline wall-budget/provider contract regressions; no API or model fits."""
import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import frankenml_llm as llm
from frankenml_request_policy import RequestPolicy
from frankenml_providers import completion_limit_parameter, request_parts, response_parts


def response(text='{"candidates":[]}', finish="stop"):
    return {"choices": [{"message": {"content": text}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 300,
                      "completion_tokens_details": {"reasoning_tokens": 180}}}


class WallPolicyTests(unittest.TestCase):
    def test_failed_wall_bound_refills_but_success_does_not_erase_debt(self):
        policy = RequestPolicy(0.)
        self.assertEqual(policy.request_seconds("planner", 0., 150.), 120.)
        policy.record("planner", 120., 120., failed=True)
        self.assertEqual(policy.next_retry_seconds("planner", 120.), 600.)
        policy.record("review", 130., 10., failed=False)
        self.assertGreater(policy.next_retry_seconds("planner", 130.), 0.)
        self.assertEqual(policy.request_seconds("planner", 720., 900.), 120.)
        policy.record("planner", 820., 100., failed=False)
        self.assertEqual(policy.failed_wall_seconds, 120.)
        # Returning a healthy 100-second answer remains possible after recovery.
        self.assertEqual(policy.request_seconds("planner", 820., 1000.), 120.)

    def test_actual_cancellation_overrun_retains_debt_and_review_is_independent(self):
        policy = RequestPolicy(0.)
        policy.record("planner", 200., 200., failed=True, cancelled=True)
        self.assertEqual(policy.failed_wall_seconds, 200.)
        self.assertEqual(policy.cancelled_wall_seconds, 200.)
        self.assertGreater(policy.next_retry_seconds("planner", 200.), 1200.)
        self.assertEqual(policy.request_seconds("review", 200., 265.), 65.)

    def test_deadline_and_caller_allowance_are_never_extended(self):
        policy = RequestPolicy(10.)
        for remaining in (0., 1., 15., 75., 900.):
            end = policy.role_deadline("planner", 10., 90., remaining)
            self.assertLessEqual(end, 89.)
            self.assertLessEqual(end, 10. + remaining)
            self.assertLessEqual(policy.request_seconds("planner", 10., end), max(0., end-10.))
        self.assertEqual(policy.role_deadline("planner", 10., 900., float("nan")), 10.)

    def test_many_failures_obey_wall_credit_without_permanent_disable(self):
        policy = RequestPolicy(0.)
        now = 0.
        for _ in range(8):
            now += policy.next_retry_seconds("planner", now)
            allowed = policy.request_seconds("planner", now, now + 150.)
            self.assertEqual(allowed, 120.)
            now += allowed
            policy.record("planner", now, allowed, failed=True)
            self.assertLessEqual(policy.failed_wall_seconds, 180. + .1*now + 1e-8)
        now += policy.next_retry_seconds("planner", now)
        self.assertEqual(policy.request_seconds("planner", now, now+150.), 120.)


class ProviderCapabilityTests(unittest.TestCase):
    def test_actual_mimo_routes_use_only_documented_output_parameter(self):
        for base, field in (("https://opencode.ai/inference/go/openai/v1", "max_completion_tokens"),
                ("https://opencode.ai/zen/go/v1", "max_completion_tokens"),
                ("https://api.xiaomimimo.com/v1", "max_completion_tokens")):
            with self.subTest(base=base):
                parameter = completion_limit_parameter(base, "mimo-v2.6-flash")
                self.assertEqual(parameter, field)
                body, _ = request_parts("chat_completions", "mimo-v2.6-flash", "secret", "s",
                    "schema", "facts", 8192, output_limit_parameter=parameter)
                self.assertEqual(body[field], 8192)
                self.assertEqual(set(body), {"model", "messages", field})
        self.assertIsNone(completion_limit_parameter("https://proxy.invalid/v1", "mimo-v2.6-flash"))
        self.assertIsNone(completion_limit_parameter("https://opencode.ai/zen/go/v1", "other-model"))

    def test_only_counts_of_reasoning_enter_diagnostics(self):
        raw = response()
        raw["choices"][0]["message"]["reasoning_content"] = "private reasoning never logged"
        parts = response_parts(raw, "chat_completions")
        self.assertEqual(parts["reasoning_tokens"], 180)
        self.assertNotIn("private reasoning", json.dumps(parts))

    def test_total_transport_deadline_cancels_a_still_active_exchange(self):
        cancelled = []
        kwargs_seen = []

        class Client:
            def __init__(self, **kwargs):
                kwargs_seen.append(kwargs)
                self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))
            async def __aenter__(self):
                return self
            async def __aexit__(self, *args):
                return False
            async def create(self, **kwargs):
                try:
                    while True:
                        await asyncio.sleep(.005)
                finally:
                    cancelled.append(True)

        request = llm._HTTPRequest('{}', 'synthetic', 'https://invalid.example', '{}',
                                  time.monotonic()+.04, 'synthetic')
        with patch.dict(sys.modules, {"openai": types.SimpleNamespace(AsyncOpenAI=Client)}):
            with self.assertRaises(TimeoutError):
                asyncio.run(llm._http_request(request))
        self.assertEqual(cancelled, [True])
        self.assertEqual(kwargs_seen[0]["max_retries"], 0)


class PlannerDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {"OPENAI_API_KEY": "synthetic-key",
            "OPENAI_MODEL": "mimo-v2.6-flash",
            "OPENAI_BASE_URL": "https://opencode.ai/inference/go/openai/v1"}, clear=True)
        self.env.start()
        self.now = 100.
        self.clock = patch.object(llm.time, "monotonic", side_effect=lambda: self.now)
        self.clock.start()
        self.planner = llm.Planner({"task_type": "classification", "metric": "macro_f1"},
            Path(self.temp.name), 2000., loop="adaptive")

    def tearDown(self):
        self.clock.stop()
        self.env.stop()
        self.temp.cleanup()

    def events(self):
        return [json.loads(row) for row in (Path(self.temp.name)/"llm_events.jsonl").read_text().splitlines()]

    def test_timeout_receipt_keeps_actual_charge_unknown_latency_and_wire_bound(self):
        async def fail(body, timeout):
            self.assertEqual(body["max_completion_tokens"], 8192)
            self.now += timeout
            raise TimeoutError("synthetic")
        with patch.object(self.planner, "_sdk_chat", fail):
            self.assertIsNone(self.planner._chat("planner", {}, system="JSON", remaining_seconds=180.))
        outcomes = [r for r in self.events() if r["event"] == "request_outcome"]
        self.assertEqual(outcomes[0]["status"], "error")
        self.assertEqual(outcomes[0]["elapsed_seconds"], 120.)
        self.assertGreater(outcomes[0]["recovery"]["next_retry_seconds"], 0.)
        wire = next(r for r in self.events() if r["event"] == "request")
        self.assertEqual(wire["requested_output_tokens"], 8192)
        self.assertIsNone(wire["time_to_first_byte_seconds"])
        self.assertEqual(self.planner.budget_tokens, 8192)
        self.assertNotIn("synthetic-key", json.dumps(self.events()))

    def test_length_stopped_valid_json_is_never_accepted_as_complete(self):
        with patch.object(self.planner, "_sdk_chat", AsyncMock(return_value=response(finish="length"))):
            self.assertIsNone(self.planner._chat("planner", {}, system="JSON"))
        self.assertEqual(self.planner.successful_calls, 0)
        self.assertEqual(self.planner.truncated_responses, 3)
        self.assertTrue(self.planner._can_call("review"))

    def test_expensive_schema_correction_uses_only_funded_existing_role_remainder(self):
        seen = []
        async def exchange(body, timeout):
            seen.append(timeout)
            self.now += 100. if len(seen) == 1 else 20.
            return response("malformed" if len(seen) == 1 else '{"candidates":[]}')
        with patch.object(self.planner, "_sdk_chat", exchange):
            self.assertEqual(self.planner._chat("planner", {}, system="JSON"), {"candidates": []})
        self.assertEqual(seen, [120., 50.])
        self.assertEqual(self.planner._request_policy.failed_wall_seconds, 100.)

    def test_failed_wall_cooldown_retains_semantic_retry_for_owner(self):
        async def fail(body, timeout):
            self.now += timeout
            raise TimeoutError("synthetic")
        with patch.object(self.planner, "_sdk_chat", fail):
            self.assertEqual(self.planner.propose({}, [], [], 180., evidence_key="0:0"), [])
        self.assertTrue(self.planner._planning_status["retry_allowed"])
        self.assertFalse(self.planner.planning_attempt_status()["retry_allowed"])
        self.now += self.planner.recovery_status()["next_retry_seconds"] + .001
        self.assertTrue(self.planner.planning_attempt_status()["retry_allowed"])
        self.assertEqual(self.planner.planning_attempt_status()["attempts_for_evidence"], 0)

    def test_packing_preserves_full_column_schema_and_exact_delivered_facts(self):
        schema = [{"name": "column_"+str(i), "dtype": "float64", "role": "numeric"} for i in range(90)]
        payload = {"profile": {"schema": schema, "dictionary": "repeated "*18000},
                   "evidence": [{"trial_id": "t1", "status": "ok", "score": .5}],
                   "parent_ids": ["t1"]}
        packed = self.planner._bound_context_payload(payload, "planner")
        self.assertEqual(packed["profile"]["schema"], schema)
        self.assertIn({"fact_id": "t1:score", "value": .5}, packed["observed_facts"])
        self.assertLess(len(json.dumps(packed)), len(json.dumps(payload)))


if __name__ == "__main__":
    unittest.main()
