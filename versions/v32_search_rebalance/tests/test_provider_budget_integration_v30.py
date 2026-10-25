"""Owner/transport deadline integration with synthetic responses and clock.

No credentials are read, no HTTP is dispatched and no estimator is fitted.
"""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
import frankenml_llm as llm
from frankenml_engine import Engine
from test_llm_recovery_and_recipes import response


class ProviderBudgetIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.env = patch.dict(os.environ, {"OPENAI_API_KEY": "synthetic-key", "OPENAI_MODEL": "mimo-v2-pro",
            "OPENAI_BASE_URL": "https://opencode.ai/inference/go/openai/v1"}, clear=True)
        self.env.start(); self.addCleanup(self.env.stop)
        self.now = 100.
        self.clock = patch.object(llm.time, "monotonic", side_effect=lambda: self.now)
        self.clock.start(); self.addCleanup(self.clock.stop)
        self.planner = llm.Planner({"task_type": "regression", "metric": "rmse"},
            Path(self.directory.name), 5000., loop="adaptive")

    def owner(self, deadline=300.):
        engine = Engine.__new__(Engine)
        engine.remaining = lambda: deadline - self.now
        # These are owner reserves, independent of request-policy defaults.
        engine._search_reserve = Mock(return_value=50.)
        engine._followup_fit_reserve = Mock(return_value=30.)
        return engine

    def test_schema_correction_shares_owner_allowance_and_preserves_fit_reserve(self):
        owner = self.owner()
        self.planner.deadline = 300.
        allowance = owner._llm_allowance()
        started, requests = self.now, []
        async def malformed(body, timeout):
            requests.append((self.now, timeout))
            self.now += min(60., timeout)
            return response("{broken")
        with patch.object(self.planner, "_sdk_chat", AsyncMock(side_effect=malformed)), \
                patch.object(llm.time, "sleep", side_effect=AssertionError("Owner must not sleep")):
            self.assertIsNone(self.planner._chat("planner", {}, system="JSON", remaining_seconds=allowance))
        self.assertEqual(len(requests), 2)
        self.assertLessEqual(self.now - started, allowance)
        for dispatch, timeout in requests:
            self.assertLessEqual(dispatch + timeout, started + allowance)
        self.assertGreaterEqual(owner.remaining(), 50. + 30. + 8.)
        self.assertFalse(self.planner._provider_rejected_configuration)

    def test_large_owner_allowance_does_not_multiply_role_deadline_by_schema_retries(self):
        started, timeouts = self.now, []
        async def malformed(body, timeout):
            timeouts.append(timeout)
            self.now += timeout
            return response("{broken")
        with patch.object(self.planner, "_sdk_chat", AsyncMock(side_effect=malformed)):
            self.assertIsNone(self.planner._chat("planner", {}, system="JSON", remaining_seconds=600.))
        self.assertLessEqual(self.now - started, 150.)
        self.assertTrue(all(0 < value <= 120. for value in timeouts))
        self.assertLessEqual(sum(timeouts), 150.)

    def test_absolute_global_deadline_bounds_http_even_if_owner_overestimates(self):
        self.planner.deadline = self.now + 12.
        timeouts = []
        async def timeout(body, allowance):
            timeouts.append(allowance)
            self.now += allowance
            raise TimeoutError("synthetic total deadline")
        with patch.object(self.planner, "_sdk_chat", AsyncMock(side_effect=timeout)) as sdk:
            self.assertIsNone(self.planner._chat("planner", {}, system="JSON", remaining_seconds=600.))
            self.assertIsNone(self.planner._chat("review", {}, system="JSON", remaining_seconds=600.))
        self.assertEqual(sdk.await_count, 1)
        self.assertLessEqual(timeouts[0], 11.)
        self.assertLessEqual(self.now, self.planner.deadline - 1.)

    def test_recovered_slow_provider_gets_full_probe_and_unchanged_evidence_resumes(self):
        timeouts = []
        async def transport(body, timeout):
            timeouts.append(timeout)
            if len(timeouts) == 1:
                self.now += timeout
                raise TimeoutError("synthetic outage")
            # A healthy provider takes 100 seconds: shortened probes must not
            # repeatedly censor this response after a transient outage.
            if timeout < 100.:
                self.now += timeout
                raise TimeoutError("recovery probe too short")
            self.now += 100.
            return response()
        with patch.object(self.planner, "_compact_payload", return_value={"observed_facts": []}), \
                patch.object(self.planner, "_sdk_chat", AsyncMock(side_effect=transport)) as sdk, \
                patch.object(llm.time, "sleep", side_effect=AssertionError("Owner must not sleep")):
            self.assertEqual(self.planner.propose({}, [], [], 180., evidence_key="same"), [])
            cooldown = self.planner.recovery_status()["next_retry_seconds"]
            self.assertGreater(cooldown, 0.)
            for _ in range(3):
                self.assertEqual(self.planner.propose({}, [], [], 180., evidence_key="same"), [])
            self.assertEqual(sdk.await_count, 1)
            self.assertEqual(self.planner.planning_attempt_status()["attempts_for_evidence"], 0)
            self.now += cooldown + .01
            self.assertTrue(self.planner.planning_attempt_status()["retry_allowed"])
            self.assertEqual(self.planner.propose({}, [], [], 180., evidence_key="same"), [])
        self.assertEqual(sdk.await_count, 2)
        self.assertGreaterEqual(timeouts[1], 100.)
        self.assertEqual(self.planner.successful_calls, 1)
        self.assertEqual(self.planner.planning_attempt_status()["status"], "empty")

    def test_repeated_timeouts_have_wall_budget_and_recover_without_lifetime_call_cap(self):
        started, calls = self.now, []
        async def timeout(body, allowance):
            calls.append(allowance)
            self.now += allowance
            raise TimeoutError("synthetic outage")
        with patch.object(self.planner, "_sdk_chat", AsyncMock(side_effect=timeout)):
            for _ in range(4):
                self.assertIsNone(self.planner._chat("planner", {}, system="JSON", remaining_seconds=180.))
                snapshot = self.planner.recovery_status()
                self.assertGreater(snapshot["next_retry_seconds"], 0.)
                self.now += snapshot["next_retry_seconds"] + .01
        policy = self.planner._request_policy
        self.assertEqual(len(calls), 4)
        self.assertTrue(all(value <= 120. + 1e-8 for value in calls))
        self.assertLessEqual(sum(calls), policy.capacity_seconds +
            (self.now - started) * policy.refill_per_second + .001)
        self.assertTrue(self.planner.available)
        self.assertFalse(self.planner._provider_rejected_configuration)
        self.assertEqual(self.planner.max_calls, sys.maxsize)

    def test_planning_failed_wall_cannot_consume_independent_final_review(self):
        async def timeout(body, allowance):
            self.now += allowance
            raise TimeoutError("synthetic outage")
        with patch.object(self.planner, "_sdk_chat", AsyncMock(side_effect=timeout)):
            self.assertIsNone(self.planner._chat("planner", {}, system="JSON", remaining_seconds=180.))
        self.now += self.planner.recovery_status("review")["next_retry_seconds"] + .01
        self.assertFalse(self.planner.available)
        self.assertTrue(self.planner._can_call("review"))
        review = {"summary": "Synthetic evidence review", "evidence_claims": []}
        requested = []
        async def recovered(body, timeout):
            requested.append(timeout)
            self.now += 3.
            return response(json.dumps(review))
        with patch.object(self.planner, "_sdk_chat", AsyncMock(side_effect=recovered)):
            actual = self.planner._chat("review", {}, system="JSON", remaining_seconds=25.)
        self.assertEqual(actual, review)
        self.assertEqual(requested, [25.])
        self.assertFalse(self.planner.available)

    def test_actual_mimo_route_sets_completion_limit_without_model_or_reasoning_change(self):
        async def capture(body, timeout):
            self.assertEqual(body["model"], "mimo-v2-pro")
            self.assertGreaterEqual(body["max_completion_tokens"], 128)
            self.assertLessEqual(body["max_completion_tokens"], 8192)
            self.assertNotIn("max_tokens", body)
            self.assertNotIn("thinking", body)
            self.assertNotIn("reasoning_effort", body)
            self.assertLessEqual(timeout, 120.)
            return response()
        with patch.object(self.planner, "_sdk_chat", AsyncMock(side_effect=capture)) as sdk:
            self.assertEqual(self.planner._chat("planner", {}, system="JSON"), {"candidates": []})
        self.assertEqual(sdk.await_count, 1)

    def test_other_provider_does_not_inherit_mimo_wire_parameter(self):
        with patch.dict(os.environ, {"OPENAI_BASE_URL": "https://invalid.example/v1", "OPENAI_MODEL": "synthetic"}):
            planner = llm.Planner(self.planner.task, Path(self.directory.name) / "other", 5000.)
        async def capture(body, timeout):
            self.assertNotIn("max_tokens", body)
            self.assertNotIn("max_completion_tokens", body)
            return response()
        with patch.object(planner, "_sdk_chat", AsyncMock(side_effect=capture)):
            self.assertEqual(planner._chat("planner", {}, system="JSON"), {"candidates": []})


if __name__ == "__main__":
    unittest.main()
