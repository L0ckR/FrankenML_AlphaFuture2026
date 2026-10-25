"""Deterministic virtual-time coordinator tests: no HTTP, estimators or datasets."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import frankenml_async as coordinator_module
from frankenml_async import AsyncSearch
import test_async_engine_v23 as fixture


class Clock:
    def __init__(self):
        self.now = 0.

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += max(0., seconds)


class Planner:
    """Owner-polled fake transport, with explicit calls/output/final-review holds."""
    def __init__(self, clock, *, calls=1000, tokens=1000000):
        self.clock = clock
        self.max_calls, self.max_tokens = calls, tokens
        self.calls = self.budget_tokens = self.successful_calls = self.unknown_usage_calls = 0
        self._extra_reserved_calls = self._extra_reserved_tokens = 0
        self._cycle_feedback_reserved = self._cycle_coder_reserved = False
        self.api_limit_source = self.output_limit_source = "emergency_guard"
        self.enabled = True
        self.pending = None
        self.pending_research_actions = []
        self._last_successful_request = None
        self.responses = []
        self.http_intervals = []
        self.response_factory = lambda call, args, context: []
        self.api_seconds = 3.

    @property
    def available(self):
        return (self.enabled and self.calls + self._extra_reserved_calls < self.max_calls-1
                and self.budget_tokens+self._extra_reserved_tokens+256 <= self.max_tokens)

    @property
    def async_pending(self):
        return self.pending is not None

    def _review_token_reserve(self):
        return 128

    def budget_status(self):
        return {"calls_remaining": max(0, self.max_calls-self.calls),
            "output_tokens_remaining": max(0, self.max_tokens-self.budget_tokens),
            "calls_reserved_for_review": 1, "output_tokens_reserved_for_review": 128}

    def begin_async(self, method, *args, **kwargs):
        if self.pending or not self.available:
            return False
        self.calls += 1
        self.budget_tokens += 128
        self.pending = {"method": method, "args": copy.deepcopy(args), "context": copy.deepcopy(kwargs),
            "started": self.clock(), "finish": self.clock()+self.api_seconds, "cancelled": False}
        return True

    def poll_async(self):
        if not self.pending or self.clock() < self.pending["finish"]:
            return None
        current, self.pending = self.pending, None
        self.http_intervals.append((current["started"], self.clock()))
        self.pending_research_actions = []
        self._last_successful_request = {"call": self.calls}
        if current["cancelled"]:
            return {"result": None, "cancelled": True, "error": None}
        value = self.response_factory(self.calls, current["args"], current["context"])
        if isinstance(value, dict) and "research_actions" in value:
            self.pending_research_actions = value["research_actions"]
            value = []
        self.successful_calls += 1
        self.responses.append(copy.deepcopy(value))
        return {"result": value, "cancelled": False, "error": None}

    def cancel_async(self, reason):
        if self.pending:
            self.pending["cancelled"] = True
            self.pending["finish"] = self.clock()


class Engine(fixture.TinyEngine):
    def __init__(self, directory, clock, *, seconds=1000., drafts=(), trials=10000, calls=1000):
        super().__init__(directory, Planner(clock, calls=calls), trials=trials, drafts=list(drafts))
        self.clock = clock
        self.config.seconds = seconds
        self.config.trial_seconds = 20.
        self.config.budget_mode = "time"
        self.config.primary_limit_source = self.config.secondary_limit_source = "emergency_guard"
        self.config.llm_execution = "async"
        self.max_secondary_fits = 40000
        self.deadline = clock()+seconds
        self.timing = {"api_seconds": 3., "primary_seconds": 2., "secondary_fit_seconds": 1.}
        self.measured_primary_seconds = 2.
        self.measured_secondary_seconds = 1.
        self.primary_allowances = []
        self.primary_during_http = []
        self.timing_candidates = []
        self.async_search = AsyncSearch(self)

    def remaining(self):
        return self.deadline-self.clock()

    def _cycle_timing(self, candidate=None):
        self.timing_candidates.append(copy.deepcopy(candidate))
        return self.timing.copy()

    def run_trial(self, candidate, identifier, allowance):
        self.primary_allowances.append((allowance, self.remaining()))
        self.primary_during_http.append(self.planner.async_pending)
        self.clock.advance(min(allowance, self.measured_primary_seconds))
        self.async_search.worker_tick({"pid": 1, "status": "running", "elapsed_seconds": 2., "peak_rss_mb": 1.})
        if self.on_model:
            self.on_model(candidate)
        record = self.record(candidate, identifier, candidate.get("origin", "builtin"),
                             1. if candidate.get("origin") == "llm" else 9.)
        return record, None, None

    def select(self, final=False):
        # Publication policy is covered with real Engine.select in v23 tests.
        return None

    def _research_action(self, action, automatic=False):
        if action["tool"] == "inspect_trial":
            self.research_results.append({"trial_id": "cached_inspection", "status": "ok", "action": action})
            return True
        self.clock.advance(4*self.measured_secondary_seconds)
        return super()._research_action(action, automatic)


class TimeBudgetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.clock = Clock()
        self.count = 0

    def tearDown(self):
        self.tmp.cleanup()

    def engine(self, **kwargs):
        self.count += 1
        return Engine(Path(self.tmp.name)/str(self.count), self.clock, **kwargs)

    def run_search(self, e):
        with patch.object(coordinator_module.time, "sleep", side_effect=self.clock.advance):
            e.async_search.run()
        return e.async_search.summary()

    @staticmethod
    def proposals(call, args, context):
        parent = args[2][0]["trial_id"]
        return [fixture.recipe(33+2*call, parent=parent)]

    def test_time_mode_runs_more_than_72_trials_until_wall_reserve(self):
        e = self.engine(seconds=200., drafts=[fixture.recipe(n) for n in range(40, 240)])
        e.planner.enabled = False
        summary = self.run_search(e)
        self.assertGreater(len(e.records), 72)
        self.assertLess(len(e.records), e.config.max_trials)
        self.assertEqual(summary["stop_reason"], "wall_reserve")
        self.assertGreaterEqual(e.remaining(), e.reserve()+e._review_wall_reserve()+8.)
        self.assertEqual(e.planner.calls, 0)

    def test_rolling_reserves_support_more_than_two_checked_cycles_in_both_modes(self):
        for mode in ("sync", "async"):
            with self.subTest(mode=mode):
                e = self.engine(seconds=120., drafts=[])
                e.config.llm_execution = mode
                e.async_search = AsyncSearch(e)
                e.planner.response_factory = self.proposals
                summary = self.run_search(e)
                attempted = sum(r["origin"] == "llm" for r in e.records)
                self.assertGreaterEqual(attempted, 4)
                self.assertEqual(e.secondary_fits_attempted, 4*attempted)
                self.assertEqual(summary["feedback_completed"], attempted)
                self.assertGreaterEqual(sum(r["event"] == "harness_continuation_promoted" for r in e.journal.rows), 3)
                self.assertEqual(summary["execution"], mode)
                self.assertEqual(summary["stop_reason"], "wall_reserve")
                self.assertGreaterEqual(e.remaining(), e.reserve()+e._review_wall_reserve()+8.)
                self.assertTrue(all(value == 0 for value in e.async_search._held().values()))
                self.assertFalse(e.planner.async_pending)

    def test_sync_mode_never_fits_independent_builtin_during_http(self):
        for mode in ("sync", "async"):
            with self.subTest(mode=mode):
                e = self.engine(seconds=100., drafts=[fixture.recipe(n) for n in (5, 7, 9, 11)])
                e.config.llm_execution = mode
                e.async_search = AsyncSearch(e)
                e.planner.response_factory = lambda call, args, context: []
                self.run_search(e)
                self.assertEqual(any(e.primary_during_http), mode == "async")

    def test_explicit_eight_trials_and_seven_api_calls_remain_hard_caps(self):
        e = self.engine(seconds=1000., trials=8, calls=7)
        e.config.primary_limit_source = "explicit_environment"
        e.planner.api_limit_source = "explicit_environment"
        e.planner.response_factory = self.proposals
        summary = self.run_search(e)
        self.assertLessEqual(len(e.records), 8)
        self.assertLessEqual(e.planner.calls, 6, "The seventh API call belongs to final review")
        self.assertEqual(summary["stop_reason"], "api_or_output_budget")
        self.assertEqual(summary["stop_details"]["api_limit_source"], "explicit_environment")
        self.assertEqual(e.secondary_fits_attempted, 4*sum(r["origin"] == "llm" for r in e.records))
        # The explicit primary cap applies independently when the provider is absent.
        e = self.engine(seconds=1000., trials=8, drafts=[fixture.recipe(n) for n in range(40, 60)])
        e.config.primary_limit_source = "explicit_environment"
        e.planner.enabled = False
        summary = self.run_search(e)
        self.assertEqual(len(e.records), 8)
        self.assertEqual(summary["stop_reason"], "primary_limit")
        self.assertEqual(summary["stop_details"]["limit_source"], "explicit_environment")

    def test_promotion_uses_updated_slow_fit_cost_and_rejects_insufficient_wall(self):
        e = self.engine(seconds=100.)
        c = e.async_search
        self.assertTrue(c._reserve())
        previous = c.continuation.cost.totals()["wall_seconds"]
        c._release("fixture_feedback", preserve_continuation=True)
        e.timing.update(primary_seconds=40., secondary_fit_seconds=20.)
        candidate = fixture.recipe(43, parent="base")
        self.assertFalse(c._reserve(request_done=True, candidate=candidate))
        self.assertGreater(c.receipts[-1]["required"]["wall_seconds"], previous)
        self.assertIn("wall_seconds", c.receipts[-1]["insufficient"])
        self.assertEqual(e.timing_candidates[-1], candidate)
        self.assertIsNone(c.continuation)
        self.assertIsNone(c.lease)
        self.assertEqual(len(e.records), 1)

    def test_count_mode_uses_legacy_cost_and_does_not_consult_measured_timing(self):
        e = self.engine()
        e.config.budget_mode = "count"
        with patch.object(e, "_cycle_timing", side_effect=AssertionError("unexpected time estimator")):
            self.assertTrue(e.async_search._reserve())
        self.assertEqual(e.async_search._phase("primary").wall_seconds, 15.)
        e.async_search._release("cleanup")

    def test_invalid_timing_is_not_silently_treated_as_free_work(self):
        for invalid in (True, 0., -1., float("nan"), float("inf")):
            with self.subTest(invalid=invalid):
                e = self.engine()
                e.timing["primary_seconds"] = invalid
                with self.assertRaises(ValueError):
                    e.async_search._reserve()
                self.assertEqual(e.planner.calls, 0)
                self.assertEqual(len(e.records), 1)

    def test_repeated_no_progress_inspection_does_not_spin_on_feedback(self):
        e = self.engine(seconds=1000.)
        def inspect(call, args, context):
            return {"research_actions": [{"tool": "inspect_trial", "trial_id": "base", "reason": str(call)}]}
        e.planner.response_factory = inspect
        summary = self.run_search(e)
        self.assertEqual(e.planner.calls, 2)
        self.assertEqual(len(e.research_results), 1)
        self.assertEqual(summary["stop_reason"], "no_progress")
        self.assertEqual(summary["proposal_rejections"]["no_progress_research_action"], 1)
        self.assertEqual(len(e.records), 1)
        self.assertFalse(e.planner.async_pending)

    def test_empty_response_does_not_requery_unchanged_evidence(self):
        e = self.engine()
        summary = self.run_search(e)
        self.assertEqual(e.planner.calls, 1)
        self.assertEqual(summary["stop_reason"], "no_candidates")
        self.assertEqual(len([r for r in e.journal.rows if r["event"] == "harness_search_stopped"]), 1)

    def test_incomplete_api_or_secondary_cycle_reports_budget_not_no_candidates(self):
        for resource in ("api", "secondary"):
            with self.subTest(resource=resource):
                e = self.engine(calls=2 if resource == "api" else 1000)
                if resource == "secondary":
                    e.max_secondary_fits = 3
                summary = self.run_search(e)
                self.assertEqual(summary["stop_reason"], "api_or_output_budget" if resource == "api" else "secondary_limit")
                self.assertEqual(e.planner.calls, 0)
                self.assertEqual(len(e.records), 1)

    def test_storage_stop_cancels_pending_http_and_keeps_final_reserves(self):
        e = self.engine(drafts=[])
        e._search_storage_available = lambda: e.planner.calls == 0
        summary = self.run_search(e)
        self.assertEqual(summary["stop_reason"], "prediction_storage_reserve")
        self.assertEqual(e.planner.calls, 1)
        self.assertFalse(e.planner.async_pending)
        self.assertEqual(len(e.records), 1)
        self.assertEqual(e.secondary_fits_attempted, 0)
        self.assertGreaterEqual(e.remaining(), e.reserve()+e._review_wall_reserve()+8.)
        self.assertTrue(all(value == 0 for value in e.async_search._held().values()))

    def test_prediction_storage_reserve_stops_without_charging_a_trial(self):
        e = self.engine(drafts=[fixture.recipe(7)])
        e._search_storage_available = lambda: False
        summary = self.run_search(e)
        self.assertEqual(summary["stop_reason"], "prediction_storage_reserve")
        self.assertEqual(len(e.records), 1)
        self.assertEqual(e.planner.calls, 0)
        self.assertEqual(e.secondary_fits_attempted, 0)


if __name__ == "__main__":
    unittest.main()
