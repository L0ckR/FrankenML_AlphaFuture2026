"""Virtual-time search after a full LLM cycle becomes unaffordable."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import frankenml_async as coordinator_module
from frankenml_harness import builtin_allowance
import test_async_time_budget_v24 as fixture


class AllowanceTests(unittest.TestCase):
    def test_final_and_both_live_cycle_holds_cannot_be_borrowed(self):
        self.assertEqual(builtin_allowance(50., 100., 30., active_cycle_seconds=40.), 22.)
        self.assertEqual(builtin_allowance(50., 77., 30., active_cycle_seconds=40.), 0.)
        self.assertEqual(builtin_allowance(50., -1., 30.), 0.)
        self.assertEqual(builtin_allowance(5., 100., 30.), 5.)

    def test_invalid_envelopes_never_create_free_work(self):
        for key in ("trial_seconds", "wall_remaining", "final_reserve_seconds", "active_cycle_seconds"):
            for invalid in (True, float("nan"), float("inf")):
                kwargs = dict(trial_seconds=20., wall_remaining=100., final_reserve_seconds=30.,
                              active_cycle_seconds=10.)
                kwargs[key] = invalid
                with self.subTest(key=key, value=invalid), self.assertRaises(ValueError):
                    builtin_allowance(**kwargs)
        with self.assertRaises(ValueError):
            builtin_allowance(20., 100., -1.)


class ResidualSearchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.clock = fixture.Clock()

    def tearDown(self):
        self.tmp.cleanup()

    def engine(self):
        e = fixture.Engine(Path(self.tmp.name)/"run", self.clock, seconds=90.,
            drafts=[fixture.fixture.recipe(n) for n in range(40, 100)])
        e.timing["api_seconds"] = 100.
        return e

    def run_search(self, e):
        with patch.object(coordinator_module.time, "sleep", side_effect=self.clock.advance):
            e.async_search.run()
        return e.async_search.summary()

    def test_no_affordable_llm_cycle_still_uses_unreserved_builtin_budget(self):
        e = self.engine()
        # Includes actual final checks in addition to refit and final review.
        e._search_reserve = lambda: 30.
        summary = self.run_search(e)
        self.assertGreater(len(e.records), 10)
        self.assertEqual(e.planner.calls, 0)
        self.assertEqual(summary["residual_builtin"]["physical_primary_attempts"], len(e.records)-1)
        self.assertEqual(summary["residual_builtin"]["entries"], 1)
        self.assertGreaterEqual(e.remaining(), 38.)
        events = [r for r in e.journal.rows if r["event"] == "harness_residual_builtin_mode"]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["final_reserve_seconds"], 30.)
        self.assertFalse(e.planner.async_pending)
        self.assertEqual(e.secondary_fits_attempted, 0)

    def test_new_measured_evidence_can_reopen_full_cycle_after_residual_mode(self):
        e = self.engine()
        e.planner.response_factory = fixture.TimeBudgetTests.proposals
        def update_cost(candidate):
            if candidate.get("origin") != "llm":
                e.timing["api_seconds"] = 3.
        e.on_model = update_cost
        summary = self.run_search(e)
        self.assertGreaterEqual(summary["residual_builtin"]["physical_primary_attempts"], 1)
        self.assertGreater(summary["feedback_completed"], 0)
        llm = [r for r in e.records if r["origin"] == "llm"]
        self.assertTrue(llm)
        self.assertEqual(e.secondary_fits_attempted, 4*len(llm))
        self.assertGreaterEqual(e.remaining(), e.reserve()+e._review_wall_reserve()+8.)
        self.assertFalse(e.planner.async_pending)
        self.assertTrue(all(value == 0 for value in e.async_search._held().values()))


if __name__ == "__main__":
    unittest.main()
