"""Automatic admission budgets with a fake clock/worker; no model or API calls."""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]
from frankenml_config import Config
import test_controller_v29 as fixtures


class AutomaticSecondaryBudgetTests(unittest.TestCase):
    def engine(self, directory, *, remaining=120., code=False, elapsed=1.):
        engine, folds, metadata = fixtures.ControllerContracts().engine(directory)
        engine.config = Config(seconds=120, llm=False, refit=False, ensemble=False,
            threads=1, trial_seconds=30, max_models=1, max_secondary_fits=16)
        engine._incremental_selection_enabled = True
        engine._admission_anchor_id = "base"
        # Keep the required three primary attempts, but only one challenger.
        engine.records[2].update(status="error", utility=None)
        engine.successes = engine.successes[:2]
        for record in engine.records[:2]:
            record["elapsed_seconds"] = elapsed
        if code:
            engine.records[1]["candidate"]["feature_code"] = "def transform(X):\n    return X.copy()\n"
        engine.max_secondary_fits = engine.config.max_secondary_fits
        clock = [100.]
        engine.deadline = clock[0] + remaining
        engine.remaining = lambda: engine.deadline - clock[0]
        engine.reserve = lambda: 20.
        engine._review_wall_reserve = lambda: 10.
        # Automatic checks must not recurse through planner/search allowances.
        engine._llm_allowance = Mock(side_effect=AssertionError("automatic check requested LLM allowance"))
        engine._followup_fit_reserve = Mock(side_effect=AssertionError("automatic check reserved planner follow-up"))
        return engine, clock, folds, metadata

    @contextmanager
    def worker(self, engine, clock, folds, metadata, *, fail=False, overhead=0.):
        calls = []
        def execute(candidate, trial_id, allowance, *, evaluation):
            self.assertGreater(allowance, 0.)
            self.assertLessEqual(allowance, engine.remaining() - engine.reserve() - engine._review_wall_reserve())
            calls.append((trial_id, allowance, clock[0]))
            clock[0] += allowance + (overhead if len(calls) == 1 else 0.)
            score = 1. if candidate.get("feature_code") or candidate.get("parent_id") else 2.
            return {"trial_id": trial_id, "candidate": candidate,
                    "status": "error" if fail else "ok", "score": None if fail else score}, None, None
        with patch("frankenml_engine.time.monotonic", side_effect=lambda: clock[0]), \
                patch("frankenml_engine.secondary_splits", return_value=(folds, metadata)), \
                patch.object(engine, "run_trial", side_effect=execute), \
                patch.dict("os.environ", {"FRANKEN_LLM_TOOLKIT": "1"}):
            yield calls

    def test_120_second_run_executes_canonical_pair_beyond_old_percentage_ceiling(self):
        with tempfile.TemporaryDirectory() as directory:
            engine, clock, folds, metadata = self.engine(directory)
            with self.worker(engine, clock, folds, metadata) as calls:
                self.assertTrue(engine._automatic_recipe_checks(final=False))
            result = engine.research_results[-1]
            self.assertEqual(len(calls), 4)
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["diagnostics"]["validation_audit"]["paired_folds"], 2)
            self.assertGreater(result["wall_reservations"]["tool_budget_seconds"], 120. * .20)
            self.assertEqual(result["wall_reservations"]["feedback_seconds"], 0.)
            self.assertEqual(result["wall_reservations"]["followup_fit_seconds"], 0.)
            self.assertNotIn("folds", result["action"], "this must be canonical admission")
            self.assertEqual(engine.remaining(), 80.)
            engine._llm_allowance.assert_not_called()
            engine._followup_fit_reserve.assert_not_called()

    def test_pair_and_code_ablation_have_separate_reserves_released_when_attempted(self):
        with tempfile.TemporaryDirectory() as directory:
            engine, clock, folds, metadata = self.engine(directory, code=True)
            # Four paired fits plus four ablation fits, each capped at 10s.
            self.assertEqual(engine._search_reserve(), 20. + 10. + 80.)
            with self.worker(engine, clock, folds, metadata) as calls:
                self.assertTrue(engine._automatic_recipe_checks(final=False))
                self.assertEqual(engine.research_results[-1]["tool"], "validate_recipe_pair")
                self.assertEqual(engine._search_reserve(), 20. + 10. + 40.)
                self.assertTrue(engine._automatic_recipe_checks(final=False))
                self.assertEqual(engine.research_results[-1]["tool"], "ablate_feature_code")
                self.assertEqual(engine._search_reserve(), 30.)
                for _ in range(3):
                    self.assertFalse(engine._automatic_recipe_checks(final=False))
            self.assertEqual(len(engine.research_results), 2)
            self.assertLessEqual(len(calls), 8)
            self.assertEqual(len(calls), sum(result["actual_model_fits"] for result in engine.research_results))
            self.assertGreaterEqual(engine.remaining(), 30.)

    def test_short_remaining_budget_scales_every_fit_and_preserves_finalization(self):
        with tempfile.TemporaryDirectory() as directory:
            engine, clock, folds, metadata = self.engine(directory, remaining=61.)
            with self.worker(engine, clock, folds, metadata) as calls:
                self.assertTrue(engine._automatic_recipe_checks(final=False))
            self.assertEqual(len(calls), 4)
            self.assertEqual([cap for _, cap, _ in calls], [4.75] * 4)
            self.assertEqual(engine.remaining(), 42.)
            self.assertGreaterEqual(engine.remaining(), engine.reserve() + engine._review_wall_reserve() + 10.)

    def test_protected_finalization_prevents_an_action_or_terminal_unavailable_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            engine, clock, folds, metadata = self.engine(directory, remaining=60.)
            with self.worker(engine, clock, folds, metadata) as calls:
                for _ in range(3):
                    self.assertFalse(engine._automatic_recipe_checks(final=False))
            self.assertEqual(calls, [])
            self.assertEqual(engine.research_results, [])
            # A released reservation can admit the same canonical comparison.
            engine._review_wall_reserve = lambda: 0.
            with self.worker(engine, clock, folds, metadata) as calls:
                self.assertTrue(engine._automatic_recipe_checks(final=False))
            self.assertEqual(len(calls), 4)

    def test_failed_canonical_check_is_terminal_and_releases_its_reserve(self):
        with tempfile.TemporaryDirectory() as directory:
            engine, clock, folds, metadata = self.engine(directory)
            with self.worker(engine, clock, folds, metadata, fail=True) as calls:
                self.assertTrue(engine._automatic_recipe_checks(final=False))
                for _ in range(3):
                    self.assertFalse(engine._automatic_recipe_checks(final=False))
            self.assertEqual(len(calls), 4)
            self.assertEqual(len(engine.research_results), 1)
            self.assertEqual(engine.research_results[0]["status"], "unavailable")
            self.assertEqual(engine._search_reserve(), 30.)

    def test_elapsed_worker_overhead_prevents_launching_another_unaffordable_fit(self):
        with tempfile.TemporaryDirectory() as directory:
            engine, clock, folds, metadata = self.engine(directory, remaining=61.)
            with self.worker(engine, clock, folds, metadata, overhead=12.) as calls:
                self.assertTrue(engine._automatic_recipe_checks(final=False))
            # The first fit leaves only 4.25s of the 21s tool budget. A second
            # 4.75s allowance cannot fit; retain explicit missing folds instead.
            self.assertEqual(len(calls), 1)
            result = engine.research_results[-1]
            self.assertEqual(result["status"], "unavailable")
            self.assertEqual(result["actual_model_fits"], 1)
            self.assertEqual(len(result["evaluations"]["candidate"]), 2)
            self.assertEqual(len(result["evaluations"]["baseline"]), 2)
            self.assertGreater(engine.remaining(), 30.)

    def test_small_dispatch_overhead_does_not_strand_the_last_canonical_fold(self):
        with tempfile.TemporaryDirectory() as directory:
            engine, clock, folds, metadata = self.engine(directory, remaining=61.)
            with self.worker(engine, clock, folds, metadata, overhead=.1) as calls:
                self.assertTrue(engine._automatic_recipe_checks(final=False))
            self.assertEqual(len(calls), 4)
            self.assertEqual(engine.research_results[-1]["diagnostics"]["validation_audit"]["paired_folds"], 2)
            self.assertGreaterEqual(engine.remaining(), 40.)

    def test_real_refit_reserve_composes_with_code_checks_without_recursion(self):
        with tempfile.TemporaryDirectory() as directory:
            engine, _, _, _ = self.engine(directory, code=True)
            engine.config = replace(engine.config, refit=True)
            del engine.reserve  # Exercise Engine.reserve and real eligibility pools.
            refit = engine.reserve()
            self.assertGreater(refit, 0.)
            self.assertEqual(engine._search_reserve(), refit + 10. + 80.)
            self.assertEqual(engine._refit_reservation_pool, ["base"])
            engine._llm_allowance.assert_not_called()

    def test_explicit_fit_limit_cannot_be_exceeded_or_retried_forever(self):
        with tempfile.TemporaryDirectory() as directory:
            engine, clock, folds, metadata = self.engine(directory)
            engine.secondary_fits_attempted = engine.max_secondary_fits - 1
            with self.worker(engine, clock, folds, metadata) as calls:
                self.assertTrue(engine._automatic_recipe_checks(final=False))
                self.assertFalse(engine._automatic_recipe_checks(final=False))
            self.assertEqual(len(calls), 1)
            self.assertEqual(engine.secondary_fits_attempted, engine.max_secondary_fits)
            self.assertEqual(engine.research_results[-1]["status"], "unavailable")
            self.assertEqual(engine._search_reserve(), 30.)


if __name__ == "__main__":
    unittest.main()
