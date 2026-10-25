"""Engine selection/reserve contracts with synthetic predictions, no fits/API."""
import copy
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"),
               str(Path(__file__).resolve().parent)]
import frankenml_engine as module
from frankenml_metrics import score_predictions
import test_confirmation_engine_v20 as fixtures


class EngineSelectionV26Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.e = fixtures.selection_engine(self.tmp.name, confirmed=False)
        self.e.config = replace(self.e.config, ensemble=True, refit=True, max_models=2,
                                seconds=3600, budget_mode="time", max_secondary_fits=8)
        self.e._incremental_selection_enabled = True
        self.e._ensemble_champions = {}
        self.e.records, self.e.successes = [], []
        self.e.best_state = None
        self.e.available = 1000.
        self.e.deadline = 1000.
        self.e.remaining = lambda: self.e.available
        self.e.secondary_fits_attempted = 0
        self.e.max_secondary_fits = 8

    def tearDown(self):
        self.tmp.cleanup()

    def append(self, error, *, family="lightgbm", elapsed=10., origin="builtin", parent=None):
        i = len(self.e.records)
        candidate = {"family": family, "params": {"num_leaves": 15 + 2*i}, "features": {}}
        if origin != "builtin":
            candidate.update(origin=origin, parent_id=parent)
        prediction = self.e.y_valid + np.asarray(error)
        score = score_predictions(self.e.y_valid, prediction, "rmse")
        record = {"trial_id": f"trial_{i}", "status": "ok", "origin": origin,
            "candidate": candidate, "score": score, "utility": -score,
            "elapsed_seconds": elapsed, "actual_training_rows": len(self.e.train_idx),
            "best_iteration": 10, "split_hash": "primary"}
        self.e.records.append(record)
        self.e.successes.append((record, prediction, np.full(2, float(np.mean(error)))))
        self.e.confirmation_predictions[record["trial_id"]] = (
            self.e.task.y[self.e.confirmation_idx] + float(np.mean(error)))
        return i

    @staticmethod
    def member_ids(state):
        return {member["trial_id"] for member in state["members"]}

    def test_complementary_champion_survives_top_eight_crowding_and_finalization(self):
        self.append(1.); self.append(-1.)
        first = self.e.select()
        self.assertAlmostEqual(first["score"], 0.)
        for error in np.linspace(.9, .1, 12):
            self.append(error)
            current = self.e.select()
            self.assertAlmostEqual(current["score"], 0.)
            self.assertEqual(self.member_ids(current), {"trial_0", "trial_1"})
        self.assertNotIn(0, self.e._builtin_finalists())
        self.assertNotIn(1, self.e._builtin_finalists())
        with patch.object(module, "supervised_confirmation_decision") as held_out:
            final = self.e.select(final=True)
        self.assertFalse(held_out.called, "Pure champion changes must not open confirmation labels")
        self.assertEqual(self.member_ids(final), {"trial_0", "trial_1"})
        self.assertAlmostEqual(final["score"], 0.)
        saved = json.loads((self.e.directory / "ensemble_champion_builtin.json").read_text())
        self.assertFalse(saved["confirmation_labels_used"])

    def test_append_cache_maps_noncontiguous_indices_and_does_not_reprocess_all_history(self):
        for error in (4., 1., 3., -1.):
            self.append(error)
        first = self.e._champion_selection({1, 3}, "builtin")
        np.testing.assert_allclose(first["weights"], [0., .5, 0., .5])
        for error in np.linspace(.9, .2, 10):
            index = self.append(error)
            self.e._champion_selection({1, 3, *range(4, index+1)}, "builtin")
        new = self.append(.1)
        original = module.incremental_ensemble
        with patch.object(module, "incremental_ensemble", wraps=original) as increment:
            result = self.e._champion_selection({1, 3, *range(4, new+1)}, "builtin")
            cached = self.e._champion_selection({1, 3, *range(4, new+1)}, "builtin")
        self.assertEqual(increment.call_count, 1)
        # Active two, one newly appended and (at most) old best-single sentinel.
        self.assertLessEqual(len(increment.call_args.args[1]), 4)
        self.assertEqual(result["single_best_index"], new)
        np.testing.assert_allclose(result["weights"][[1, 3]], [.5, .5])
        self.assertEqual(np.count_nonzero(result["weights"]), 2)
        np.testing.assert_array_equal(result["weights"], cached["weights"])

    def test_revoked_eligibility_removes_previously_weighted_child(self):
        self.append(1.)
        self.append(-1., origin="llm", parent="trial_0")
        self.e.research_results = [fixtures.paired(self.e.records[1], self.e.records[0])]
        pure, allowed = self.e._selection_pools()
        self.assertEqual(pure, {0}); self.assertEqual(allowed, {0, 1})
        previous = self.e._champion_selection(allowed, "eligible")
        self.assertAlmostEqual(previous["score"], 0.)
        # A trusted state revision is independent of the ensemble cache. The
        # cache must rebuild on the actual new admissible IDs, not keep weight.
        with patch.object(self.e, "_cached_decision_state", return_value={}), \
                patch.object(module, "candidate_decision", return_value={
                    "state": "rejected", "eligible_for_final_comparison": False}):
            pure, allowed = self.e._selection_pools()
            current = self.e._champion_selection(allowed, "eligible")
        self.assertEqual(allowed, {0})
        np.testing.assert_array_equal(current["weights"], [1., 0.])
        self.assertAlmostEqual(current["score"], 1.)
        self.assertEqual(self.e._ensemble_champions["eligible"]["ids"], ("trial_0",))

    def test_reserve_uses_actual_compositions_not_unused_expensive_family(self):
        self.append(1.); self.append(-1.)
        self.e.select()
        self.append(20., family="catboost", elapsed=1000.)
        value = self.e.reserve()
        expected = sum(self.e._refit_cost_estimates[name] for name in ("trial_0", "trial_1")) + 15.
        self.assertGreaterEqual(value, expected)
        self.assertLess(value, 100.)
        self.assertNotIn("trial_2", self.e._refit_reservation_pool)
        self.assertGreater(self.e._refit_cost_estimates["trial_2"], value)
        self.assertTrue(all("trial_2" not in row for row in self.e._refit_reservation_compositions))

    def test_unaffordable_confirmed_llm_proposal_cannot_open_sealed_comparison(self):
        self.append(1., elapsed=5.)
        self.append(.1, elapsed=1000., origin="llm", parent="trial_0")
        self.e.research_results = [fixtures.paired(self.e.records[1], self.e.records[0])]
        self.e.reserve()
        self.e.available = 100.
        self.assertTrue(self.e._selection_affordable({"weights": np.array([1., 0.])}))
        self.assertFalse(self.e._selection_affordable({"weights": np.array([0., 1.])}))
        with patch.object(module, "supervised_confirmation_decision", return_value={
                "accepted": True, "reason": "must_not_be_called"}) as held_out:
            final = self.e.select(final=True)
        self.assertFalse(held_out.called)
        self.assertEqual(self.member_ids(final), {"trial_0"})
        self.assertTrue(self.e._selection_affordable(final))

    def test_cost_uses_measured_training_rows_and_exact_affordability_boundary(self):
        self.append(.5, elapsed=20.)
        self.e.records[0]["actual_training_rows"] = 100
        self.e.reserve()
        cost = self.e._refit_cost_estimates["trial_0"]
        self.assertEqual(cost, 100.)
        option = {"weights": np.array([1.])}
        self.e.available = cost + 10.
        self.assertTrue(self.e._selection_affordable(option))
        self.e.available -= .01
        self.assertFalse(self.e._selection_affordable(option))

    def test_reserve_is_maximum_attainable_composition_not_sum_of_two_alternatives(self):
        self.append(1.)
        self.append(.1, origin="llm", parent="trial_0")
        self.e.research_results = [fixtures.paired(self.e.records[1], self.e.records[0])]
        value = self.e.reserve()
        self.assertEqual(value, 40., "Two alternative singleton refits are not one two-model blend")
        self.assertEqual(set(self.e._refit_reservation_pool), {"trial_0", "trial_1"})

    def test_unaffordable_pure_champion_is_not_replaced_by_weaker_refittable_anchor(self):
        self.append(3., elapsed=5.)
        for error in np.linspace(2., 1., 10):
            self.append(error, elapsed=1000.)
        self.assertNotIn(0, self.e._builtin_finalists())
        self.e.reserve()
        self.e.available = 100.
        with patch.object(module, "supervised_confirmation_decision") as held_out:
            final = self.e.select(final=True)
        self.assertFalse(held_out.called)
        self.assertEqual(self.member_ids(final), {"trial_10"})
        self.assertAlmostEqual(final["score"], 1.)
        self.assertFalse(self.e._selection_affordable(final),
            "Finalization must retain trained predictions rather than weaken the pure baseline")

    def test_pending_check_budget_and_dispatch_share_strongest_unchecked_positive_queue(self):
        self.append(1.)
        self.append(1.2, elapsed=1000., origin="llm", parent="trial_0")
        for error in (.9, .8, .7, .6, .5):
            self.append(error, origin="llm", parent="trial_0")
        status = {self.e.records[3]["candidate"]["params"]["num_leaves"]: "secondary_confirmed",
                  self.e.records[4]["candidate"]["params"]["num_leaves"]: "rejected"}
        def decision(candidate, state):
            value = status.get(candidate["params"]["num_leaves"], "primary_only")
            return {"state": value, "eligible_for_final_comparison": value == "secondary_confirmed"}
        folds = [{"fold_id": "a"}, {"fold_id": "b"}]
        with patch.object(self.e, "_cached_decision_state", return_value={}), \
                patch.object(self.e, "_decision_state", return_value={}), \
                patch.object(module, "candidate_decision", side_effect=decision), \
                patch.object(self.e, "_secondary_plan", return_value=(folds, {})), \
                patch.object(self.e, "reserve", return_value=30.), \
                patch.object(self.e, "_review_wall_reserve", return_value=180.), \
                patch.object(self.e, "_research_action", return_value=True) as research:
            queue = self.e._pending_final_recipe_checks()
            self.assertEqual([r["trial_id"] for r in queue], ["trial_6", "trial_5"])
            self.assertEqual(self.e._search_reserve(), 354.)
            self.e._automatic_recipe_checks(final=True)
        self.assertEqual([call.args[0]["trial_id"] for call in research.call_args_list],
                         ["trial_6", "trial_5"])

    def test_final_check_never_dispatches_known_incomplete_pair_capacity(self):
        self.append(1.)
        self.append(.5, origin="llm", parent="trial_0")
        self.e.secondary_fits_attempted = 6
        with patch.object(self.e, "_secondary_plan", return_value=([{}, {}], {})), \
                patch.object(self.e, "_research_action", return_value=True) as research:
            self.e._automatic_recipe_checks(final=True)
        self.assertFalse(research.called, "Two physical slots cannot complete the requested four-fit check")


if __name__ == "__main__":
    unittest.main()
