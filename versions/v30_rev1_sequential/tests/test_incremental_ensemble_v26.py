"""Incremental convex selection on synthetic predictions, no model fitting."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_ensemble import incremental_ensemble
from frankenml_metrics import score_predictions


class IncrementalEnsembleTests(unittest.TestCase):
    def test_complementary_champion_survives_many_better_singles(self):
        y = np.zeros(40)
        predictions = [y + 1, y - 1] + [y + error for error in np.linspace(.9, .1, 12)]
        first = incremental_ensemble(y, predictions[:2], "rmse", max_models=2)
        self.assertEqual(first["score"], 0.)
        np.testing.assert_allclose(first["weights"], [.5, .5])
        final = incremental_ensemble(y, predictions, "rmse", max_models=2,
                                     initial_weights=first["weights"], new_indices=list(range(2, 14)))
        self.assertEqual(final["score"], 0.)
        np.testing.assert_array_equal(final["weights"][:2], first["weights"])
        self.assertFalse(final["weights"][2:].any())
        self.assertEqual(final["single_best_index"], 13)
        self.assertGreater(final["single_best_score"], final["score"])

    def test_one_pass_and_appended_updates_are_equivalent(self):
        rng = np.random.default_rng(123)
        y = rng.normal(size=75)
        predictions = [y + rng.normal(size=len(y)) for _ in range(8)]
        full = incremental_ensemble(y, predictions, "mae", max_models=3)
        current = incremental_ensemble(y, predictions[:1], "mae", max_models=3)
        for index in range(1, len(predictions)):
            previous_score = current["score"]
            current = incremental_ensemble(y, predictions[:index+1], "mae", max_models=3,
                                           initial_weights=current["weights"], new_indices=[index])
            self.assertLessEqual(current["score"], previous_score + 1e-12)
            self.assertLessEqual(np.count_nonzero(current["weights"]), 3)
        np.testing.assert_allclose(full["prediction"], current["prediction"], atol=1e-14)
        np.testing.assert_allclose(full["weights"], current["weights"], atol=1e-14)

    def test_full_slots_can_replace_member_without_discarding_champion(self):
        y = np.zeros(30); predictions = [y - 3, y + 1, y - 1]
        result = incremental_ensemble(y, predictions, "rmse", max_models=2,
                                      initial_weights=[.5, .5], new_indices=[2])
        self.assertEqual(result["score"], 0.)
        np.testing.assert_allclose(result["weights"], [0., .5, .5])

    def test_rare_class_complementarity_is_retained_on_tied_new_single(self):
        y = np.r_[np.zeros(80, dtype=int), np.ones(15, dtype=int), np.full(5, 2)]
        a = np.tile([.8, .1, .1], (len(y), 1)); b = a.copy()
        a[y == 1] = [.1, .8, .1]; b[y == 1] = [.6, .35, .05]
        a[y == 2] = [.6, .05, .35]; b[y == 2] = [.1, .1, .8]
        first = incremental_ensemble(y, [a, b], "macro_f1", max_models=2)
        self.assertEqual(first["score"], 1.)
        self.assertGreater(first["score"], first["single_best_score"])
        perfect = np.eye(3)[y]
        final = incremental_ensemble(y, [a, b, perfect], "macro_f1", max_models=2,
                                     initial_weights=first["weights"], new_indices=[2])
        self.assertEqual(final["score"], 1.)
        np.testing.assert_array_equal(final["weights"], np.r_[first["weights"], 0.])
        np.testing.assert_allclose(final["prediction"].sum(axis=1), 1.)

    def test_unlisted_prediction_does_not_enter_champion_or_single_best(self):
        y = np.arange(40.)
        predictions = [y + 1, y.copy(), y + .5]
        result = incremental_ensemble(y, predictions, "rmse", initial_weights=[1., 0., 0.],
                                      new_indices=[2])
        self.assertEqual(result["single_best_index"], 2)
        self.assertEqual(result["weights"][1], 0.)
        self.assertEqual(result["score"], .5)
        unchanged = incremental_ensemble(y, predictions, "rmse", initial_weights=[1.], new_indices=[])
        self.assertEqual(unchanged["single_best_index"], 0)
        np.testing.assert_array_equal(unchanged["weights"], [1., 0., 0.])

    def test_ranking_passes_query_groups_and_keeps_valid_maximize_direction(self):
        y = np.tile([0., 1., 2.], 10); groups = np.repeat(np.arange(10), 3)
        predictions = [-y, y.copy(), np.zeros(len(y))]
        result = incremental_ensemble(y, predictions, "ndcg_at_3", max_models=2, groups=groups)
        self.assertEqual(result["single_best_index"], 1)
        self.assertAlmostEqual(result["score"], 1.)
        self.assertEqual(result["score"], score_predictions(y, result["prediction"], "ndcg_at_3", groups=groups))

    def test_single_slot_and_invalid_inputs_fail_explicitly(self):
        y = np.zeros(12); predictions = [y + 1, y + .5]
        result = incremental_ensemble(y, predictions, "rmse", max_models=1)
        np.testing.assert_array_equal(result["weights"], [0., 1.])
        invalid = [dict(initial_weights=[0., 0.]), dict(initial_weights=[-1., 2.]),
                   dict(initial_weights=[2., 0.]), dict(initial_weights=[np.nan, 0.]),
                   dict(initial_weights=[True, False]), dict(initial_weights=[[1., 0.]]),
                   dict(initial_weights=[.5, .5], max_models=1), dict(new_indices=[1, 0]),
                   dict(new_indices=[1, 1]), dict(new_indices=[True]), dict(new_indices=[2]),
                   dict(new_indices=[]), dict(max_models=0), dict(max_models=6), dict(max_models=True)]
        for options in invalid:
            with self.subTest(options=options), self.assertRaises(ValueError):
                incremental_ensemble(y, predictions, "rmse", **options)
        for malformed in ([], [np.zeros(11)], [np.full(12, np.nan)], [np.ones((12, 2))]):
            with self.subTest(predictions=malformed), self.assertRaises(ValueError):
                incremental_ensemble(y, malformed, "rmse")

    def test_inputs_not_mutated_and_ties_keep_seed(self):
        y = np.arange(20.); predictions = [y + 1, y + 1]
        weights = np.array([.3, .7]); copies = [p.copy() for p in predictions]
        result = incremental_ensemble(y, predictions, "rmse", initial_weights=weights, new_indices=[1])
        np.testing.assert_array_equal(weights, [.3, .7])
        np.testing.assert_array_equal(result["weights"], weights)
        for actual, before in zip(predictions, copies):
            np.testing.assert_array_equal(actual, before)


if __name__ == "__main__":
    unittest.main()
