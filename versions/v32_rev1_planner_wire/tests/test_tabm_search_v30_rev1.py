"""Search scheduling contracts for the first optional TabM proposal.

Synthetic metadata only: no model fits, provider requests or external data.
"""
import copy
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_search import COLD_COST_SECONDS, FAMILIES, PARAMS, ExperimentGraph, sanitize
from frankenml_tabm import TABM_PARAMS


def recipe(family="tabm", **extra):
    return sanitize({"family": family, "params": {}, "features": {}, **extra})


def record(identity, candidate, elapsed, *, utility=.5):
    return {"trial_id": identity, "candidate": candidate, "status": "ok", "utility": utility,
            "elapsed_seconds": elapsed, "origin": candidate.get("origin", "builtin")}


def ensemble(method="blend", *, oof=False):
    spec = {"method": method, "members": [
        {"trial_id": "neural", "recipe": {"family": "tabm", "params": {}, "features": {}}},
        {"trial_id": "linear", "recipe": {"family": "linear", "params": {}, "features": {}}}]}
    if method == "stack":
        spec.update(folds=2, meta={"kind": "ridge", "alpha": 1.})
    else:
        spec["weights"] = [.5, .5]
        if oof:
            spec.update(weight_mode="oof", folds=3)
    return sanitize({"family": "llm_ensemble", "ensemble": spec})


class TabMSearchContracts(unittest.TestCase):
    def graph(self, task="regression", *, warm=False):
        graph = ExperimentGraph(task, "rmse" if task == "regression" else "macro_f1",
            "portfolio", 301, llm_loop="adaptive")
        graph.drafts = []
        if warm:
            for i, leaves in enumerate((15, 31, 63)):
                graph.observe(record("base" + str(i), recipe("lightgbm", params={"num_leaves": leaves}), 20.))
        return graph

    def test_every_advertised_family_has_a_finite_positive_cold_cost(self):
        self.assertEqual(set(PARAMS), FAMILIES)
        self.assertEqual(set(COLD_COST_SECONDS), FAMILIES - {"llm_ensemble"})
        graph = self.graph()
        for family in sorted(COLD_COST_SECONDS):
            with self.subTest(family=family):
                cost = graph.expected_cost(recipe(family))
                self.assertTrue(math.isfinite(cost))
                self.assertGreater(cost, 0.)
        self.assertEqual(graph.expected_cost(recipe()), 120.)

    def test_first_queued_llm_tabm_reaches_next_on_both_supervised_tasks(self):
        for task in ("regression", "classification"):
            with self.subTest(task=task):
                graph = self.graph(task, warm=True)
                proposed = recipe(origin="llm", parent_id=None,
                    params={"learning_rate": .002, "k": 4, "d_block": 32, "max_epochs": 50})
                before = copy.deepcopy(proposed)
                self.assertEqual(graph.enqueue([proposed]), 1)
                selected = graph.next(.5, 150.)  # Exactly the existing 80% cost threshold.
                self.assertEqual(selected, proposed)
                self.assertEqual(selected["origin"], "llm")
                self.assertEqual(graph.pending_count, 0)
                self.assertEqual(len(graph.records), 3, "Search admission is not a training claim")
                self.assertEqual(proposed, before)

    def test_unaffordable_first_tabm_remains_available_for_later_allowance(self):
        graph = self.graph(warm=True)
        proposed = recipe(origin="llm", parent_id=None)
        self.assertEqual(graph.enqueue([proposed]), 1)
        selected = graph.next(.5, 149.)
        self.assertTrue(selected is None or selected["family"] != "tabm")
        self.assertFalse(graph.is_seen(proposed))
        self.assertEqual(graph.pending_count, 1)
        self.assertEqual(graph.next(.5, 150.)["family"], "tabm")

    def test_recent_usable_measured_costs_replace_the_prior(self):
        graph = self.graph()
        for i, elapsed in enumerate((12., 24., 36., 48.)):
            graph.records.append(record(str(i), recipe(), elapsed))
        for i, elapsed in enumerate((None, "180", True, False, 0., -1., float("nan"), float("inf"), 10 ** 400)):
            graph.records.append(record("invalid" + str(i), recipe(), elapsed))
        self.assertAlmostEqual(graph.expected_cost(recipe()), 36.)
        graph.records.append({**record("failed_fit", recipe(), 60.), "status": "timeout"})
        self.assertAlmostEqual(graph.expected_cost(recipe()), 60.,
            msg="A recent timed-out fit is a lower bound, not a completed cheap observation")

    def test_invalid_timings_fall_back_and_cannot_break_parent_ranking(self):
        graph = self.graph()
        invalid = (None, "180", True, -1., 0., float("nan"), float("inf"), 10 ** 400)
        graph.records = [record(str(i), recipe(), value, utility=.5 + i * .01)
                         for i, value in enumerate(invalid)]
        self.assertEqual(graph.expected_cost(recipe()), COLD_COST_SECONDS["tabm"])
        self.assertIn(graph._parent(graph.ranked(), .5), graph.records)

    def test_unknown_family_never_receives_a_fallback_or_historical_cost(self):
        graph = self.graph()
        graph.records = [record("unsupported", {"family": "unknown_model"}, 5.)]
        for candidate in ({"family": "unknown_model"}, {}, None):
            with self.subTest(candidate=candidate), self.assertRaisesRegex(ValueError, "Unsupported candidate family"):
                graph.expected_cost(candidate)
        self.assertEqual(graph.enqueue([{"family": "unknown_model", "params": {}, "features": {}}]), 0)
        self.assertEqual(graph.last_enqueue_rejections[0]["reason"], "invalid_candidate")

    def test_tabm_fixed_blend_stack_and_oof_cost_every_underlying_fit(self):
        graph = self.graph()
        base = COLD_COST_SECONDS["tabm"] + COLD_COST_SECONDS["linear"]
        self.assertEqual(graph.expected_cost(ensemble()), base)
        self.assertEqual(graph.expected_cost(ensemble("stack")), 3 * base)
        self.assertEqual(graph.expected_cost(ensemble(oof=True)), 4 * base)

    def test_ensemble_uses_exact_member_timing_before_family_average(self):
        graph = self.graph()
        graph.records = [record("neural", recipe(), 55.), record("other_neural", recipe(), 15.),
                         record("linear", recipe("linear"), 7.)]
        self.assertAlmostEqual(graph.expected_cost(recipe()), 35.)
        self.assertEqual(graph.expected_cost(ensemble()), 62.)
        graph.records[0]["elapsed_seconds"] = float("nan")
        self.assertEqual(graph.expected_cost(ensemble()), 22.)
        graph.records[0]["elapsed_seconds"] = True
        self.assertEqual(graph.expected_cost(ensemble()), 22.)

    def test_finite_extreme_timing_cannot_overflow_cost_or_parent_ranking(self):
        graph = self.graph()
        graph.records = [record("neural", recipe(), sys.float_info.max),
            record("other_neural", recipe(), sys.float_info.max),
            record("linear", recipe("linear"), sys.float_info.max)]
        self.assertEqual(graph.expected_cost(recipe()), sys.float_info.max)
        self.assertEqual(graph.expected_cost(ensemble("stack")), sys.float_info.max)
        self.assertIn(graph._parent(graph.ranked(), .5), graph.records)

    def test_tabm_generic_mutations_preserve_neural_params_and_validation_gate(self):
        graph = self.graph()
        candidate = recipe(origin="llm", params={"learning_rate": .002, "dropout": .2,
            "max_epochs": 30, "k": 4, "d_block": 32})
        parent = record("neural", candidate, 15.)
        original = copy.deepcopy(parent)
        graph.observe(parent)
        variants = graph._mutations(parent, [parent])
        self.assertTrue(variants)
        for child in variants:
            self.assertEqual(child["family"], "tabm")
            self.assertEqual(child["params"], candidate["params"])
            self.assertLessEqual(set(child["params"]), TABM_PARAMS)
            self.assertEqual(child["parent_id"], "neural")
            self.assertNotEqual(graph.semantic_fingerprint(child), graph.semantic_fingerprint(candidate))
        self.assertEqual(parent, original)
        graph.set_expansion_gate(lambda row: {"allowed": False, "reason": "pending_validation"}, revision=1)
        self.assertEqual(graph._mutations(parent, [parent]), [])

    def test_normalization_and_effective_identity_cover_all_ordinary_families(self):
        for family in sorted(FAMILIES - {"llm_ensemble"}):
            if family in {"kmeans", "minibatch_kmeans", "gaussian_mixture"}:
                task, metric = "clustering", "silhouette"
            elif family in {"anomaly_ensemble", "isolation_forest", "ecod", "lof"}:
                task, metric = "anomaly_detection", "roc_auc"
            elif family.endswith("_ranker"):
                task, metric = "ranking", "ndcg_at_10"
            else:
                task, metric = "classification", "macro_f1"
            with self.subTest(family=family):
                graph = ExperimentGraph(task, metric, "portfolio", 301)
                candidate = recipe(family)
                normalized = graph.normalize_candidate(candidate)
                self.assertEqual(normalized["family"], family)
                self.assertTrue(graph.effective_config(normalized))
                self.assertEqual(graph.semantic_fingerprint(candidate), graph.semantic_fingerprint(normalized))


if __name__ == "__main__":
    unittest.main()
