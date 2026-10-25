"""Train-only feature/search contracts; no predictive estimator or API calls."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_features import FeatureBuilder, feature_search_profile
from frankenml_search import ExperimentGraph, sanitize


def recipe(*, features=None, family="lightgbm", **extra):
    return sanitize({"family": family, "params": {}, "features": features or {}, **extra})


def measured(name, candidate, utility):
    return {"trial_id": name, "candidate": candidate, "status": "ok", "utility": utility,
            "elapsed_seconds": 1., "origin": candidate.get("origin", "builtin")}


class TrainOnlyNormalizationTests(unittest.TestCase):
    def graph(self):
        graph = ExperimentGraph("classification", "macro_f1", "portfolio", 29, llm_loop="adaptive")
        graph.drafts = []
        return graph

    def test_external_no_op_rejected_before_any_fit(self):
        graph = self.graph()
        train = pd.DataFrame({"x": [1., 2., 3.], "y": [4., 5., 7.]})
        graph.set_feature_profile(feature_search_profile(train))
        parent = recipe()
        graph.observe(measured("parent", parent, .5))
        proposal = recipe(features={"missing_count": True, "missing_indicators": True, "frequency": True,
                                    "category_interactions": True},
                          parent_id="parent", origin="llm")
        self.assertEqual(graph.enqueue([proposal]), 0)
        rejection = graph.last_enqueue_rejections[0]
        self.assertEqual(rejection["reason"], "seen_duplicate")
        self.assertFalse(rejection["parent_effective_diff"]["semantic_change"])
        self.assertTrue(proposal["features"]["missing_count"], "normalization must not mutate caller input")
        audit = graph.feature_normalization_summary()
        self.assertIn("missing_count", audit["removed_controls"])
        a = FeatureBuilder(parent["features"], "lightgbm").fit_transform(train)
        b = FeatureBuilder(proposal["features"], "lightgbm").fit_transform(train)
        pd.testing.assert_frame_equal(a, b)

    def test_uninformative_drafts_are_skipped_without_marking_a_new_fit(self):
        graph = self.graph()
        graph.set_feature_profile(feature_search_profile(pd.DataFrame({"x": [1., 2., 3.]})))
        parent = recipe()
        graph.mark_seen(parent)
        graph.drafts = [recipe(features={"missing_count": True}), recipe(features={"frequency_encoding": True})]
        before = set(graph._semantic_seen)
        self.assertIsNone(graph.next(.1, 100.))
        self.assertEqual(graph._semantic_seen, before)

    def test_missing_nonfinite_and_partly_numeric_strings_keep_controls(self):
        for frame in (pd.DataFrame({"x": [1., np.nan, 3.]}),
                      pd.DataFrame({"x": [1., np.inf, 3.]}),
                      pd.DataFrame({"x": ["1", "2", "unknown"]})):
            graph = self.graph()
            graph.set_feature_profile(feature_search_profile(frame))
            candidate = recipe(features={"missing_count": True, "missing_indicators": True})
            self.assertEqual(graph.normalize_candidate(candidate), candidate)
            self.assertNotEqual(graph.semantic_fingerprint(candidate), graph.semantic_fingerprint(recipe()))

    def test_code_profiles_are_scoped_and_can_update_seen_aliases(self):
        graph = self.graph()
        profile = feature_search_profile(pd.DataFrame({"x": [1., 2., 3.]}))
        graph.set_feature_profile(profile)
        code = "def transform(df):\n    return df\n"
        with_count = recipe(features={"missing_count": True}, feature_code=code)
        self.assertEqual(graph.normalize_candidate(with_count), with_count)
        graph.observe(measured("code", with_count, .6))
        plain = recipe(feature_code=code)
        self.assertFalse(graph.is_seen(plain))
        graph.set_feature_profile(profile, feature_code=code)
        self.assertTrue(graph.is_seen(plain))
        another = recipe(features={"missing_count": True}, feature_code=code + "\n")
        self.assertEqual(graph.normalize_candidate(another), another)

    def test_unmaterialized_or_fitted_transforms_and_explicit_constants_keep_controls(self):
        graph = self.graph()
        graph.set_feature_profile(feature_search_profile(pd.DataFrame({"x": [1., 2., 3.]})))
        # These cases can introduce missingness after the profiled input, or
        # explicitly opt out of pruning; the graph must not infer equivalence.
        for candidate in (
            {"family": "lightgbm", "features": {"missing_count": True}, "feature_request": "add a feature"},
            {"family": "lightgbm", "features": {"missing_count": True, "fitted_transforms": [{"kind": "group"}]}},
            {"family": "lightgbm", "features": {"missing_count": True, "temporal_history": {"lags": 1}}},
            {"family": "lightgbm", "features": {"missing_count": True, "parse_datetimes": True}},
            {"family": "lightgbm", "features": {"missing_count": True, "numeric_coercion_threshold": 0}},
            recipe(features={"missing_count": True, "drop_constant": False}),
        ):
            self.assertEqual(graph.normalize_candidate(candidate), candidate)

    def test_profile_rejects_validation_or_unspecified_scope(self):
        graph = self.graph()
        with self.assertRaisesRegex(ValueError, "training-input-only"):
            graph.set_feature_profile({"missing_count_informative": False, "scope": "validation"})

    def test_screening_release_removes_prefit_alias_after_profile_normalization(self):
        graph = self.graph()
        original = recipe(features={"missing_count": True})
        graph.mark_seen(original)
        graph.set_feature_profile(feature_search_profile(pd.DataFrame({"x": [1., 2., 3.]})))
        normalized = graph.normalize_candidate(original)
        self.assertTrue(graph.release_unattempted(normalized))
        self.assertFalse(graph.is_seen(original))
        self.assertFalse(graph.is_seen(normalized))

    def test_full_four_candidate_planner_batch_is_queued(self):
        graph = self.graph()
        for i, family in enumerate(("extra_trees", "catboost", "histgb")):
            graph.observe(measured("warmup" + str(i), recipe(family=family), .5))
        proposals = [recipe(params={"n_estimators": 240 + i * 40}) for i in range(5)]
        self.assertEqual(graph.enqueue(proposals[:4]), 4)
        self.assertEqual(graph.pending_count, 4)
        self.assertEqual(graph.last_enqueue_rejections, [])
        self.assertEqual(graph.enqueue(proposals[4:]), 0)
        self.assertEqual(graph.last_enqueue_rejections[0]["reason"], "queue_full")
        first = graph.next(.2, 200.)
        graph.observe(measured("first", first, .5))
        self.assertEqual(graph.enqueue(proposals[4:]), 1)
        self.assertEqual(graph.pending_count, 4)


class GeneratedConstantTests(unittest.TestCase):
    def test_pruned_train_schema_is_frozen_when_inference_values_change(self):
        train = pd.DataFrame({"x": [1., 2., 4.], "inverse": [1., .5, .25], "kind": ["a", "b", "c"]})
        config = {"missing_count": True, "frequency": True,
                  "pairwise": [{"left": "x", "right": "inverse", "op": "product"}]}
        builder = FeatureBuilder(config, "lightgbm").fit(train)
        names = builder.display_feature_names_
        self.assertNotIn("row::missing_count", names)
        self.assertNotIn("frequency::kind", names)
        self.assertNotIn("product::1:x::inverse", names)
        dropped = builder.metadata()["dropped_generated_columns"]
        self.assertIn("row::missing_count", dropped)
        self.assertIn("frequency::kind", dropped)
        self.assertIn("product::1:x::inverse", dropped)
        shifted = pd.DataFrame({"x": [np.nan, 8.], "inverse": [.1, 4.], "kind": ["new", "a"]})
        self.assertEqual(list(builder.transform(train)), list(builder.transform(shifted)))
        self.assertEqual(builder.display_feature_names_, names)

    def test_explicit_keep_constants_is_respected(self):
        frame = pd.DataFrame({"x": [1., 2., 3.]})
        builder = FeatureBuilder({"missing_count": True, "drop_constant": False}).fit(frame)
        self.assertIn("row::missing_count", builder.display_feature_names_)
        self.assertEqual(builder.metadata()["dropped_generated_columns"], [])

    def test_all_constant_inputs_keep_stable_bias_schema(self):
        builder = FeatureBuilder({"missing_count": True}, "linear").fit(pd.DataFrame({"x": [2., 2., 2.]}))
        output = builder.transform(pd.DataFrame({"x": [np.nan, 7.]}))
        self.assertEqual(builder.display_feature_names_, ["__bias__"])
        np.testing.assert_array_equal(output.to_numpy(), np.zeros((2, 1)))


class ExpansionValidationGateTests(unittest.TestCase):
    def graph(self, policy="portfolio"):
        graph = ExperimentGraph("classification", "macro_f1", policy, 29, llm_loop="adaptive")
        graph.drafts = []
        graph.observe(measured("code", recipe(feature_code="def transform(df):\n    return df", origin="llm"), .9))
        graph.observe(measured("builtin", recipe(family="extra_trees"), .6))
        graph.observe(measured("other", recipe(family="catboost"), .5))
        return graph

    def test_denied_high_score_parent_does_not_starve_builtin_tuning(self):
        for policy in ("portfolio", "graph", "greedy"):
            graph = self.graph(policy)
            graph.set_expansion_gate(lambda row: {"allowed": row["trial_id"] != "code",
                "reason": "exact_code_ablation_required"}, revision=1)
            candidate = graph.next(.3, 200.)
            self.assertIsNotNone(candidate)
            self.assertNotEqual(candidate.get("parent_id"), "code")
            self.assertFalse(candidate.get("feature_code"), "cross-branch transfer must respect the gate too")
            audit = graph.expansion_summary()["validation_gate"]
            self.assertEqual(audit["deferred_parent_count"], 1)
            self.assertEqual(audit["deferred_reasons"], {"exact_code_ablation_required": 1})

    def test_all_deferred_is_finite_and_validation_revision_reopens_search(self):
        graph = self.graph()
        allowed = set()
        gate = lambda row: {"allowed": row["trial_id"] in allowed, "reason": "secondary_required"}
        graph.set_expansion_gate(gate, revision=1)
        before = set(graph._semantic_seen)
        for _ in range(3):
            graph.set_expansion_gate(gate, revision=1)
            self.assertIsNone(graph.next(.2, 200.))
            self.assertFalse(graph.has_pending_expansion)
        self.assertEqual(graph._semantic_seen, before)
        self.assertEqual(graph.expansion_summary()["last_scan"]["status"], "validation_deferred")
        allowed.add("code")
        graph.set_expansion_gate(gate, revision=2)
        candidate = graph.next(.2, 200.)
        self.assertEqual(candidate["parent_id"], "code")

    def test_deferred_parents_do_not_block_drafts_or_external_proposals(self):
        graph = self.graph()
        graph.set_expansion_gate(lambda row: False, revision=1)
        external = recipe(family="histgb", origin="llm", params={})
        self.assertEqual(graph.enqueue([external]), 1)
        self.assertEqual(graph.next(.2, 200.)["family"], "histgb")
        graph.drafts = [recipe(family="knn")]
        self.assertEqual(graph.next(.2, 200.)["family"], "knn")
        self.assertIsNone(graph.next(.2, 200.))
        self.assertFalse(graph.has_pending_expansion)

    def test_gate_error_is_audited_and_does_not_busy_loop(self):
        graph = self.graph()
        def broken(_):
            raise RuntimeError("unavailable decision state")
        graph.set_expansion_gate(broken, revision=1)
        self.assertIsNone(graph.next(.2, 200.))
        self.assertFalse(graph.has_pending_expansion)
        self.assertEqual(graph.expansion_summary()["validation_gate"]["deferred_reasons"],
                         {"validation_gate_error:RuntimeError": 3})

    def test_same_validation_revision_preserves_fair_expansion_progress(self):
        graph = ExperimentGraph("regression", "rmse", "portfolio", 29, llm_loop="adaptive")
        graph.drafts = []
        for i in range(5):
            graph.observe(measured("top" + str(i), recipe(params={"n_estimators": 200 + i * 40}), 1. - i * .01))
        graph.observe(measured("extra", recipe(family="extra_trees"), .7))
        graph.observe(measured("cat", recipe(family="catboost"), .6))
        for parent in graph.ranked()[:5]:
            for candidate in graph._mutations(parent, graph.ranked()):
                graph.mark_seen(candidate)
        gate = lambda _: True
        graph.set_expansion_gate(gate, revision=1)
        first = graph.next(.2, 200.)
        graph.set_expansion_gate(gate, revision=1)
        second = graph.next(.2, 200.)
        self.assertEqual((first["parent_id"], second["parent_id"]), ("extra", "cat"))

    def test_new_validation_revision_can_close_pending_expansion(self):
        graph = self.graph()
        graph.set_expansion_gate(lambda _: True, revision=1)
        self.assertIsNotNone(graph.next(.2, 200.))
        graph.set_expansion_gate(lambda _: False, revision=2)
        self.assertIsNone(graph.next(.2, 200.))
        self.assertFalse(graph.has_pending_expansion)

    def test_observing_primary_child_preserves_same_family_parent_rotation(self):
        graph = ExperimentGraph("regression", "rmse", "portfolio", 29, llm_loop="adaptive")
        graph.drafts = []
        for i in range(5):
            graph.observe(measured("top" + str(i), recipe(params={"n_estimators": 200 + i * 40}), 1. - i * .01))
        graph.observe(measured("extra_a", recipe(family="extra_trees", params={"n_estimators": 200}), .7))
        graph.observe(measured("extra_b", recipe(family="extra_trees", params={"n_estimators": 300}), .6))
        for parent in graph.ranked()[:5]:
            for candidate in graph._mutations(parent, graph.ranked()):
                graph.mark_seen(candidate)
        gate = lambda _: True
        graph.set_expansion_gate(gate, revision=("anchor", ("extra_a", "extra_b")))
        first = graph.next(.2, 200.)
        graph.observe(measured("new_primary", first, .1))
        graph.set_expansion_gate(gate, revision=("anchor", ("extra_a", "extra_b")))
        second = graph.next(.2, 200.)
        self.assertEqual((first["parent_id"], second["parent_id"]), ("extra_a", "extra_b"))


if __name__ == "__main__":
    unittest.main()
