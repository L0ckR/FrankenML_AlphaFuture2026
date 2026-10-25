"""Execution-equivalent proposals must not spend another training slot."""
from pathlib import Path
import copy
import sys
import time
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_candidates import effective_config, effective_diff, semantic_fingerprint
from frankenml_journal import fingerprint
from frankenml_features import FeatureBuilder
from frankenml_search import ExperimentGraph, sanitize
from frankenml_text import SparseTextEncoder, fit_sparse_linear


def candidate(family="text_linear", params=None, features=None, **extra):
    return sanitize({"family": family, "params": params or {}, "features": features or {}, **extra})


class EffectiveCandidateTests(unittest.TestCase):
    def test_implicit_text_default_is_rejected_before_a_second_fit(self):
        graph = ExperimentGraph("classification", "roc_auc", "graph", 9, llm_loop="adaptive")
        parent = candidate(features={"text_columns": ["review"]})
        graph.observe({"trial_id": "parent", "candidate": parent, "status": "ok", "utility": .8})
        proposal = copy.deepcopy(parent)
        proposal.update(parent_id="parent", hypothesis="Lower document frequency", origin="llm")
        proposal["features"]["text_min_df"] = 2
        self.assertNotEqual(fingerprint(parent), fingerprint(proposal))
        self.assertEqual(graph.enqueue([proposal]), 0)
        rejected = graph.last_enqueue_rejections[0]
        self.assertEqual(rejected["reason"], "seen_duplicate")
        self.assertFalse(rejected["parent_effective_diff"]["semantic_change"])
        self.assertEqual(rejected["effective_config"]["features"]["text_min_df"], 2)
        proposal["features"]["text_min_df"] = 1
        self.assertEqual(graph.enqueue([proposal]), 1)

    def test_text_default_and_irrelevant_alpha_reproduce_same_real_fit(self):
        frame = pd.DataFrame({"review": [
            "bright exciting movie with wonderful acting" if i % 2 else "boring terrible movie with wooden acting"
            for i in range(40)], "amount": np.arange(40) % 5})
        y = np.arange(40) % 2
        a = candidate(params={"C": 2, "max_iter": 60}, features={"text_columns": ["review"]})
        b = copy.deepcopy(a)
        b["params"]["alpha"] = 300
        b["features"].update(text_min_df=2, text_char_max_features=999, row_aggregates=True)
        # The executor's text encoder ignores ordinary tabular row aggregates;
        # character vocabulary size is inactive when character ngrams are off.
        self.assertEqual(semantic_fingerprint(a, task_type="classification"),
                         semantic_fingerprint(b, task_type="classification"))
        predictions = []
        for c in (a, b):
            encoder = SparseTextEncoder(c["features"])
            matrix = encoder.fit_transform(frame)
            model, _, _ = fit_sparse_linear(matrix, y, task_type="classification", params=c["params"],
                weights=None, seed=41, deadline=time.monotonic() + 10)
            predictions.append(model.predict_proba(matrix))
        np.testing.assert_array_equal(*predictions)

    def test_task_specific_regularization_and_transforms(self):
        a = candidate(params={"C": 4, "alpha": 10})
        b = copy.deepcopy(a)
        b["params"]["alpha"] = 30
        b["target_transform"] = "signed_log1p"
        self.assertEqual(semantic_fingerprint(a, task_type="classification"),
                         semantic_fingerprint(b, task_type="classification"))
        b["target_transform"] = "none"
        self.assertNotEqual(semantic_fingerprint(a, task_type="regression"),
                            semantic_fingerprint(b, task_type="regression"))
        b = copy.deepcopy(a)
        b["params"]["C"] = 30
        b["class_weight_power"] = .6
        self.assertEqual(semantic_fingerprint(a, task_type="regression"),
                         semantic_fingerprint(b, task_type="regression"))

    def test_counts_aliases_executor_clamps_and_ignored_conditionals(self):
        for family, first, second in (
            ("catboost", {"iterations": 100}, {"n_estimators": 100, "subsample": .2, "max_leaves": 55}),
            ("lightgbm", {"n_estimators": 100}, {"iterations": 100}),
            ("histgb", {"max_iter": 100}, {"n_estimators": 100}),
            ("xgboost", {"n_estimators": 100, "max_depth": 6}, {"iterations": 100, "max_depth": None}),
            ("extra_trees", {"n_estimators": 100}, {"n_estimators": 900, "best_iteration": 100, "max_samples": .3}),
        ):
            with self.subTest(family=family):
                self.assertEqual(semantic_fingerprint(candidate(family, first), task_type="regression"),
                                 semantic_fingerprint(candidate(family, second), task_type="regression"))
        a = candidate("lightgbm", {"min_child_samples": 20000})
        b = candidate("lightgbm", {"min_child_samples": 10000})
        self.assertEqual(semantic_fingerprint(a), semantic_fingerprint(b))

    def test_feature_aliases_defaults_and_disabled_knobs(self):
        a = candidate("lightgbm", features={"frequency": True, "numeric_row_aggregates": True,
            "rare_min_count": 3, "log_skewed": False})
        b = candidate("lightgbm", features={"frequency_encoding": True, "row_aggregates": True,
            "min_category_count": 3, "log_skew": False, "log_skew_threshold": 9,
            "max_log_features": 50, "drop_constant": True, "numeric_coercion": True,
            "drop_columns": [], "selected_columns": None})
        self.assertEqual(semantic_fingerprint(a), semantic_fingerprint(b))
        b["features"]["frequency_encoding"] = False
        self.assertNotEqual(semantic_fingerprint(a), semantic_fingerprint(b))
        # Canonicalization must not mutate the proposal or erase code bytes.
        prior = copy.deepcopy(a)
        effective_config(a)
        self.assertEqual(a, prior)

    def test_pending_requests_and_exact_code_identity(self):
        parent = candidate()
        request = candidate(feature_request="Add punctuation counts")
        self.assertNotEqual(semantic_fingerprint(parent), semantic_fingerprint(request))
        code = "def transform(df):\n    return df.assign(chars=df['review'].str.len())\n"
        a = candidate(feature_code=code, feature_request="Old request")
        b = candidate(feature_code=code, feature_request="Another prose request")
        self.assertEqual(semantic_fingerprint(a), semantic_fingerprint(b))
        b["feature_code"] += "\n"
        self.assertNotEqual(semantic_fingerprint(a), semantic_fingerprint(b))

    def test_zero_caps_match_disabled_features_in_real_builder(self):
        a = candidate("lightgbm")
        b = candidate("lightgbm", features={"log_skew": True, "max_log_features": 0,
            "category_interactions": True, "max_category_interactions": 0,
            "pairwise": True, "max_pairwise_features": 0})
        self.assertEqual(semantic_fingerprint(a), semantic_fingerprint(b))
        frame = pd.DataFrame({"x": [1., 3., 9., 27., 81.], "y": [2., 4., 6., 8., 10.],
                              "cat": list("abbca"), "dog": list("zzyxy")})
        left = FeatureBuilder(a["features"], family="lightgbm").fit_transform(frame)
        right = FeatureBuilder(b["features"], family="lightgbm").fit_transform(frame)
        pd.testing.assert_frame_equal(left, right)

    def test_anomaly_and_fixed_cluster_contract(self):
        a = candidate("anomaly_ensemble")
        b = candidate("anomaly_ensemble", {"include_lof": False, "n_neighbors": 100, "max_samples": "auto"},
                      {"scaling": "standard", "log1p": False})
        self.assertEqual(semantic_fingerprint(a, task_type="anomaly_detection"),
                         semantic_fingerprint(b, task_type="anomaly_detection"))
        a = candidate("kmeans", {"n_clusters": 3})
        b = candidate("kmeans", {"n_clusters": 7, "n_init": 10, "max_iter": 200, "tol": .0001})
        self.assertEqual(semantic_fingerprint(a, task_type="clustering", task_metadata={"n_clusters": 5}),
                         semantic_fingerprint(b, task_type="clustering", task_metadata={"n_clusters": 5}))
        self.assertNotEqual(semantic_fingerprint(a, task_type="clustering"),
                            semantic_fingerprint(b, task_type="clustering"))
        invalid = copy.deepcopy(a)
        invalid["features"]["row_aggregates"] = True
        self.assertNotEqual(semantic_fingerprint(a), semantic_fingerprint(invalid))

    def test_anomaly_feature_fraction_stays_float_in_visible_config(self):
        # The worker always converts max_features to a fraction. Its 1.0 means
        # all columns, not sklearn's distinct integer-1 feature-count meaning.
        a = candidate("isolation_forest")
        b = candidate("isolation_forest", {"max_features": 1, "max_samples": 256.})
        for item in (a, b):
            actual = effective_config(item, task_type="anomaly_detection")["params"]
            self.assertIs(type(actual["max_features"]), float)
            self.assertEqual(actual["max_features"], 1.0)
            self.assertIs(type(actual["max_samples"]), int)
        self.assertEqual(semantic_fingerprint(a), semantic_fingerprint(b))
        for params in ({"max_features": 2}, {"max_samples": .5}):
            with self.assertRaises(ValueError):
                effective_config(candidate("isolation_forest", params), task_type="anomaly_detection")

    def test_parent_diff_describes_actual_change_only(self):
        parent = candidate(params={"C": 4})
        proposal = candidate(params={"C": 2, "alpha": 999}, features={"text_min_df": 2})
        diff = effective_diff(proposal, parent, task_type="classification")
        self.assertEqual(diff["changes"], [{"path": "params.C", "before": 4, "after": 2}])

    def test_ranker_objective_defaults_inactive_settings_and_max_depth(self):
        a = candidate("lightgbm_ranker")
        b = candidate("lightgbm_ranker", {"objective": "lambdarank", "max_depth": -1,
            "lambdarank_truncation_level": 8, "lambdarank_norm": True,
            "subsample": .3, "subsample_freq": 0})
        self.assertEqual(b["params"]["max_depth"], -1)
        self.assertEqual(semantic_fingerprint(a, task_type="ranking", metric="ndcg@5"),
                         semantic_fingerprint(b, task_type="ranking", metric="ndcg@5"))
        a["params"]["objective"] = b["params"]["objective"] = "rank_xendcg"
        b["params"]["lambdarank_truncation_level"] = 42
        b["params"]["lambdarank_norm"] = False
        self.assertEqual(semantic_fingerprint(a, task_type="ranking", metric="ndcg@5"),
                         semantic_fingerprint(b, task_type="ranking", metric="ndcg@5"))
        b["params"]["subsample_freq"] = 1
        self.assertNotEqual(semantic_fingerprint(a, task_type="ranking", metric="ndcg@5"),
                            semantic_fingerprint(b, task_type="ranking", metric="ndcg@5"))

    def test_queued_and_builtin_semantic_duplicates(self):
        graph = ExperimentGraph("regression", "rmse", "graph", 1, llm_loop="adaptive")
        builtin = copy.deepcopy(graph.drafts[0])
        builtin["params"]["iterations"] = builtin["params"].pop("n_estimators")
        builtin["features"]["drop_constant"] = True
        self.assertEqual(graph.enqueue([builtin]), 0)
        self.assertEqual(graph.last_enqueue_rejections[0]["reason"], "builtin_duplicate")
        a = candidate("linear", {"alpha": 17})
        b = candidate("linear", {"alpha": 17, "C": 30})
        self.assertEqual(graph.enqueue([a, b]), 1)
        self.assertEqual(graph.last_enqueue_rejections[0]["reason"], "queued_duplicate")
        self.assertEqual(graph.pending_count, 1)

    def test_invalid_worker_record_does_not_abort_the_graph(self):
        graph = ExperimentGraph("classification", "roc_auc", "graph", 1)
        invalid = candidate("lightgbm", {"extra_trees": "false"})
        graph.observe({"trial_id": "failed", "candidate": invalid, "status": "failed"})
        self.assertTrue(graph.is_seen(invalid))
        self.assertEqual(graph.enqueue([invalid]), 0)
        self.assertEqual(graph.last_enqueue_rejections[0]["reason"], "invalid_candidate")


if __name__ == "__main__":
    unittest.main()
