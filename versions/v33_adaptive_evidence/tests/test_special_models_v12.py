"""Behavioral contracts for special tasks; no external benchmark labels used."""
from __future__ import annotations

from pathlib import Path
import pickle
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_special_models import DistanceFeatures, _CatDeadline, _LGBDeadline, clustering_geometry, fit_predict_special


class SpecialModelTests(unittest.TestCase):
    def setUp(self):
        x, _ = make_blobs(n_samples=150, centers=[[-4, -4], [0, 5], [6, -2]], cluster_std=.3, random_state=17)
        self.train = pd.DataFrame(x[:100], columns=["x", "z"])
        self.valid = pd.DataFrame(x[100:125], columns=["x", "z"])
        self.test = pd.DataFrame(x[125:], columns=["x", "z"])

    def fit(self, task_type, family, params=None, **kwargs):
        defaults = dict(task_type=task_type, metric="silhouette" if task_type == "clustering" else "roc_auc",
                        n_classes=0, candidate={"family": family, "params": params or {}},
                        seed=83, threads=2, max_seconds=30, task_metadata={"n_clusters": 3})
        defaults.update(kwargs)
        return fit_predict_special(self.train, None, self.valid, self.test, **defaults)

    def test_cluster_families_are_pickleable_and_keep_nominal_ids(self):
        for family in ("kmeans", "minibatch_kmeans", "gaussian_mixture"):
            with self.subTest(family=family):
                result = self.fit("clustering", family, {"n_init": 2, "max_iter": 50})
                model = pickle.loads(pickle.dumps(result["model"]))
                np.testing.assert_array_equal(model.predict(self.test), result["test_pred"])
                self.assertEqual(len(np.unique(result["valid_pred"])), 3)
                self.assertGreater(silhouette_score(result["valid_geometry"], result["valid_pred"]), .8)
                self.assertTrue(np.issubdtype(result["test_pred"].dtype, np.integer))
                self.assertIsNone(result["best_iteration"])
                np.testing.assert_allclose(model.transform_geometry(self.valid), result["valid_geometry"])

    def test_geometry_is_train_fitted_fixed_and_bounded(self):
        train = pd.DataFrame({"value": [0., 1., 3., 7.]})
        valid = pd.DataFrame({"value": np.arange(3000.)})
        geometry, indices = clustering_geometry(train, valid, {"evaluation_transform": "log1p_standardize_train"}, 7)
        logged = np.log1p(train.value.to_numpy())
        expected = (np.log1p(valid.value.iloc[indices].to_numpy()) - logged.mean()) / logged.std()
        np.testing.assert_allclose(geometry[:, 0], expected, rtol=1e-6)
        self.assertEqual(len(indices), 2000)
        geometry2, indices2 = clustering_geometry(train, valid, {"evaluation_transform": "log1p_standardize_train"}, 7)
        np.testing.assert_array_equal(indices, indices2)
        np.testing.assert_array_equal(geometry, geometry2)

    def test_unspecified_cluster_count_uses_candidate_and_declared_count_wins(self):
        result = self.fit("clustering", "kmeans", {"n_clusters": 3, "n_init": 1}, task_metadata={"n_clusters": None})
        self.assertEqual(result["metadata"]["n_clusters"], 3)
        declared = self.fit("clustering", "kmeans", {"n_clusters": 2, "n_init": 1}, task_metadata={"n_clusters": 3})
        self.assertEqual(declared["metadata"]["n_clusters"], 3)
        with self.assertRaisesRegex(ValueError, "n_clusters"):
            self.fit("clustering", "kmeans", {"n_init": 1}, task_metadata={"n_clusters": 100})

    def test_distance_encoding_is_train_only_and_nominal(self):
        train = pd.DataFrame({"x": [1., np.nan, 3., 5.], "category": ["A", "B", "A", None]})
        builder = DistanceFeatures().fit(train)
        row = pd.DataFrame({"x": [np.nan], "category": ["unseen"]})
        alone = builder.transform(row)
        batch = builder.transform(pd.concat([row, pd.DataFrame({"x": [1e15], "category": ["Z"]})]))
        np.testing.assert_array_equal(alone, batch[:1])
        self.assertTrue(np.isfinite(alone).all())
        self.assertEqual(alone[0, -1], 1.)
        self.assertEqual(alone[0, 0], 0.)
        self.assertNotIn("unseen", str(builder.states_))

    def test_unsupervised_hidden_labels_and_target_transform_are_rejected(self):
        for task, family in (("clustering", "kmeans"), ("anomaly_detection", "ecod")):
            with self.subTest(task=task):
                with self.assertRaisesRegex(ValueError, "must not receive target"):
                    fit_predict_special(self.train, np.zeros(len(self.train)), self.valid, self.test,
                                        task_type=task, metric="roc_auc", n_classes=0,
                                        candidate={"family": family}, seed=1, threads=1, max_seconds=10)
                with self.assertRaisesRegex(ValueError, "must not receive target"):
                    self.fit(task, family, y_valid=np.zeros(len(self.valid)))
                with self.assertRaisesRegex(ValueError, "target transformations"):
                    self.fit(task, family, candidate={"family": family, "target_transform": "log1p"})

    def test_all_anomaly_recipes_are_label_free_and_batch_invariant(self):
        for family in ("ecod", "isolation_forest", "lof", "anomaly_ensemble"):
            with self.subTest(family=family):
                result = self.fit("anomaly_detection", family, {"n_estimators": 32, "include_lof": True})
                model = pickle.loads(pickle.dumps(result["model"]))
                together = model.predict(self.test)
                separate = np.concatenate([model.predict(self.test.iloc[[i]]) for i in range(len(self.test))])
                np.testing.assert_allclose(together, separate, rtol=0, atol=1e-14)
                np.testing.assert_array_equal(together, result["test_pred"])
                self.assertTrue(np.isfinite(together).all())
                self.assertEqual(result["metadata"]["selection_kind"], "label_free_fixed_recipe")
                self.assertIsNone(result["metadata"]["unsupervised_validation_auc"])
                self.assertFalse(result["metadata"]["training_labels_used"])
                self.assertIsNone(result["best_iteration"])

    def test_anomaly_tail_direction_and_no_test_fit(self):
        rng = np.random.default_rng(42)
        train = pd.DataFrame(rng.normal(size=(150, 3)), columns=list("abc"))
        test = pd.DataFrame([[0., 0., 0.], [20., 20., 20.]], columns=list("abc"))
        args = dict(task_type="anomaly_detection", metric="roc_auc", n_classes=0,
                    candidate={"family": "anomaly_ensemble", "params": {"n_estimators": 32}}, seed=1, threads=2, max_seconds=30)
        first = fit_predict_special(train, None, None, test, **args)
        second = fit_predict_special(train, None, None, test * 100, **args)
        self.assertGreater(first["test_pred"][1], first["test_pred"][0])
        np.testing.assert_allclose(first["model"].predict(test), second["model"].predict(test))
        self.assertFalse(first["metadata"]["anomaly_scores_are_probabilities"])

    def test_external_thread_and_filesystem_parameters_are_ignored(self):
        result = self.fit("anomaly_detection", "isolation_forest", {"n_estimators": 16, "n_jobs": 999, "contamination": .49, "file_path": "/tmp/forbidden"})
        self.assertEqual(result["metadata"]["ignored_parameters"], ["contamination", "file_path", "n_jobs"])
        estimator = result["model"].estimator[0].estimator
        self.assertEqual(estimator.n_jobs, 2)
        self.assertEqual(estimator.contamination, "auto")
        with self.assertRaises(TimeoutError):
            self.fit("clustering", "kmeans", max_seconds=0)
        with self.assertRaisesRegex(ValueError, "Unsupported unsupervised"):
            self.fit("clustering", "kmeans", candidate={"family": "kmeans", "features": {"target_encoding": True}})

    def test_deadline_prevents_new_fit_and_rank_callbacks_preserve_best_count(self):
        with patch("frankenml_special_models.time.monotonic", side_effect=[0., 2.]), \
                patch("sklearn.cluster.KMeans.fit") as fit:
            with self.assertRaises(TimeoutError):
                self.fit("clustering", "kmeans", max_seconds=1.)
            fit.assert_not_called()
        with patch("frankenml_special_models.time.monotonic", return_value=2.):
            self.assertFalse(_CatDeadline(1.).after_iteration(None))
        from lightgbm.callback import EarlyStopException
        callback = _LGBDeadline(1.)
        with patch("frankenml_special_models.time.monotonic", return_value=0.):
            callback(SimpleNamespace(iteration=3, evaluation_result_list=[("valid", "ndcg@10", .8, True)]))
        with patch("frankenml_special_models.time.monotonic", return_value=2.):
            with self.assertRaises(EarlyStopException) as stopped:
                callback(SimpleNamespace(iteration=4, evaluation_result_list=[("valid", "ndcg@10", .7, True)]))
        self.assertEqual(stopped.exception.best_iteration, 3)


class RankingTests(unittest.TestCase):
    @staticmethod
    def data():
        rng = np.random.default_rng(2026)
        groups = np.repeat([f"q{i}" for i in range(20)], 8)
        x = rng.normal(size=(160, 4))
        y = np.digitize(x[:, 0] + .3 * x[:, 1], [-.8, 0., .8]).astype(int)
        frame = pd.DataFrame(x, columns=list("abcd"))
        frame["qid"] = groups
        # Deliberately interleave groups; estimator fitting must sort internally.
        train_order = rng.permutation(np.arange(120))
        valid_order = rng.permutation(np.arange(120, 160))
        return frame, y, groups, train_order, valid_order

    def fit(self, family, **updates):
        x, y, groups, tr, va = self.data()
        args = dict(task_type="ranking", metric="ndcg_at_10", n_classes=0,
                    candidate={"family": family, "params": {"n_estimators": 35, "iterations": 35, "min_child_samples": 3}},
                    seed=32, threads=2, max_seconds=30, y_valid=y[va], groups_train=groups[tr], groups_valid=groups[va],
                    task_metadata={"group_column": "qid"})
        args.update(updates)
        return fit_predict_special(x.iloc[tr], y[tr], x.iloc[va], x.iloc[va], **args)

    def test_rankers_keep_query_boundaries_gain_and_prediction_order(self):
        x, _, _, _, va = self.data()
        for family in ("lightgbm_ranker", "catboost_ranker"):
            with self.subTest(family=family):
                result = self.fit(family)
                model = pickle.loads(pickle.dumps(result["model"]))
                self.assertEqual(result["metadata"]["validation_query_overlap"], 0)
                self.assertEqual(result["metadata"]["training_queries"], 15)
                self.assertEqual(result["metadata"]["ndcg_gain"], "2**relevance - 1")
                self.assertNotIn("qid", model.features.source_columns_)
                np.testing.assert_allclose(model.predict(x.iloc[va]), result["test_pred"])
                np.testing.assert_allclose(model.predict(x.iloc[va[::-1]])[::-1], result["test_pred"])
                changed_ids = x.iloc[va].copy()
                changed_ids["qid"] = "never-seen-query"
                np.testing.assert_allclose(model.predict(changed_ids), result["test_pred"])
                self.assertGreater(result["best_iteration"], 0)
                self.assertTrue(np.isfinite(result["valid_pred"]).all())

    def test_overlapping_missing_queries_and_invalid_relevance_fail(self):
        _, _, groups, tr, va = self.data()
        with self.assertRaisesRegex(ValueError, "disjoint"):
            self.fit("lightgbm_ranker", groups_valid=np.repeat(groups[tr[0]], len(va)))
        with self.assertRaisesRegex(ValueError, "one query identifier"):
            self.fit("lightgbm_ranker", groups_train=None)
        with self.assertRaisesRegex(ValueError, "integer relevance"):
            self.fit("lightgbm_ranker", y_valid=np.full(len(va), .5))
        with self.assertRaisesRegex(ValueError, "exponential relevance gain"):
            self.fit("lightgbm_ranker", task_metadata={"group_column": "qid", "metric_contract": {"gain": "relevance"}})

    def test_refit_uses_effective_best_iteration_and_no_valid_labels(self):
        x, y, groups, tr, va = self.data()
        for family in ("lightgbm_ranker", "catboost_ranker"):
            with self.subTest(family=family):
                result = fit_predict_special(x, y, None, x.iloc[va], task_type="ranking", metric="ndcg@5", n_classes=0,
                    candidate={"family": family, "params": {"best_iteration": 3, "n_estimators": 100, "iterations": 100, "min_child_samples": 2}},
                    groups_train=groups, task_metadata={"group_column": "qid"}, seed=4, threads=2, max_seconds=30)
                self.assertEqual(result["best_iteration"], 3)
                self.assertEqual(result["metadata"]["ndcg_cutoff"], 5)
                self.assertIsNone(result["valid_pred"])


if __name__ == "__main__":
    unittest.main()
