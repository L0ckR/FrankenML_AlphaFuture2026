"""Synthetic protocol tests across task loading, splitting, metrics and workers."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import pickle
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_data import _infer_metric, load_task, make_split
from frankenml_engine import Engine
from frankenml_ensemble import convex_ensemble, query_rank_normalize
from frankenml_metrics import score_predictions, write_submission
from frankenml_models import fit_predict
from frankenml_sandbox import run_worker as real_run_worker
from frankenml_search import sanitize


class TaskRouteTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.environment = patch.dict(os.environ, {"FRANKEN_LLM": "0", "FRANKEN_SECONDS": "45",
            "FRANKEN_THREADS": "2", "FRANKEN_MEMORY_MB": "8192", "FRANKEN_MAX_TRIALS": "1",
            "FRANKEN_REFIT": "1", "FRANKEN_METRIC": "", "FRANKEN_TARGET": ""})
        self.environment.start()

    def tearDown(self):
        self.environment.stop()
        self.temporary.cleanup()

    def case(self, name, train, test, dictionary, prose, outputs):
        root = self.root / name
        (root / "data").mkdir(parents=True)
        train.to_csv(root / "data/train.csv", index=False)
        test.to_csv(root / "data/test.csv", index=False)
        pd.DataFrame(dictionary, columns=["feature", "role", "dtype"]).to_csv(root / "data/data_dictionary.csv", index=False)
        sample = test[["row_id"]].copy()
        for output in outputs:
            sample[output] = 0.
        sample.to_csv(root / "data/sample_submission.csv", index=False)
        path = root / "task.md"
        path.write_text(prose + "\nWrite submission.csv with the sample schema.\n")
        return path

    def unsupervised_case(self, task_type="clustering", *, known_k=True, extra_labels=False):
        values, _ = make_blobs(n_samples=110, centers=[[-5., -5.], [0., 6.], [6., -1.]],
                               cluster_std=.25, random_state=209)
        frame = pd.DataFrame(values, columns=["coordinate_a", "coordinate_b"])
        frame.insert(0, "row_id", [f"item_{i:03d}" for i in range(len(frame))])
        train, test = frame.iloc[:90].copy(), frame.iloc[90:].copy()
        dictionary = [("row_id", "id", "string"), ("coordinate_a", "feature", "numeric"), ("coordinate_b", "feature", "numeric")]
        if extra_labels:
            train["ignored_annotation"] = np.arange(len(train)) % 7
            dictionary.append(("ignored_annotation", "target", "category"))
        prose = ("Task type: clustering. Primary metric: silhouette. " + ("Fit exactly 3 clusters." if known_k else "Choose the number of clusters.")) if task_type == "clustering" else "Task type: unsupervised anomaly detection. Primary metric: ROC AUC. Hidden anomaly labels are unavailable. Higher score means more anomalous."
        return self.case(task_type, train, test, dictionary, prose, ["cluster" if task_type == "clustering" else "score"])

    def ranking_case(self):
        levels = np.repeat(np.arange(4), 12)
        frame = pd.DataFrame({"row_id": [f"document_{i:03d}" for i in range(48)],
                              "query": np.tile([f"query_{i:02d}" for i in range(12)], 4),
                              "signal": levels + np.random.default_rng(8).normal(0, .1, 48), "relevance": levels})
        test = pd.DataFrame({"row_id": [f"heldout_{i}" for i in range(8)],
                             "query": np.tile(["new_query_a", "new_query_b"], 4), "signal": np.repeat(np.arange(4), 2)})
        dictionary = [("row_id", "id", "string"), ("query", "group", "category"),
                      ("signal", "feature", "numeric"), ("relevance", "target", "numeric")]
        return self.case("ranking", frame, test, dictionary, "Task type: learning to rank. Primary metric: NDCG@10. Keep whole queries together.", ["score"])

    def text_case(self):
        frame = pd.DataFrame({"row_id": [f"text_{i:03d}" for i in range(80)],
                              "content": [f"good bright pleasant account {i}" if i % 2 else f"bad dark unpleasant account {i}" for i in range(80)],
                              "amount": np.arange(80) % 5, "label": ["yes" if i % 2 else "no" for i in range(80)]})
        test = pd.DataFrame({"row_id": ["t0", "t1"], "content": ["neverobservedtoken good pleasant", "othernewtoken bad dark"],
                             "amount": [1., 1.e8], "label": ["outer_unknown_a", "outer_unknown_b"]})
        dictionary = [("row_id", "id", "string"), ("content", "feature", "text"), ("amount", "feature", "numeric"), ("label", "target", "category")]
        return self.case("text", frame, test, dictionary, "Task type: classification. Primary metric: ROC AUC. Predict probabilities. Positive class: yes.", ["label"])

    def test_unsupervised_loader_ignores_annotation_and_needs_no_target(self):
        for kind in ("clustering", "anomaly_detection"):
            with self.subTest(task=kind):
                task = load_task(self.unsupervised_case(kind, extra_labels=True))
                self.assertEqual(task.task_type, kind)
                self.assertIsNone(task.y)
                self.assertIsNone(task.target)
                self.assertNotIn("ignored_annotation", task.X)
                self.assertEqual(task.profile["target_summary"], {"type": kind, "labels_available": False})
                a, b, info = make_split(task, seed=91)
                self.assertEqual(len(a) + len(b), len(task.X))
                self.assertEqual(info["duplicate_overlap"], 0)

    def test_query_holdout_and_ndcg_exponential_gain_ties(self):
        task = load_task(self.ranking_case())
        a, b, info = make_split(task, seed=13)
        self.assertEqual(task.task_type, "ranking")
        self.assertEqual(task.metric, "ndcg_at_10")
        self.assertNotIn("query", task.X)
        self.assertEqual(info["kind"], "query_group_holdout")
        self.assertFalse(set(task.groups[a]) & set(task.groups[b]))
        y = np.array([3, 2, 0, 0, 0, 2])
        p = np.array([1., 1., 0., .2, .8, -10.])
        groups = np.array(["a", "a", "a", "b", "b", "c"])
        expected = ((5. * (1. + 1. / math.log2(3))) / (7. + 3. / math.log2(3)) + 2.) / 3.
        score = score_predictions(y, p, "ndcg_at_2", groups=groups)
        self.assertAlmostEqual(score, expected)
        normalized = query_rank_normalize(p, groups)
        self.assertEqual(normalized[0], normalized[1])
        self.assertAlmostEqual(score_predictions(y, normalized, "ndcg_at_2", groups=groups), expected)
        ensemble = convex_ensemble(y, [normalized, query_rank_normalize(-p, groups)], "ndcg_at_2", groups=groups)
        self.assertGreaterEqual(ensemble["score"], expected)

    def test_ndcg_aliases_and_explicit_linear_gain_rejection(self):
        for metric in ("NDCG@10", "NDCG @ 10", "NDCG at 10", "NDCG at10", "ndcg_at_10"):
            with self.subTest(metric=metric):
                self.assertEqual(_infer_metric(f"Primary metric: {metric}."), "ndcg_at_10")
        path = self.ranking_case()
        path.write_text("Task type: learning to rank. Primary metric: NDCG@10. Use linear gain equal to relevance.\n")
        with self.assertRaisesRegex(ValueError, "(?i)gain"):
            load_task(path)

    def test_query_identifiers_preserve_na_and_leading_zeros_but_reject_blank(self):
        path = self.ranking_case()
        train_path = path.parent / "data/train.csv"
        train = pd.read_csv(train_path, dtype={"query": str})
        train["query"] = train["query"].replace({"query_00": "NA", "query_01": "001"})
        train.to_csv(train_path, index=False)
        task = load_task(path)
        self.assertIn("NA", task.groups)
        self.assertIn("001", task.groups)
        self.assertNotIn("1", task.groups)
        for blank in ("", " \t "):
            with self.subTest(blank=repr(blank)):
                altered = train.copy()
                altered.loc[0, "query"] = blank
                altered.to_csv(train_path, index=False)
                with self.assertRaisesRegex(ValueError, "(?i)(group|quer)"):
                    load_task(path)

    def test_unknown_cluster_count_uses_candidate_and_known_count_controls_output(self):
        task = load_task(self.unsupervised_case(known_k=False))
        self.assertIsNone(task.task_metadata["n_clusters"])
        fitted = fit_predict(task.X, None, None, task.X_test, task_type="clustering", metric="silhouette", n_classes=0,
            candidate={"family": "kmeans", "params": {"n_clusters": 3, "n_init": 1, "max_iter": 30}}, seed=7, threads=2,
            max_seconds=10, task_metadata=task.task_metadata)
        self.assertEqual(fitted["metadata"]["n_clusters"], 3)
        task.task_metadata["n_clusters"] = 3
        write_submission(task, fitted["test_pred"])
        result = pd.read_csv(task.output_path)
        self.assertTrue(pd.api.types.is_integer_dtype(result.cluster))
        self.assertTrue(result.cluster.between(0, 2).all())
        with self.assertRaises(ValueError):
            write_submission(task, np.full(len(task.X_test), 3))
        with self.assertRaises(ValueError):
            write_submission(task, np.full(len(task.X_test), .5))

    def test_explicit_text_attributes_and_class_vocabulary_ignore_test_annotations(self):
        task = load_task(self.text_case())
        self.assertEqual(task.classes, ["no", "yes"])
        self.assertEqual(task.X.attrs["text_columns"], ["content"])
        self.assertEqual(task.X_test.attrs["text_columns"], ["content"])
        self.assertNotIn("label", task.X_test)
        engine = Engine(task.task_path, time.monotonic())
        frames = engine._frames({})
        self.assertTrue(all(frame.attrs["text_columns"] == ["content"] for frame in frames))
        transported = [frame.copy() for frame in frames]
        for frame in transported:
            frame.attrs = {}
        with patch("frankenml_sandbox.transform_features_isolated", return_value={"status": "ok", "frames": transported}):
            transformed = engine._frames({"feature_code": "# simulated already-validated transport"})
        self.assertTrue(all(frame.attrs["text_columns"] == ["content"] for frame in transformed))
        fitted = fit_predict(frames[0], task.y[engine.train_idx], frames[1], frames[2],
            task_type="classification", metric="roc_auc", n_classes=2,
            candidate={"family": "text_linear", "params": {"max_iter": 40}}, seed=3, threads=2, max_seconds=10,
            y_valid=task.y[engine.valid_idx])
        self.assertNotIn("neverobservedtoken", fitted["model"].preprocessor.vectorizers_[0][1].vocabulary_)
        self.assertEqual(fitted["test_pred"].shape, (2, 2))

    def test_full_engine_worker_routes_and_refits_on_synthetic_data(self):
        cases = [(self.unsupervised_case("clustering"), {"family": "kmeans", "params": {"n_init": 1, "max_iter": 30, "n_clusters": 3}}),
                 (self.unsupervised_case("anomaly_detection"), {"family": "ecod", "params": {}}),
                 (self.ranking_case(), {"family": "lightgbm_ranker", "params": {"n_estimators": 30, "min_child_samples": 3, "num_leaves": 7}}),
                 (self.text_case(), {"family": "text_linear", "params": {"max_iter": 40}})]
        for task_path, candidate in cases:
            with self.subTest(task=task_path.parent.name):
                engine = Engine(task_path, time.monotonic())
                engine.graph.drafts = [sanitize(candidate)]
                payloads = []
                def capture_then_run(request_path, work_dir, package_root, **options):
                    with (Path(work_dir) / "input.pkl").open("rb") as handle:
                        payloads.append(pickle.load(handle))
                    return real_run_worker(request_path, work_dir, package_root, **options)
                with patch("frankenml_engine.run_worker", side_effect=capture_then_run):
                    engine.run()
                report = json.loads((task_path.parent / "frankenml_report.json").read_text())
                self.assertEqual(report["trials_successful"], 1)
                self.assertEqual(report["refits_successful"], 1)
                self.assertTrue(report["submission_provenance"]["full_refit_complete"])
                trial = engine.records[0]
                self.assertEqual(len(payloads), 2)
                payload = payloads[0]
                self.assertFalse((Path(trial["path"]) / "input.pkl").exists())
                self.assertIsNone(payloads[1]["X_valid"])
                if engine.task.task_type in {"clustering", "anomaly_detection"}:
                    self.assertIsNone(payload["y_train"])
                    self.assertIsNone(payload["y_valid"])
                if engine.task.task_type == "ranking":
                    self.assertFalse(set(payload["groups_train"]) & set(payload["groups_valid"]))
                    self.assertNotIn("query", payload["X_train"])
                if engine.task.task_type == "anomaly_detection":
                    self.assertIsNone(report["selection_metric"])
                    self.assertIsNone(trial["score"])
                if engine.task.task_type == "classification":
                    self.assertEqual(payload["X_train"].attrs["text_columns"], ["content"])


if __name__ == "__main__":
    unittest.main()
